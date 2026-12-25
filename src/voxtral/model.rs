// SPDX-License-Identifier: GPL-3.0-only
//! The whole model: audio tower and projector, spliced into the decoder's
//! prompt, and greedy decoding over the result.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use burn::module::{ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig};
use burn::prelude::*;
use burn::tensor::{DType, f16};
use burn_store::{FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, SafetensorsStore};

use crate::voxtral::audio::{CHUNK_FRAMES, Features};
use crate::voxtral::config::{TextConfig, VoxtralConfig};
use crate::voxtral::decode::{
    Fed, Scoring, StepDecoder, TokenScore, Worth, depth_for, finish_read, score_logits, start_read,
};
use crate::voxtral::encoder::{AudioEncoder, Projector};
use crate::voxtral::kquant::{QLinear, Weights, ZeroBlocks};
use crate::voxtral::transformer::{Transformer, TransformerState};
use crate::voxtral::{
    CheckpointAdapter, HalfCast, Precision, ReadCounter, check_shards, linear_config,
};

/// End-of-sequence tokens, the set candle's `generate` stopped on.
const EOS_TOKENS: [u32; 4] = [2, 128_001, 128_009, 128_256];

/// The positions the decoder's cache is sized for up front: a clip of up to a
/// minute (759 prompt positions) and a transcript of the longest
/// [`crate::inference::MAX_NEW_TOKENS`] fit. A longer request grows it.
pub const RESERVED_POSITIONS: usize = 2048;

/// The most 30-second chunks the audio tower reads in one batch; see
/// [`Voxtral::encode_audio`].
pub const ENCODE_GROUP: usize = 4;

/// The clips the warm-up transcribes, in 30-second chunks: the first clip of
/// every set of shapes a clip of up to [`WARM_UP_MAX_CHUNKS`] chunks runs at.
///
/// CubeCL tunes an operation per bucket of its shape, each size rounded up
/// to a power of two, and the shapes a clip runs at are the tower's group
/// (one to [`ENCODE_GROUP`] chunks of 1500 frames, 375 tokens out) and the
/// prompt (375 tokens a chunk and the few around them). One chunk, two and
/// three each have buckets of their own; four and five share three's.
/// `the_warm_up_covers_every_clip_it_claims` checks this.
///
/// Five as well, though it tunes no bucket three does not: a fused kernel's
/// key also counts the operations fused into it, and those depend on what ran
/// around it. A clip of three chunks warmed alone left a request of three to
/// tune its projector again; with a clip run as a group of four and another
/// after it, as five is, it did not.
pub const WARM_UP_CHUNKS: [usize; 4] = [1, 2, 3, 5];

/// The longest clip, in 30-second chunks, whose shapes the warm-up tunes:
/// two and a half minutes. A longer one tunes the prefill at its prompt's
/// bucket, and decoding steps past [`warm_up_positions`], its first time.
///
/// Not longer, because the warm-up's clips take the memory a request of
/// their length does, and a load that needs more than the model's
/// `estimated_vram_bytes` fails where the model fit before: six chunks took
/// Voxtral Mini to 9 GB against its 7. A request that long needs that memory
/// whenever it comes, so it may as well tune then too.
#[cfg_attr(not(test), allow(dead_code))]
pub const WARM_UP_MAX_CHUNKS: usize = 5;

/// The tokens of a prompt over `chunks` chunks: `<s>[INST][BEGIN_AUDIO]`,
/// 375 a chunk, `[/INST]`, `lang:xx` and `[TRANSCRIBE]`. The language takes
/// three or four tokens, which moves no prompt across a bucket.
pub const fn prompt_tokens(chunks: usize, tokens_per_chunk: usize) -> usize {
    3 + chunks * tokens_per_chunk + 1 + 3 + 1
}

/// The cache depth a clip of `chunks` chunks and its longest transcript
/// attend over: what the warm-up's decoding steps reach after its longest
/// clip, [`WARM_UP_MAX_CHUNKS`] where the device has room for every one.
pub fn warm_up_positions(chunks: usize, tokens_per_chunk: usize, max_new_tokens: usize) -> usize {
    depth_for(prompt_tokens(chunks, tokens_per_chunk) + max_new_tokens)
}

/// The checkpoint's name of the output head's weight.
pub const HEAD: &str = "language_model.lm_head.weight";

/// Records intermediate outputs by name, for the layer-by-layer comparison
/// with candle. Off everywhere but in that test, where it costs a device
/// read per tap; off, a tap is a branch.
#[derive(Debug, Default)]
pub struct Taps {
    records: Option<Vec<(String, Vec<f32>)>>,
}

impl Taps {
    /// Taps that record nothing.
    pub fn off() -> Self {
        Self::default()
    }

    /// Taps that record everything, in f32.
    #[cfg(test)]
    pub fn on() -> Self {
        Self {
            records: Some(Vec::new()),
        }
    }

    /// Whether anything is recorded, for a tap that costs work to prepare.
    pub fn is_on(&self) -> bool {
        self.records.is_some()
    }

    pub fn record<const D: usize>(&mut self, name: &str, tensor: &Tensor<D>) {
        self.record_with(|| name.to_string(), tensor);
    }

    /// [`Self::record`] with a name only built when something is recorded.
    pub fn record_with<const D: usize>(
        &mut self,
        name: impl FnOnce() -> String,
        tensor: &Tensor<D>,
    ) {
        if let Some(records) = &mut self.records {
            let values = tensor
                .clone()
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .expect("an f32 read");
            records.push((name(), values));
        }
    }

    #[cfg(test)]
    pub fn into_records(self) -> Vec<(String, Vec<f32>)> {
        self.records.unwrap_or_default()
    }
}

#[derive(Module, Debug)]
pub(crate) struct TextBackbone {
    pub embed_tokens: Embedding,
    pub transformer: Transformer,
}

/// The text decoder with its token embeddings and its output head. Voxtral
/// Realtime's is the same module.
#[derive(Module, Debug)]
pub(crate) struct LanguageModel {
    pub model: TextBackbone,
    /// `None` when the head reuses the token embeddings.
    lm_head: Option<QLinear>,
}

impl LanguageModel {
    /// The decoder `cfg` describes, its projections and head kept as
    /// `weights` says; the embeddings stay dense.
    pub(crate) fn init(cfg: &TextConfig, weights: Weights<'_>, device: &Device) -> Self {
        Self {
            model: TextBackbone {
                embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device),
                transformer: Transformer::init(cfg, weights, device),
            },
            lm_head: (!cfg.tie_word_embeddings).then(|| {
                let config = linear_config(cfg.hidden_size, cfg.vocab_size).with_bias(false);
                QLinear::init(&config, HEAD, weights, device)
            }),
        }
    }

    pub(crate) fn embed(&self, ids: &[u32], device: &Device) -> Tensor<3> {
        let ids: Vec<i64> = ids.iter().copied().map(i64::from).collect();
        let len = ids.len();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), device);
        self.model.embed_tokens.forward(ids)
    }

    /// The logits of `hidden` `(1, 1, hidden)`, in f32: `(vocab)`.
    pub(crate) fn logits(&self, hidden: Tensor<3>) -> Tensor<1> {
        let logits = match &self.lm_head {
            Some(head) => head.forward(hidden),
            None => hidden.matmul(
                self.model
                    .embed_tokens
                    .weight
                    .val()
                    .transpose()
                    .unsqueeze::<3>(),
            ),
        };
        let vocab = logits.dims()[2];
        logits.cast(DType::F32).reshape([vocab])
    }
}

// The field names are the checkpoint's top-level keys, which is how the store
// finds their weights.
#[allow(clippy::struct_field_names)]
#[derive(Module, Debug)]
struct Model {
    audio_tower: AudioEncoder,
    multi_modal_projector: Projector,
    language_model: LanguageModel,
}

/// Maps the checkpoint's names onto the modules': the decoder layers and the
/// final norm live one level down, in [`Transformer`].
pub(crate) fn remapper() -> Result<KeyRemapper, String> {
    KeyRemapper::from_patterns(vec![(
        r"^language_model\.model\.(layers|norm)\.".to_string(),
        "language_model.model.transformer.$1.".to_string(),
    )])
    .map_err(|err| format!("invalid remapping: {err}"))
}

/// Replaces every float parameter with zeros of its shape in `dtype`, made the
/// way the store makes a loaded one, and without initializing it first.
pub(crate) struct Zeros {
    pub dtype: DType,
}

impl ModuleMapper for Zeros {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.lazy_shape();
        let device = param.lazy_device();
        let data = if self.dtype == DType::F16 {
            TensorData::zeros::<f16, _>(shape)
        } else {
            TensorData::zeros::<f32, _>(shape)
        };
        let id = param.id;
        param.transform_for_load(Tensor::from_data(data, (&device, self.dtype)), id)
    }
}

/// Fills `model`, freshly initialized, from the checkpoint's shards, casting
/// every weight to `dtype`. `read` counts the checkpoint's bytes as they are
/// read. `blocks` are the checkpoint's tensors the model already holds as
/// blocks, which no parameter claims.
pub(crate) fn load_shards<M: Module>(
    mut model: M,
    shards: &[PathBuf],
    dtype: DType,
    read: &Arc<AtomicU64>,
    blocks: &[String],
) -> Result<M, String> {
    let mut results = Vec::with_capacity(shards.len());
    for shard in shards {
        let mut store = SafetensorsStore::from_file(shard)
            .with_from_adapter(
                ReadCounter(Arc::clone(read))
                    .chain(CheckpointAdapter)
                    .chain(HalfCast { target: dtype })
                    .chain(FloatCastAdapter::to(dtype)),
            )
            .remap(remapper()?)
            .allow_partial(true);
        results.push(
            model
                .load_from(&mut store)
                .map_err(|err| format!("loading {}: {err}", shard.display()))?,
        );
    }
    // Under the checkpoint's names or [`remapper`]'s, whichever the store
    // reports.
    let as_blocks: Vec<String> = blocks
        .iter()
        .flat_map(|name| {
            let renamed = name.replacen(
                "language_model.model.layers.",
                "language_model.model.transformer.layers.",
                1,
            );
            [name.clone(), renamed]
        })
        .collect();
    for result in &mut results {
        result.unused.retain(|name| !as_blocks.contains(name));
        // The blocks were made before the store ran: no shard holds them.
        if !blocks.is_empty() {
            result
                .missing
                .retain(|(path, _)| !path.ends_with(".blocks"));
        }
    }
    check_shards(&results)?;
    Ok(model)
}

/// Builds a decoder with its projections as blocks where `precision` places
/// them, from the checkpoint `shards`, and fills the rest from the shards:
/// what both models load through. The blocks are taken from, or written to, a
/// cache in `cache_dir` when there is one. `init` builds the model given how
/// its weights are kept.
pub(crate) fn load_with_blocks<M: Module>(
    init: impl FnOnce(Weights<'_>) -> M,
    shards: &[PathBuf],
    precision: Precision,
    layers: usize,
    dtype: DType,
    read: &Arc<AtomicU64>,
    cache_dir: Option<&Path>,
) -> Result<M, String> {
    if !precision.any_blocks() {
        return load_shards(init(Weights::Dense), shards, dtype, read, &[]);
    }
    let checkpoint = burn_kquant::loader::Checkpoint::open(shards)
        .map_err(|err| format!("reading the checkpoint: {err}"))?;
    let mut quantizer =
        burn_kquant::loader::Quantizer::new(checkpoint, precision.placement(layers))
            .with_read_counter(Arc::clone(read));
    if let Some(path) = cache_dir
        .and_then(|dir| burn_kquant::loader::BlockCache::path(dir, shards, &precision.tag()))
    {
        let cache = burn_kquant::loader::BlockCache::open(path);
        log::info!(
            "{} the decoder's blocks ({}) {} {}",
            if cache.is_whole() {
                "reading"
            } else {
                "making"
            },
            precision.tag(),
            if cache.is_whole() { "from" } else { "into" },
            cache.file_path().display()
        );
        quantizer = quantizer.with_cache(cache);
    }
    let model = init(Weights::Blocks(&quantizer));
    if let Some(error) = quantizer.error() {
        return Err(format!("quantizing the decoder: {error}"));
    }
    let model = load_shards(model, shards, dtype, read, &quantizer.taken())?;
    quantizer.finish();
    Ok(model)
}

/// A loaded Voxtral checkpoint.
#[derive(Debug)]
pub struct Voxtral {
    model: Model,
    config: VoxtralConfig,
    /// The decoder's cache, sized up front and kept from one request to the
    /// next, whose prefill overwrites it from position 0.
    cache: Mutex<Option<TransformerState>>,
    /// When the last request chose its first token and its last, and how many
    /// it chose: what a benchmark reads.
    times: Mutex<Option<DecodeTimes>>,
    device: Device,
    dtype: DType,
}

/// When a request's decoding reached its first token and its last.
// Read by the benchmark in `inference.rs`'s tests.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub struct DecodeTimes {
    pub first_token: std::time::Instant,
    pub last_token: std::time::Instant,
    pub tokens: usize,
}

impl Voxtral {
    /// Build the model and fill it from the checkpoint's shards, casting every
    /// weight to `dtype`. `read` counts the checkpoint's bytes as they are
    /// read.
    ///
    /// The decoder's projections and head become Q4_K/Q6_K blocks as
    /// `precision` says, kept in a cache in `cache_dir`, when there is one,
    /// for the next load to read rather than make.
    pub fn load(
        config: &VoxtralConfig,
        shards: &[PathBuf],
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        precision: Precision,
        cache_dir: Option<&Path>,
    ) -> Result<Self, String> {
        // The weights go to the persistent pool: exact-fit slices that live
        // for the process. Left to the dynamic pools they would share pages
        // with the activations, and those pools keep whatever the worst
        // moment of a workload asked for.
        let model = device.memory_persistent_allocations((), |()| {
            if crate::voxtral::gguf::is_gguf(shards) {
                let text = &config.text_config;
                let layout = crate::voxtral::gguf::Layout {
                    family: crate::voxtral::gguf::Family::Mini,
                    heads: text.num_attention_heads,
                    kv_heads: text.num_key_value_heads,
                    audio_heads: config.audio_config.num_attention_heads,
                    audio_kv_heads: config.audio_config.num_attention_heads,
                };
                return crate::voxtral::gguf::load(
                    |weights| Self::init(config, weights, device),
                    shards,
                    layout,
                    precision,
                    text.num_hidden_layers,
                    dtype,
                    read,
                );
            }
            load_with_blocks(
                |weights| Self::init(config, weights, device),
                shards,
                precision,
                config.text_config.num_hidden_layers,
                dtype,
                read,
                cache_dir,
            )
        })?;
        Ok(Self::assemble(model, config, dtype, device))
    }

    fn assemble(model: Model, config: &VoxtralConfig, dtype: DType, device: &Device) -> Self {
        // The cache too lives for the process, sized for every request the
        // warm-up prepares for.
        let cache = device.memory_persistent_allocations((), |()| {
            TransformerState::new(&config.text_config, RESERVED_POSITIONS, dtype, device)
        });
        Self {
            model,
            config: config.clone(),
            cache: Mutex::new(Some(cache)),
            times: Mutex::new(None),
            device: device.clone(),
            dtype,
        }
    }

    /// The model `config` describes with every weight zero, in `dtype`: the
    /// shapes, dtypes and layouts of a loaded one, so it runs the same kernels
    /// without the checkpoint. Unlike [`Self::load`]'s, its weights live in
    /// the pools a cleanup hands back to the driver.
    pub fn zeroed(
        config: &VoxtralConfig,
        dtype: DType,
        precision: Precision,
        device: &Device,
    ) -> Self {
        let placement = precision.placement(config.text_config.num_hidden_layers);
        let blocks = ZeroBlocks { kind: &placement };
        let weights = if precision.any_blocks() {
            Weights::Blocks(&blocks)
        } else {
            Weights::Dense
        };
        let model = Self::init(config, weights, device).map(&mut Zeros { dtype });
        Self::assemble(model, config, dtype, device)
    }

    /// The model `config` describes, its decoder's weights kept as `weights`
    /// says. Parameters are initialized lazily, so nothing is allocated for
    /// the random weights the checkpoint then replaces.
    fn init(config: &VoxtralConfig, weights: Weights<'_>, device: &Device) -> Model {
        Model {
            audio_tower: AudioEncoder::init(&config.audio_config, device),
            multi_modal_projector: Projector::init(config, device),
            language_model: LanguageModel::init(&config.text_config, weights, device),
        }
    }

    /// Hand the device memory nothing holds any more back to the driver.
    ///
    /// The pools otherwise keep the most any run has asked of them: the
    /// activations of the largest transcription so far, and on the first run
    /// of a shape the buffers of every candidate kernel its autotune
    /// benchmarked — several gigabytes over what a transcription needs.
    ///
    /// Synced after. On CUDA the pages are freed in stream order, into the
    /// driver's own pool, which hands memory back to the system at the next
    /// synchronization: without it, an idle backend still holds it.
    pub fn release_scratch(&self) {
        self.device.memory_cleanup();
        if let Err(err) = self.device.sync() {
            log::warn!("syncing the device after releasing its memory failed: {err}");
        }
    }

    pub fn config(&self) -> &VoxtralConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The bytes the decoder's cache takes to grow to `positions`, which it
    /// allocates beside the one it holds: none when it already holds them.
    pub fn cache_growth(&self, positions: usize) -> u64 {
        let capacity = self
            .cache
            .lock()
            .ok()
            .and_then(|cache| cache.as_ref().map(TransformerState::capacity))
            .unwrap_or(0);
        if positions <= capacity {
            return 0;
        }
        let text = &self.config.text_config;
        let per_position = 2 * text.num_hidden_layers * text.num_key_value_heads * text.head_dim();
        (positions * per_position * self.dtype.size()) as u64
    }

    /// The audio embeddings of `features`: `(chunks * tokens_per_chunk,
    /// text_hidden)`, in the order the prompt's placeholders take them.
    ///
    /// The tower reads each 30-second chunk on its own, so the chunks go
    /// through it [`ENCODE_GROUP`] at a time, a group a batch: the tower and
    /// the projector then run at one of that many shapes however long the
    /// clip, and the warm-up tunes them all (see [`WARM_UP_CHUNKS`]).
    pub fn encode_audio(&self, features: &Features, taps: &mut Taps) -> Tensor<2> {
        let mels = self.config.audio_config.num_mel_bins;
        let per_chunk = mels * CHUNK_FRAMES;
        let mut groups = Vec::with_capacity(features.chunks.div_ceil(ENCODE_GROUP));
        let mut off = Taps::off();
        for (i, group) in features.data.chunks(ENCODE_GROUP * per_chunk).enumerate() {
            // Only a clip of one group is tapped: the taps compare one.
            let taps = if i == 0 && features.chunks <= ENCODE_GROUP {
                &mut *taps
            } else {
                &mut off
            };
            let data = TensorData::new(
                group.to_vec(),
                [group.len() / per_chunk, mels, CHUNK_FRAMES],
            );
            let group = Tensor::<3>::from_data(data, &self.device).cast(self.dtype);
            taps.record("mel", &group);
            let encoded = self.model.audio_tower.forward(group, taps);
            groups.push(self.model.multi_modal_projector.forward(encoded));
        }
        let audio = Tensor::cat(groups, 0);
        taps.record("proj", &audio);
        audio
    }

    /// The prompt's embeddings with `audio` in place of its placeholders,
    /// which must be one run exactly as long as `audio`.
    fn splice(&self, input_ids: &[u32], audio: Tensor<2>) -> Result<Tensor<3>, String> {
        let placeholder = self.config.audio_token_id;
        let start = input_ids
            .iter()
            .position(|&t| t == placeholder)
            .ok_or("the prompt has no audio placeholder")?;
        let end = start
            + input_ids[start..]
                .iter()
                .take_while(|&&t| t == placeholder)
                .count();
        let [rows, _] = audio.dims();
        if end - start != rows || input_ids[end..].contains(&placeholder) {
            return Err(format!(
                "the prompt's audio placeholders do not form one run of the {rows} the audio fills"
            ));
        }
        let lm = &self.model.language_model;
        Ok(Tensor::cat(
            vec![
                lm.embed(&input_ids[..start], &self.device),
                audio.unsqueeze::<3>(),
                lm.embed(&input_ids[end..], &self.device),
            ],
            1,
        ))
    }

    /// Greedy decoding of `input_ids` with `audio` spliced in. Returns the
    /// generated tokens, the end-of-sequence token included when it came.
    ///
    /// `forced` feeds those tokens back instead of the model's own, and stops
    /// after them: the parity test uses it to compare every step's logits with
    /// candle's even where a near-tie picks differently, and the warm-up to
    /// run decoding steps whatever the model makes of silence.
    ///
    /// The steps replay graphs captured for the request, one per depth of the
    /// cache they attend over (see [`crate::voxtral::decode`]), and the host
    /// reads each token back while the next step runs: the step after a token
    /// is queued, fed that token on the device, before the host has read it.
    /// With the taps on, the steps run as plain operations instead, so that
    /// every step's logits can be read.
    pub fn generate(
        &self,
        input_ids: &[u32],
        audio: Tensor<2>,
        max_new_tokens: usize,
        forced: Option<&[u32]>,
        taps: &mut Taps,
    ) -> Result<Vec<u32>, String> {
        self.generate_scored(
            input_ids,
            audio,
            max_new_tokens,
            forced,
            Scoring::Off,
            None,
            taps,
        )
        .map(|(tokens, _)| tokens)
    }

    /// [`Self::generate`], keeping what `scoring` asks of every token: one
    /// [`TokenScore`] a token when it asks for any, none otherwise, with the
    /// guesses `worth` picks checked (see [`StepDecoder::check_guesses`]).
    /// The plain decode the taps run keeps none.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_scored(
        &self,
        input_ids: &[u32],
        audio: Tensor<2>,
        max_new_tokens: usize,
        forced: Option<&[u32]>,
        scoring: Scoring,
        worth: Option<Worth<'_>>,
        taps: &mut Taps,
    ) -> Result<(Vec<u32>, Vec<TokenScore>), String> {
        let embeds = self.splice(input_ids, audio)?;
        taps.record("dec.embeds", &embeds);
        let prompt_len = input_ids.len();
        let steps = forced.map_or(max_new_tokens, <[u32]>::len);
        if steps > max_new_tokens {
            return Err(format!(
                "{steps} forced tokens are more than the {max_new_tokens} the request allows"
            ));
        }
        let mut state = self
            .cache
            .lock()
            .map_err(|_| "the decoder's cache was poisoned")?
            .take()
            .unwrap_or_else(|| {
                TransformerState::new(
                    &self.config.text_config,
                    RESERVED_POSITIONS,
                    self.dtype,
                    &self.device,
                )
            });
        // The prefill writes the prompt's positions, and the steps attend over
        // the depth of the last one.
        state.grow(depth_for(prompt_len + steps).next_power_of_two());
        let lm = &self.model.language_model;
        let hidden = lm.model.transformer.forward(embeds, 0, &mut state, taps);
        let logits = lm.logits(hidden.narrow(1, prompt_len - 1, 1));
        let result = if taps.is_on() {
            self.decode_eager(logits, prompt_len, steps, forced, &mut state, taps)
                .map(|tokens| (tokens, Vec::new(), state))
        } else {
            self.decode_captured(&logits, prompt_len, steps, forced, scoring, worth, state)
        };
        let (tokens, scores, state) = result?;
        if let Ok(mut cache) = self.cache.lock() {
            *cache = Some(state);
        }
        Ok((tokens, scores))
    }

    /// Whether the model's choice `token`, the last of `tokens`, ends a
    /// transcript.
    fn ends(tokens: &[u32]) -> bool {
        tokens
            .last()
            .is_some_and(|token| EOS_TOKENS.contains(token))
            || tokens.ends_with(&[0; 5])
    }

    /// The steps as plain operations, reading each step's logits: what the
    /// taps need.
    fn decode_eager(
        &self,
        mut logits: Tensor<1>,
        prompt_len: usize,
        steps: usize,
        forced: Option<&[u32]>,
        state: &mut TransformerState,
        taps: &mut Taps,
    ) -> Result<Vec<u32>, String> {
        let lm = &self.model.language_model;
        let mut tokens = Vec::new();
        for step in 0..steps {
            taps.record_with(|| format!("logits.{step}"), &logits);
            // A failed read — the device out of memory, say — is the request's
            // error, not a panic: this runs under the engine's lock, and a
            // panic would poison it for every request after.
            let token = logits
                .argmax(0)
                .try_into_scalar::<i64>()
                .map_err(|err| format!("reading the next token failed: {err}"))?;
            let token = u32::try_from(token).map_err(|_| "the argmax is not a token id")?;
            tokens.push(token);
            let next = forced.map_or(token, |f| f[step]);
            if (forced.is_none() && Self::ends(&tokens)) || step + 1 == steps {
                break;
            }
            let pos = prompt_len + step;
            let at = Tensor::<1, Int>::from_data(
                [i64::try_from(pos).map_err(|_| "a position past i64")?],
                &self.device,
            );
            let embeds = lm.embed(&[next], &self.device);
            let (hidden, kv) = lm
                .model
                .transformer
                .forward_at(embeds, &at, state, depth_for(pos));
            state.store(kv, at);
            logits = lm.logits(hidden);
        }
        Ok(tokens)
    }

    /// The steps replaying captured graphs, `logits` the prefill's last.
    /// Gives the cache back with the tokens.
    #[allow(clippy::too_many_arguments)]
    fn decode_captured(
        &self,
        logits: &Tensor<1>,
        prompt_len: usize,
        steps: usize,
        forced: Option<&[u32]>,
        scoring: Scoring,
        worth: Option<Worth<'_>>,
        state: TransformerState,
    ) -> Result<(Vec<u32>, Vec<TokenScore>, TransformerState), String> {
        let first = finish_read(start_read(logits.clone().argmax(0)))?;
        let first_token = std::time::Instant::now();
        let mut decoder = StepDecoder::new(
            &self.model.language_model,
            state,
            None,
            false,
            scoring,
            &self.device,
        );
        // The choice at the prompt's last position is the prefill's; every
        // step's goes at the position it fed.
        if scoring != Scoring::Off {
            decoder.write_scores(prompt_len - 1, score_logits(logits.clone()));
        }
        let mut tokens = vec![first];
        // The step already running at the next position, fed the choice the
        // last one left on the device, and the choice it leaves there.
        let mut ahead: Option<Tensor<1, Int>> = None;
        let mut result = Ok(());
        while tokens.len() < steps {
            let step = tokens.len() - 1;
            if forced.is_none() && Self::ends(&tokens) {
                break;
            }
            let pos = prompt_len + step;
            let token = match forced {
                Some(forced) => forced[step],
                None => *tokens.last().expect("the first token"),
            };
            let next = match ahead.take() {
                Some(next) => next,
                None => decoder.enqueue(pos, Fed::Host(token)),
            };
            // Read before the next step is queued: that step writes the same
            // output buffer, and the copy runs in stream order.
            let read = start_read(next.clone());
            // The step after is queued before the host knows what this one
            // chose, so the device never waits on the round trip. It is
            // wasted when the choice ends the transcript, and skipped when
            // the cap ends it anyway. A forced decode feeds its own tokens,
            // so it cannot run ahead.
            if forced.is_none() && tokens.len() + 1 < steps {
                ahead = Some(decoder.enqueue(pos + 1, Fed::Device(next)));
            }
            match finish_read(read) {
                Ok(token) => tokens.push(token),
                Err(err) => {
                    result = Err(err);
                    break;
                }
            }
        }
        // The last step queued may have run past the end; only the tokens
        // kept have scores read.
        let scores = match &result {
            Ok(()) => decoder.read_scores(prompt_len - 1, tokens.len()),
            Err(_) => Ok(Vec::new()),
        };
        // The choice at the end of the decode had no step after it.
        let end = prompt_len - 1 + tokens.len();
        let scores = match (scores, worth) {
            (Ok(mut scores), Some(worth)) => decoder
                .check_guesses(prompt_len - 1, end, &tokens, &mut scores, worth)
                .map(|()| scores),
            (scores, _) => scores,
        };
        let state = decoder.into_state();
        let scores = match scores {
            Ok(scores) => scores,
            Err(err) => {
                result = Err(err);
                Vec::new()
            }
        };
        if let Ok(mut times) = self.times.lock() {
            *times = Some(DecodeTimes {
                first_token,
                last_token: std::time::Instant::now(),
                tokens: tokens.len(),
            });
        }
        result.map(|()| (tokens, scores, state))
    }

    /// Gives back a cache grown past [`RESERVED_POSITIONS`], holding a cache
    /// of that size again: the warm-up's longest clips grow it, and the
    /// backend should not hold their positions until a request needs them.
    pub fn shrink_cache(&self) {
        let Ok(mut cache) = self.cache.lock() else {
            return;
        };
        if cache
            .as_ref()
            .is_some_and(|state| state.capacity() > RESERVED_POSITIONS)
        {
            *cache = None;
            *cache = Some(self.device.memory_persistent_allocations((), |()| {
                TransformerState::new(
                    &self.config.text_config,
                    RESERVED_POSITIONS,
                    self.dtype,
                    &self.device,
                )
            }));
        }
    }

    /// When the last request's decoding reached its first token and its
    /// last.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn last_times(&self) -> Option<DecodeTimes> {
        self.times.lock().ok().and_then(|times| *times)
    }

    /// Compiles, tunes and runs a decoding step at every depth up to
    /// `positions`, so that no request pays for a depth's first step: what
    /// the warm-up adds to a transcription of silence, which only reaches
    /// the first depths. The steps write keys and values past every
    /// request's prompt, which a request's own steps overwrite before they
    /// read them. The depths past the cache's capacity run over a cache of
    /// their own, given back before this returns: a step's kernels are the
    /// same over any cache that holds its depth.
    pub fn warm_up_steps(&self, positions: usize) -> Result<(), String> {
        let state = self
            .cache
            .lock()
            .map_err(|_| "the decoder's cache was poisoned")?
            .take()
            .unwrap_or_else(|| {
                TransformerState::new(
                    &self.config.text_config,
                    RESERVED_POSITIONS,
                    self.dtype,
                    &self.device,
                )
            });
        let capacity = state.capacity();
        let steps = |state: TransformerState, depths: &mut usize, last: usize| {
            let mut decoder = StepDecoder::new(
                &self.model.language_model,
                state,
                None,
                false,
                Scoring::Off,
                &self.device,
            );
            let mut result = Ok(());
            while *depths <= last {
                let next = decoder.enqueue(*depths - 1, Fed::Host(0));
                if let Err(err) = finish_read(start_read(next)) {
                    result = Err(err);
                    break;
                }
                *depths *= 2;
            }
            (decoder.into_state(), result)
        };
        let mut depth = crate::voxtral::decode::MIN_DEPTH;
        let (mut state, mut result) = steps(state, &mut depth, capacity.min(positions));
        if result.is_ok() && depth <= positions {
            let deeper = TransformerState::new(
                &self.config.text_config,
                positions,
                self.dtype,
                &self.device,
            );
            result = steps(deeper, &mut depth, positions).1;
        }
        // A step that keeps scores and alternatives fuses into other kernels
        // than a plain one: compiled here too, at the first depth, so the
        // first request that asks for words does not pay for them.
        if result.is_ok() {
            let mut decoder = StepDecoder::new(
                &self.model.language_model,
                state,
                None,
                false,
                Scoring::Alternatives,
                &self.device,
            );
            let next = decoder.enqueue(crate::voxtral::decode::MIN_DEPTH - 1, Fed::Host(0));
            if let Err(err) = finish_read(start_read(next))
                .and_then(|_| decoder.read_scores(crate::voxtral::decode::MIN_DEPTH - 1, 1))
            {
                result = Err(err);
            }
            state = decoder.into_state();
        }
        if let Ok(mut cache) = self.cache.lock() {
            *cache = Some(state);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::inference::{MAX_NEW_TOKENS, model_dtype, select_device};
    use crate::voxtral::audio::{self, CHUNK_SAMPLES};

    /// Every clip of up to [`WARM_UP_MAX_CHUNKS`] runs in buckets one of
    /// [`WARM_UP_CHUNKS`] does: each group of its chunks through the tower
    /// (the group, its frames and its tokens) and its prompt, each rounded up
    /// to a power of two, as CubeCL tunes them.
    #[test]
    fn the_warm_up_covers_every_clip_it_claims() {
        // Voxtral Mini's and Small's: 1500 encoder frames a chunk, folded
        // four to a token.
        let (frames, per_chunk) = (1500, 375);
        let groups = |chunks: usize| {
            (0..chunks)
                .step_by(ENCODE_GROUP)
                .map(move |first| (chunks - first).min(ENCODE_GROUP))
        };
        let group = |chunks: usize| {
            [
                chunks.next_power_of_two(),
                (frames * chunks).next_power_of_two(),
                (per_chunk * chunks).next_power_of_two(),
            ]
        };
        let prompt = |chunks: usize| prompt_tokens(chunks, per_chunk).next_power_of_two();
        let groups_warmed: Vec<_> = WARM_UP_CHUNKS
            .iter()
            .flat_map(|&c| groups(c))
            .map(group)
            .collect();
        let prompts_warmed: Vec<_> = WARM_UP_CHUNKS.iter().map(|&c| prompt(c)).collect();
        for chunks in 1..=WARM_UP_MAX_CHUNKS {
            for size in groups(chunks) {
                assert!(
                    groups_warmed.contains(&group(size)),
                    "a clip of {chunks} chunks runs a group of {size} the warm-up does not"
                );
            }
            assert!(
                prompts_warmed.contains(&prompt(chunks)),
                "a clip of {chunks} chunks prefills a prompt the warm-up does not"
            );
        }
        assert_eq!(
            warm_up_positions(WARM_UP_MAX_CHUNKS, per_chunk, MAX_NEW_TOKENS),
            4096
        );
    }

    /// The model under `SUPER_VOICE_PARITY_MODEL_DIR`, or Voxtral Mini under
    /// `SUPER_VOICE_BACKEND_DIR`: `None` without either, and the test skips.
    fn model_dir() -> Option<PathBuf> {
        std::env::var_os("SUPER_VOICE_PARITY_MODEL_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("SUPER_VOICE_BACKEND_DIR")
                    .map(|d| Path::new(&d).join("models/voxtral-mini-3b-2507"))
            })
    }

    fn jfk() -> Vec<f32> {
        let mut reader = hound::WavReader::open("tests/data/jfk.wav").expect("the clip");
        reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("a sample")) / 32768.0)
            .collect()
    }

    /// The captured, pipelined decode chooses what the plain one chooses, at
    /// the weights `VOXTRAL_WEIGHTS` picks, and a second request, reusing the
    /// cache, what the first did.
    #[test]
    fn the_captured_decode_matches_the_plain_one() {
        let Some(dir) = model_dir() else { return };
        let config = VoxtralConfig::from_json(
            &std::fs::read_to_string(dir.join("config.json")).expect("config.json"),
        )
        .expect("parsing config.json");
        let mut shards: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("model dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e == "safetensors" || e == "gguf")
            })
            .collect();
        // GGUF files, where the directory has any, as the engine takes them.
        if shards
            .iter()
            .any(|p| p.extension().is_some_and(|e| e == "gguf"))
        {
            shards.retain(|p| p.extension().is_some_and(|e| e == "gguf"));
        }
        shards.sort();
        let (device, _) = select_device(None);
        let dtype = model_dtype(&device);
        let precision = crate::voxtral::Precision::from_env().expect("VOXTRAL_WEIGHTS");
        let model = Voxtral::load(
            &config,
            &shards,
            dtype,
            &device,
            &Arc::default(),
            precision,
            None,
        )
        .expect("loading");
        let filters = audio::mel_filters();
        let features =
            audio::extract_features(&audio::pad_to_chunk(&jfk(), CHUNK_SAMPLES), &filters);
        let tokenizer = tekken::Tekkenizer::from_file(dir.join("tekken.json")).expect("tekken");
        let lang = tokenizer.encode("lang:en", false, false).expect("lang");
        let mut ids = vec![1, 3, 25];
        ids.extend(std::iter::repeat_n(
            config.audio_token_id,
            features.chunks * config.audio_tokens_per_chunk(),
        ));
        ids.push(4);
        ids.extend(lang);
        ids.push(34);
        let run = |taps: &mut Taps| {
            let audio = model.encode_audio(&features, &mut Taps::off());
            model
                .generate(&ids, audio, MAX_NEW_TOKENS, None, taps)
                .expect("generating")
        };
        let plain = run(&mut Taps::on());
        let captured = run(&mut Taps::off());
        let again = run(&mut Taps::off());
        let text = tokenizer
            .decode(&captured, tekken::SpecialTokenPolicy::Ignore)
            .unwrap_or_default();
        eprintln!("{} ({} tokens): {text}", precision.tag(), captured.len());
        assert_eq!(captured, plain, "the captured decode chose otherwise");
        assert_eq!(again, captured, "a second request chose otherwise");
        assert!(captured.len() > 10, "a transcript of the clip");
    }
}
