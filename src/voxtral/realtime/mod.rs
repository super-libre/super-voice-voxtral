// SPDX-License-Identifier: GPL-3.0-only
//! Voxtral Realtime, Mistral's streaming speech-to-text model, ported to Burn.
//!
//! Where Voxtral reads the whole clip and then writes its transcript, Voxtral
//! Realtime writes as it listens: the text runs a fixed delay behind the
//! audio, one token for every 80 ms of it. Its pieces:
//!
//! - [`encoder`]: a causal audio tower, each frame attending only to the
//!   frames before it within a sliding window;
//! - the projector of [`crate::voxtral::encoder`], folding four encoder frames
//!   into one decoder-sized embedding;
//! - the decoder of [`crate::voxtral::transformer`], a Mistral stack whose
//!   MLPs are scaled by an embedding of the delay ([`time_embedding`]), with a
//!   sliding window of its own.
//!
//! The audio is not spliced into the prompt the way Voxtral's is. Every
//! position of the decoder's input is a token's embedding plus the audio
//! embedding of the same position: the prompt is `<s>` and
//! `[STREAMING_PAD]`s over the left padding and the delay, and every token
//! after it is the one the model wrote at the step before. It writes one per
//! audio token, mostly `[STREAMING_PAD]` or `[STREAMING_WORD]` between the
//! words, until the audio runs out.
//!
//! [`audio`] turns 16 kHz samples into the spectrogram the encoder reads, and
//! pads them the way mistral-common does for an offline transcription.
//!
//! # Provenance
//!
//! Ported from `transformers`' `voxtral_realtime` (5.15), with the padding and
//! the prompt from `mistral-common`'s audio encoder (1.11), and checked against
//! the former layer by layer (see `parity`, and
//! `parity/voxtral_realtime_reference.py` at the root of the repository).

pub mod audio;
#[cfg(test)]
mod bench;
pub mod config;
pub mod encoder;
#[cfg(test)]
mod parity;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, capture};

use crate::voxtral::encoder::Projector;
use crate::voxtral::model::{LanguageModel, Taps, Zeros, load_shards};
use crate::voxtral::realtime::config::RealtimeConfig;
use crate::voxtral::realtime::encoder::AudioEncoder;
use crate::voxtral::transformer::TransformerState;

/// `</s>`: the model ends a transcript with it when it ends early.
const EOS: u32 = 2;

/// The key/value caches are sized in steps of this many positions, so that
/// clips of nearby lengths share one set of decoding kernels.
const CACHE_GRANULE: usize = 512;

/// The sinusoidal embedding of the delay the decoder is conditioned on,
/// `(1, 1, dim)`: `cos` of `t * f_k` in the first half and `sin` in the
/// second, `f_k = 10000^(-k / (dim / 2))`. Computed in f32 on the host.
pub fn time_embedding(t: usize, dim: usize, dtype: DType, device: &Device) -> Tensor<3> {
    let half = dim / 2;
    #[allow(clippy::cast_precision_loss)]
    let angles: Vec<f32> = (0..half)
        .map(|k| {
            let freq = (-(10_000f32.ln()) * k as f32 / half as f32).exp();
            t as f32 * freq
        })
        .collect();
    let values: Vec<f32> = angles
        .iter()
        .map(|a| a.cos())
        .chain(angles.iter().map(|a| a.sin()))
        .collect();
    Tensor::<3>::from_data(TensorData::new(values, [1, 1, dim]), device).cast(dtype)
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

/// A clip's audio embeddings: the first `tokens` rows of `audio` `(rows,
/// hidden)` are the clip's, the rest the padding's.
#[derive(Debug, Clone)]
pub struct AudioTokens {
    pub audio: Tensor<2>,
    pub tokens: usize,
}

/// A loaded Voxtral Realtime checkpoint.
#[derive(Debug)]
pub struct VoxtralRealtime {
    model: Model,
    config: RealtimeConfig,
    device: Device,
    dtype: DType,
}

impl VoxtralRealtime {
    /// Build the model and fill it from the checkpoint's shards, casting every
    /// weight to `dtype`. `read` counts the checkpoint's bytes as they are
    /// read.
    pub fn load(
        config: &RealtimeConfig,
        shards: &[PathBuf],
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
    ) -> Result<Self, String> {
        // The weights go to the persistent pool, as Voxtral's do.
        let model = device.memory_persistent_allocations((), |()| {
            load_shards(Self::init(config, device), shards, dtype, read)
        })?;
        Ok(Self {
            model,
            config: config.clone(),
            device: device.clone(),
            dtype,
        })
    }

    /// The model `config` describes with every weight zero, in `dtype`; see
    /// [`crate::voxtral::model::Voxtral::zeroed`].
    pub fn zeroed(config: &RealtimeConfig, dtype: DType, device: &Device) -> Self {
        let model = Self::init(config, device).map(&mut Zeros { dtype });
        Self {
            model,
            config: config.clone(),
            device: device.clone(),
            dtype,
        }
    }

    fn init(config: &RealtimeConfig, device: &Device) -> Model {
        Model {
            audio_tower: AudioEncoder::init(&config.audio_config, device),
            multi_modal_projector: Projector::new(
                config.audio_config.hidden_size * config.downsample_factor,
                config.text_config.hidden_size,
                config.projector_hidden_act,
                device,
            ),
            language_model: LanguageModel::init(&config.text_config, device),
        }
    }

    /// Hand the device memory nothing holds any more back to the driver; see
    /// [`crate::voxtral::model::Voxtral::release_scratch`].
    pub fn release_scratch(&self) {
        self.device.memory_cleanup();
        if let Err(err) = self.device.sync() {
            log::warn!("syncing the device after releasing its memory failed: {err}");
        }
    }

    /// The audio embeddings of the spectrogram `mel` `(N_MELS, frames)`, one
    /// per token.
    ///
    /// The spectrogram is padded to whole blocks of the encoder's attention
    /// and the projector run over all of them, so that every clip with as
    /// many blocks runs it at one shape; CubeCL tunes a matmul per shape. The
    /// embeddings past the clip's are the padding's.
    pub fn encode_audio(&self, mel: &[f32], taps: &mut Taps) -> Result<AudioTokens, String> {
        let mels = self.config.audio_config.num_mel_bins;
        let frames = mel.len() / mels;
        let per_token = self.config.audio_length_per_tok;
        if frames == 0 || !frames.is_multiple_of(per_token) {
            return Err(format!(
                "{frames} mel frames are not a whole number of {per_token}-frame tokens"
            ));
        }
        let features = encoder::features(
            mel,
            mels,
            self.config.mel_frames_per_block(),
            self.dtype,
            &self.device,
        );
        let real = frames / 2;
        let encoded = self.model.audio_tower.forward(features, real, taps);
        // Whole tokens of the padded frames, which a block need not be.
        let fold = self.config.downsample_factor;
        let [padded, _] = encoded.dims();
        let audio = self
            .model
            .multi_modal_projector
            .forward(encoded.narrow(0, 0, padded / fold * fold).unsqueeze());
        let tokens = frames / per_token;
        taps.record("proj", &audio.clone().narrow(0, 0, tokens));
        Ok(AudioTokens { audio, tokens })
    }

    /// Greedy decoding over `audio` `(tokens, hidden)`, `input_ids` the
    /// prompt over its first positions, with the decoder conditioned on a
    /// delay of `delay_tokens`. Writes a token for every audio position after
    /// the prompt but the last, as `transformers` does, or until the
    /// end-of-sequence token, which it includes.
    ///
    /// `forced` feeds those tokens back instead of the model's own and stops
    /// after them, as [`crate::voxtral::model::Voxtral::generate`]'s does;
    /// `limit` stops after that many tokens.
    ///
    /// The steps replay a captured graph, see [`Self::decode_captured`],
    /// unless `forced` or the taps ask for what a graph cannot give: tokens
    /// of the caller's, and the logits of every step.
    pub fn generate(
        &self,
        input_ids: &[u32],
        audio: &AudioTokens,
        delay_tokens: usize,
        forced: Option<&[u32]>,
        limit: Option<usize>,
        taps: &mut Taps,
    ) -> Result<Vec<u32>, String> {
        let positions = audio.tokens;
        let prompt_len = input_ids.len();
        if prompt_len == 0 || positions <= prompt_len {
            return Err(format!(
                "{positions} audio tokens leave nothing to write after a {prompt_len}-token prompt"
            ));
        }
        let steps = positions - prompt_len;
        let steps = forced.map_or(steps, |f| f.len().min(steps));
        let steps = limit.map_or(steps, |limit| limit.min(steps));
        let lm = &self.model.language_model;
        let capacity = positions.next_multiple_of(CACHE_GRANULE);
        // The audio as long as the caches, so that the row a step adds is
        // looked up in a tensor of the same shape for every clip they fit.
        let audio = {
            let [rows, hidden] = audio.audio.dims();
            if rows >= capacity {
                audio.audio.clone().narrow(0, 0, capacity)
            } else {
                let zeros = Tensor::zeros([capacity - rows, hidden], (&self.device, self.dtype));
                Tensor::cat(vec![audio.audio.clone(), zeros], 0)
            }
        };
        let mut state =
            TransformerState::new(&self.config.text_config, capacity, self.dtype, &self.device);
        let t_cond = time_embedding(
            delay_tokens,
            self.config.text_config.hidden_size,
            self.dtype,
            &self.device,
        );
        taps.record("t_cond", &t_cond);
        lm.model.transformer.condition(&t_cond, &mut state);

        let embeds = lm.embed(input_ids, &self.device)
            + audio.clone().narrow(0, 0, prompt_len).unsqueeze::<3>();
        taps.record("dec.embeds", &embeds);
        let hidden = lm.model.transformer.forward(embeds, 0, &mut state, taps);
        let logits = lm.logits(hidden.narrow(1, prompt_len - 1, 1));

        if forced.is_some() || taps.is_on() {
            return self.decode_eager(logits, &audio, prompt_len, steps, forced, &mut state, taps);
        }
        self.decode_captured(logits, audio, prompt_len, steps, state)
    }

    /// The steps after the prompt as plain operations, reading each token
    /// back: what `forced` and the taps need, which the captured steps of
    /// [`Self::decode_captured`] cannot give.
    #[allow(clippy::too_many_arguments)]
    fn decode_eager(
        &self,
        mut logits: Tensor<1>,
        audio: &Tensor<2>,
        prompt_len: usize,
        steps: usize,
        forced: Option<&[u32]>,
        state: &mut TransformerState,
        taps: &mut Taps,
    ) -> Result<Vec<u32>, String> {
        let lm = &self.model.language_model;
        let mut tokens = Vec::with_capacity(steps);
        for step in 0..steps {
            taps.record_with(|| format!("logits.{step}"), &logits);
            // A failed read is the request's error, not a panic; see
            // `Voxtral::generate`.
            let token = logits
                .argmax(0)
                .try_into_scalar::<i64>()
                .map_err(|err| format!("reading the next token failed: {err}"))?;
            let token = u32::try_from(token).map_err(|_| "the argmax is not a token id")?;
            tokens.push(token);
            let next = forced.map_or(token, |f| f[step]);
            if (forced.is_none() && token == EOS) || step + 1 == steps {
                break;
            }
            let pos = i64::try_from(prompt_len + step).map_err(|_| "a position past i64")?;
            let pos = Tensor::<1, Int>::from_data([pos], &self.device);
            let embeds = lm.embed(&[next], &self.device)
                + audio.clone().select(0, pos.clone()).unsqueeze::<3>();
            let hidden = lm.model.transformer.forward_at(embeds, &pos, state);
            logits = lm.logits(hidden);
        }
        Ok(tokens)
    }

    /// The steps after the prompt, `logits` the prompt's last, with the step
    /// captured once as a graph and replayed; see [`Step`]. Every token stays
    /// on the device, fed to the next step there, and the host reads them
    /// once, after the last step: the number of steps is known up front, so
    /// all a read per step would buy is stopping at the end-of-sequence
    /// token, which the model writes, if at all, at the end of the audio.
    /// What follows it is dropped.
    fn decode_captured(
        &self,
        logits: Tensor<1>,
        audio: Tensor<2>,
        prompt_len: usize,
        steps: usize,
        state: TransformerState,
    ) -> Result<Vec<u32>, String> {
        let capacity = audio.dims()[0];
        let buffers = Rc::new(RefCell::new(Step {
            state,
            token: Tensor::zeros([1], &self.device),
            pos: Tensor::zeros([1], &self.device),
            tokens: Tensor::zeros([capacity], &self.device),
        }));
        let lm = self.model.language_model.clone();
        let step = Rc::clone(&buffers);
        let mut run: Box<dyn FnMut() -> Tensor<1, Int>> = Box::new(move || {
            let step = &mut *step.borrow_mut();
            let pos = step.pos.clone();
            let embeds = lm
                .model
                .embed_tokens
                .forward(step.token.clone().reshape([1, 1]))
                + audio.clone().select(0, pos.clone()).unsqueeze::<3>();
            let hidden = lm
                .model
                .transformer
                .forward_at(embeds, &pos, &mut step.state);
            let next = lm.logits(hidden).argmax(0);
            step.tokens.inplace(|tokens| {
                tokens.select_assign(0, pos, next.clone(), IndexingUpdateOp::Assign)
            });
            step.token
                .inplace(|token| token.slice_assign(0..1, next.clone()));
            next
        });
        let graph = if steps > 1 {
            // The runs before and during the capture write their keys and
            // values at the last position, which no step reaches, and a
            // token of their own, overwritten below. The first run compiles
            // and tunes the step's kernels outside the capture, which would
            // otherwise keep every buffer the tuning allocates.
            buffers
                .borrow_mut()
                .write_position(capacity - 1, &self.device);
            run()
                .try_into_data()
                .map_err(|err| format!("running the decoding step failed: {err}"))?;
            Some(capture(&self.device, run))
        } else {
            None
        };

        // The prompt's last logits give the first token, at the prompt's
        // last position.
        let first = logits.argmax(0);
        {
            let step = &mut *buffers.borrow_mut();
            step.write_position(prompt_len - 1, &self.device);
            let at = step.pos.clone();
            step.tokens.inplace(|tokens| {
                tokens.select_assign(0, at, first.clone(), IndexingUpdateOp::Assign)
            });
            step.token.inplace(|token| token.slice_assign(0..1, first));
        }
        if let Some(mut graph) = graph {
            for step in 0..steps - 1 {
                buffers
                    .borrow_mut()
                    .write_position(prompt_len + step, &self.device);
                // Safety: every buffer the step reads or writes is the
                // model's, `buffers`' or the closure's, all alive until the
                // graph is dropped below; the position written above and the
                // read after the loop go through the same device client as
                // the replay; and nothing else touches those buffers.
                let _ = unsafe { graph.replay() };
            }
            // Read below, after the last replay; the graph goes first, while
            // every buffer it was captured on is still there.
            let tokens = buffers.borrow().tokens.clone();
            let read = tokens.narrow(0, prompt_len - 1, steps).try_into_data();
            drop(graph);
            return read_tokens(read);
        }
        let tokens = buffers.borrow().tokens.clone();
        read_tokens(tokens.narrow(0, prompt_len - 1, steps).try_into_data())
    }
}

/// The buffers a captured decoding step reads and writes, in place, at the
/// addresses it was captured with: the decoder's caches, the token the step
/// reads and the position it is at, both written before each replay or by
/// the step before, and every token so far, by position.
struct Step {
    state: TransformerState,
    token: Tensor<1, Int>,
    pos: Tensor<1, Int>,
    tokens: Tensor<1, Int>,
}

impl Step {
    /// Writes `pos` into the position buffer, in place: it is what a captured
    /// step reads its position from, so it must stay where it is.
    fn write_position(&mut self, pos: usize, device: &Device) {
        let pos = i64::try_from(pos).expect("a position fits in i64");
        let at = Tensor::<1, Int>::from_data([pos], device);
        self.pos.inplace(|buffer| buffer.slice_assign(0..1, at));
    }
}

/// The token ids of a read, up to the end-of-sequence token, which they
/// include. A failed read — the device out of memory, say — is the request's
/// error, not a panic; see `Voxtral::generate`.
fn read_tokens(read: Result<TensorData, burn::tensor::ExecutionError>) -> Result<Vec<u32>, String> {
    let ids = read
        .map_err(|err| format!("reading the tokens failed: {err}"))?
        .convert::<i64>()
        .try_into_vec::<i64>()
        .map_err(|err| format!("reading the tokens failed: {err:?}"))?;
    let mut tokens = Vec::with_capacity(ids.len());
    for id in ids {
        let token = u32::try_from(id).map_err(|_| "the argmax is not a token id")?;
        tokens.push(token);
        if token == EOS {
            break;
        }
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_embedding_is_cos_then_sin() {
        let device = Device::default();
        let t = time_embedding(6, 8, DType::F32, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        // f_k = 10000^(-k / 4): 1, 0.1, 0.01, 0.001.
        let expected: Vec<f32> = [1.0f32, 0.1, 0.01, 0.001]
            .iter()
            .map(|f| (6.0 * f).cos())
            .chain([1.0f32, 0.1, 0.01, 0.001].iter().map(|f| (6.0 * f).sin()))
            .collect();
        for (a, b) in t.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{t:?} against {expected:?}");
        }
    }
}
