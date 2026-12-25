// SPDX-License-Identifier: GPL-3.0-only
//! The engine the `/v1` handlers drive: which device to run on, where the
//! files are, how a request becomes a prompt, and how the tokens that come
//! back become a transcript. The model itself is in [`crate::voxtral`].

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Error, Result};
use burn::prelude::Device;
use burn::tensor::DType;
use log::{debug, info, warn};
use tekken::Tekkenizer;

use crate::memory;
use crate::progress::{Measure, Phase, Report, Step, Tracker};
use crate::voxtral::Precision;
use crate::voxtral::audio::{self, CHUNK_SAMPLES, SAMPLE_RATE};
use crate::voxtral::config::VoxtralConfig;
use crate::voxtral::decode::{Scoring, TokenScore, depth_for};
use crate::voxtral::model::{
    RESERVED_POSITIONS, Taps, Voxtral, WARM_UP_CHUNKS, prompt_tokens, warm_up_positions,
};
use crate::voxtral::realtime::config::{RealtimeConfig, Streaming};
use crate::voxtral::realtime::{self, VoxtralRealtime};
use crate::words;

/// Longest transcript, in tokens. It also sizes the key/value caches, see
/// [`Voxtral::generate`].
pub const MAX_NEW_TOKENS: usize = 1000;

/// What the warm-up feeds the decoder, see [`VoxtralEngine::warm_up`]. Any
/// tokens do: only the shapes they run at matter. Three, so the steady state
/// after the first step's compile is reached too.
const WARM_UP_TOKENS: [u32; 3] = [0; 3];

/// `<s>`, `[INST]` and `[BEGIN_AUDIO]`, which open the prompt.
const PROMPT_OPEN: [u32; 3] = [1, 3, 25];
/// `[/INST]`, which closes the audio.
const INST_CLOSE: u32 = 4;
/// `[TRANSCRIBE]`, which asks for a transcript rather than an answer.
const TRANSCRIBE: u32 = 34;

#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "flex"
)))]
compile_error!(
    "build with one accelerator: `cuda`, `rocm`, `vulkan` or `metal` (or `flex`, the CPU)"
);

/// The accelerator this build was compiled for, as the manifest names it.
///
/// One build serves one accelerator: Burn's backends are cargo features, and
/// the asset that carries this binary declares the matching `accel`. Every one
/// is a GPU; the models are too big for a CPU build to be worth shipping.
pub const BUILT_FOR: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "rocm") {
    "rocm"
} else if cfg!(feature = "vulkan") {
    "vulkan"
} else if cfg!(feature = "flex") {
    "cpu"
} else {
    "metal"
};

/// The entries a first load's warm-up of Voxtral writes to the kernel cache,
/// which is what its progress is measured against: tuning results and
/// compiled kernels, each with a record beside it, counted from an empty
/// cache for each accelerator (see `docs/port-notes.md`); Metal uses Vulkan's
/// count. Only the pace of the bar rides on it: past the estimate it slows
/// down short of the end rather than stopping, see `progress::estimate`.
const WARM_UP_CACHE_ENTRIES: u64 = if cfg!(feature = "cuda") {
    1166
} else if cfg!(feature = "rocm") {
    351
} else {
    553
};

/// [`WARM_UP_CACHE_ENTRIES`] for Voxtral Realtime. Only CUDA's is measured;
/// the others are Voxtral's counts scaled by the ratio CUDA's bear.
const REALTIME_WARM_UP_CACHE_ENTRIES: u64 = if cfg!(feature = "cuda") {
    1350
} else if cfg!(feature = "rocm") {
    406
} else {
    640
};

/// The clips Voxtral Realtime's warm-up transcribes, in blocks of the
/// encoder's attention (15 seconds each): the first clip of every set of
/// shapes a clip of up to [`REALTIME_WARM_UP_CLIP_SECONDS`] runs at.
///
/// The blocks are a batch, so a clip runs the tower at its block count and
/// 750 frames a block, and the projector at a quarter of those; CubeCL tunes
/// each at its sizes rounded up to a power of two. Four blocks share three's
/// buckets: `the_realtime_warm_up_covers_every_clip` checks it. A clip's
/// decoding steps are [`VoxtralRealtime::warm_up_steps`]'.
const REALTIME_WARM_UP_BLOCKS: [usize; 3] = [1, 2, 3];

/// The longest clip, in seconds, whose encoder shapes Voxtral Realtime's
/// warm-up tunes: what four blocks hold behind the padding a clip gets.
///
/// Not longer, for the reason [`crate::voxtral::model::WARM_UP_MAX_CHUNKS`]
/// gives and more so: the tower attends over every block of a clip at once,
/// and seventeen blocks took the card to 18 GB against the model's 7. A
/// session encodes a chunk at a time and is not bounded by this.
///
/// Read by the test that holds [`REALTIME_WARM_UP_BLOCKS`] to it.
#[cfg_attr(not(test), allow(dead_code))]
const REALTIME_WARM_UP_CLIP_SECONDS: usize = 50;

/// How many of [`WARM_UP_CHUNKS`], and of [`REALTIME_WARM_UP_BLOCKS`], a load
/// that finds its kernels built warms up: the first clips, the ones nearly
/// every dictation runs at.
///
/// The rest are there to be tuned, and tuning is kept with the kernels and
/// keyed, like the marker that says it is done, on this build. Once built,
/// a shape costs a load only the time to read its kernels back, which a
/// request at that shape pays on its own in a fraction of what running every
/// clip on every load would.
const LOAD_WARM_UP_CHUNKS: usize = 1;

/// [`LOAD_WARM_UP_CHUNKS`] for Voxtral Realtime: three blocks, every clip
/// the warm-up runs; a load leaves out only the deeper decoding steps.
const LOAD_WARM_UP_BLOCKS: usize = 3;

/// The longest session, in seconds, whose decoding steps Voxtral Realtime's
/// warm-up tunes: five minutes. A longer one tunes the steps past its depth
/// its first time.
const REALTIME_WARM_UP_MAX_SECONDS: usize = 300;

/// The silence Voxtral Realtime's warm-up streams through a session, in
/// seconds: enough for its decoder to take steps.
const REALTIME_WARM_UP_STREAM_SECONDS: usize = 3;

/// What the device must keep free beyond a clip's estimate, see
/// [`clip_bytes`]: room for the kernels a first run of a shape compiles, which
/// CUDA keeps loaded outside the pools, for the estimate's error, and for the
/// display and the other programs on the card.
const HEADROOM_BYTES: u64 = 3 << 29;

/// The pool memory a clip of `chunks` 30-second chunks is estimated to take
/// at its first run, its kernels' tuning included, from what the first
/// warm-up clip's, of one chunk, took: `one`.
///
/// Tuning dominates it: CubeCL benchmarks every candidate kernel of an
/// operation at its shape's bucket, each size rounded up to a power of two,
/// and the pools keep the pages of all of them until a cleanup. So a clip
/// takes what one chunk does times its buckets' growth, which the prompt's
/// shows (the tower's groups grow with it up to [`ENCODE_GROUP`] chunks and
/// then stop), and half again for the spread between operations. Measured on
/// an RTX 3090 (CUDA), Voxtral Mini and Small: see `docs/port-notes.md`.
///
/// [`ENCODE_GROUP`]: crate::voxtral::model::ENCODE_GROUP
fn clip_bytes(one: u64, chunks: usize, tokens_per_chunk: usize) -> u64 {
    let bucket = |chunks| prompt_tokens(chunks, tokens_per_chunk).next_power_of_two() as u64;
    one.saturating_mul(bucket(chunks)) / bucket(1) * 3 / 2
}
/// Encoder and decoder layers the kernel build keeps, see
/// [`VoxtralEngine::build_kernels`]: two, so that what runs between one layer
/// and the next is there too.
const BUILD_LAYERS: usize = 2;

/// Where CubeCL keeps this backend's kernels, when the daemon grants a place.
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// The device this build runs on, and the name `GET /v1/status` reports.
///
/// The daemon sends the accelerator it resolved for the installed asset, or
/// nothing. A build has exactly one backend compiled in, so the request is a
/// cross-check rather than a choice, and a mismatch is worth a line in the log
/// because it means the wrong asset was installed for the host.
pub fn select_device(requested: Option<&str>) -> (Device, &'static str) {
    if let Some(d) = requested.map(str::trim).filter(|s| !s.is_empty())
        && !d.eq_ignore_ascii_case(BUILT_FOR)
    {
        warn!("the daemon asked for {d:?} but this build only has {BUILT_FOR}; using {BUILT_FOR}");
    }
    // One arm per backend, in the order a build that somehow enabled several
    // would prefer them: cargo features are additive, so the arms have to
    // exclude each other by hand.
    #[cfg(feature = "cuda")]
    return (Device::cuda(0), "cuda");
    #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
    return (Device::rocm(0), "rocm");
    #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "vulkan"))]
    return (
        Device::vulkan(burn::prelude::DeviceKind::DefaultDevice),
        "vulkan",
    );
    // Not shipped: the CPU build checks a checkpoint's weights where no GPU
    // is free, every weight dense.
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        feature = "flex"
    ))]
    return (Device::flex(), "cpu");
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "flex")
    ))]
    (Device::metal(), "metal")
}

/// The dtype the weights are cast to: f16 on every accelerator, and f32 on a
/// device without it.
///
/// f16 halves the weights and their bandwidth, and of the two 16-bit types it
/// keeps more mantissa bits; what bf16 buys instead is range, which Voxtral's
/// activations do not need. bf16, the dtype the checkpoints ship in, is also
/// not one every CubeCL backend compiles, whatever `supports_dtype` reports
/// (see `docs/port-notes.md`). f32 is the last resort: exact, but twice the
/// memory.
pub fn model_dtype(device: &Device) -> DType {
    if device.supports_dtype(DType::F16) {
        DType::F16
    } else {
        DType::F32
    }
}

/// Which of the decoder's weights a load keeps as Q4_K and Q6_K blocks on
/// `device`: as `VOXTRAL_WEIGHTS` says, Q4_K_M with a Q6_K head by default
/// (see [`Precision::parse`]), where `burn-kquant`'s kernels run, and none
/// elsewhere.
pub fn model_precision(device: &Device) -> Result<Precision> {
    if !burn_kquant::available(device) {
        return Ok(Precision::DENSE);
    }
    Precision::from_env().map_err(Error::msg)
}

/// The most memory one of CubeCL's throughput probes may take. Without a bound
/// a first load's bandwidth probes allocate two buffers of 1 GiB each on top of
/// the model.
const MAX_PROBE_BYTES: u64 = 128 * 1024 * 1024;

/// The most scratch a tune reads before each timing, to clear the GPU's
/// last-level cache. No GPU runtime reports that cache's size, so without a
/// bound the read is 256 MiB, held on top of the model while a first load
/// tunes. 64 MiB is still more than the last-level cache of most GPUs.
const MAX_COLD_READ_BYTES: u64 = 64 * 1024 * 1024;

/// The most memory an attention candidate may ask for its partial results and
/// still be raced. An attention split along its keys keeps one for each split,
/// and a tune holds enough for the largest candidate it races.
const MAX_WORKSPACE_BYTES: u64 = 80 * 1024 * 1024;

/// The stack a CUDA thread keeps, and the most a raced candidate may spill to
/// it. The driver reserves the stack for every thread the GPU can hold: its
/// own default, 1 KiB, takes 123 MiB of an RTX 3090. A kernel that needs more
/// raises it when it launches, and a memory cleanup lowers it again.
const MIN_STACK_BYTES: u64 = 32;

/// Configure CubeCL: where it keeps compiled kernels, how much memory its
/// tuning may take, and which stream the work runs on.
///
/// CubeCL compiles every kernel it meets at runtime and keeps them on disk so
/// only the first run of a build pays. Left to itself it writes under
/// `$HOME`, which the sandbox mounts read-only, so it would recompile on every
/// load.
///
/// It also gives every thread a stream of its own, and every stream memory
/// pools of its own. Transcriptions run on tokio's blocking pool, whose idle
/// threads exit after ten seconds, so requests further apart than that each
/// land on a new thread, and so on new pools, until the card runs out. The
/// engine runs one request at a time anyway, so one stream for everything
/// costs nothing.
///
/// Must run before the first device is created: the configuration is frozen
/// the first time anything reads it.
pub fn configure_cubecl(cache_dir: Option<&Path>) {
    use burn::cubecl::config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig, StreamPolicy};

    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    // What a first load's tuning may hold on top of the model. The
    // environment's own values, read above, win:
    // CUBECL_THROUGHPUT_PROBE_MAX_BYTES, CUBECL_AUTOTUNE_COLD_READ_MAX_BYTES,
    // CUBECL_AUTOTUNE_WORKSPACE_MAX_BYTES, CUBECL_MIN_STACK_BYTES and
    // CUBECL_MAX_RACED_SPILL_BYTES.
    config
        .throughput
        .max_probe_bytes
        .get_or_insert(MAX_PROBE_BYTES);
    config
        .autotune
        .max_cold_read_bytes
        .get_or_insert(MAX_COLD_READ_BYTES);
    config
        .autotune
        .max_workspace_bytes
        .get_or_insert(MAX_WORKSPACE_BYTES);
    if cfg!(feature = "cuda") {
        // One attention candidate spills 6984 bytes a thread: launching it in
        // a race would take 840 MiB of an RTX 3090.
        config
            .compilation
            .min_stack_bytes
            .get_or_insert(MIN_STACK_BYTES);
        config
            .compilation
            .max_raced_spill_bytes
            .get_or_insert(MIN_STACK_BYTES);
    }
    if let Some(dir) = cache_dir {
        config.environment.path = CacheConfig::Directory(dir.to_path_buf());
        let _ = CACHE_DIR.set(dir.to_path_buf());
    }
    config.streaming.policy = StreamPolicy::Single;
    // `false` means something already read the configuration and this call is
    // too late to matter. Nothing touches a device before `main` calls this,
    // so it is a guard rather than a case to handle.
    if !CubeClRuntimeConfig::try_set(config) {
        warn!("the CubeCL configuration was already read; it keeps its defaults");
    }
}

/// The `config.json` of either model this backend runs.
#[derive(Debug, Clone)]
enum Checkpoint {
    Voxtral(VoxtralConfig),
    Realtime(RealtimeConfig),
}

impl Checkpoint {
    /// Read the `config.json` at `path`, whichever model's it is.
    fn read(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        let config = if RealtimeConfig::is_realtime(&json) {
            RealtimeConfig::from_json(&json).map(Self::Realtime)
        } else {
            VoxtralConfig::from_json(&json).map(Self::Voxtral)
        };
        config.with_context(|| format!("parsing {}", path.display()))
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Voxtral(_) => "Voxtral",
            Self::Realtime(_) => "Voxtral Realtime",
        }
    }

    /// The same model with at most `layers` encoder and decoder layers.
    fn truncated(mut self, layers: usize) -> Self {
        match &mut self {
            Self::Voxtral(c) => {
                c.audio_config.num_hidden_layers = c.audio_config.num_hidden_layers.min(layers);
                c.text_config.num_hidden_layers = c.text_config.num_hidden_layers.min(layers);
            }
            Self::Realtime(c) => {
                c.audio_config.num_hidden_layers = c.audio_config.num_hidden_layers.min(layers);
                c.text_config.num_hidden_layers = c.text_config.num_hidden_layers.min(layers);
            }
        }
        self
    }

    /// The kernel-cache entries a first warm-up writes, see
    /// [`WARM_UP_CACHE_ENTRIES`].
    fn warm_up_entries(&self) -> u64 {
        match self {
            Self::Voxtral(_) => WARM_UP_CACHE_ENTRIES,
            Self::Realtime(_) => REALTIME_WARM_UP_CACHE_ENTRIES,
        }
    }
}

/// The model an engine runs.
// One lives per process; boxing the larger one would buy nothing.
#[allow(clippy::large_enum_variant)]
enum Model {
    Voxtral(Voxtral),
    Realtime {
        model: VoxtralRealtime,
        streaming: Streaming,
        /// `<s>` and a `[STREAMING_PAD]` over each token of the left padding
        /// and the delay.
        prompt: Vec<u32>,
    },
}

impl Model {
    /// `checkpoint`'s model with every weight zero, see [`Voxtral::zeroed`].
    fn zeroed(
        checkpoint: &Checkpoint,
        tokenizer: &Tekkenizer,
        tekken_json: &str,
        dtype: DType,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        Ok(match checkpoint {
            Checkpoint::Voxtral(config) => {
                Self::Voxtral(Voxtral::zeroed(config, dtype, precision, device))
            }
            Checkpoint::Realtime(config) => {
                let streaming = realtime_streaming(config, tekken_json)?;
                Self::Realtime {
                    model: VoxtralRealtime::zeroed(config, dtype, precision, device),
                    prompt: realtime_prompt(tokenizer, &streaming)?,
                    streaming,
                }
            }
        })
    }

    fn release_scratch(&self) {
        match self {
            Self::Voxtral(model) => model.release_scratch(),
            Self::Realtime { model, .. } => model.release_scratch(),
        }
    }
}

/// A loaded Voxtral model ready to transcribe 16 kHz mono audio.
pub struct VoxtralEngine {
    model: Model,
    tokenizer: Tekkenizer,
    mel_filters: Vec<f32>,
    device_name: &'static str,
    /// What a clip of one chunk took the pools at its first run, tuning
    /// included, which [`clip_bytes`] sizes longer clips from: measured by the
    /// warm-up of the load that built the kernels and kept with its marker
    /// (see [`warm_marker_for`]). `None` for Voxtral Realtime.
    chunk_bytes: Option<u64>,
}

/// A transcript, and when asked for, its text's characters traced to the
/// tokens that wrote them, with their scores, for [`crate::words`].
pub struct Transcript {
    pub text: String,
    pub scored: Option<words::Scored>,
}

impl Transcript {
    /// The transcripts of an audio's `pieces`, in order, as one: their texts
    /// a space apart, those without a word left out, and their words where
    /// every piece has them.
    fn joined(mut pieces: Vec<Self>) -> Self {
        if pieces.len() == 1 {
            return pieces.remove(0);
        }
        let pieces: Vec<Self> = pieces.into_iter().filter(|p| !p.text.is_empty()).collect();
        let text = pieces
            .iter()
            .map(|p| p.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let scored = pieces
            .into_iter()
            .map(|p| p.scored)
            .collect::<Option<Vec<_>>>()
            .filter(|parts| !parts.is_empty())
            .map(words::Scored::joined);
        Self { text, scored }
    }
}

impl VoxtralEngine {
    /// Load the model from a directory containing `config.json`, `tekken.json`
    /// and the `*.safetensors` shards, then warm it up, reporting how far it
    /// has got into `report` as it goes.
    pub fn load(
        model_dir: &Path,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<Self> {
        let files = resolve_files(model_dir)?;
        let config = Checkpoint::read(&files.config)?;
        let marker = warm_marker_for(model_dir);
        let phase = if marker.as_ref().is_some_and(|m| m.exists()) {
            Phase::Loading
        } else {
            Phase::InitialSetup
        };
        let known = marker.as_deref().and_then(read_chunk_bytes);
        info!(
            "loading {} from {} ({phase:?})",
            config.name(),
            model_dir.display()
        );
        let tracker = Tracker::new(phase, report);
        let engine = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            // Stops the sampler however this ends, a panic included: the
            // scope waits for it before it lets a panic through.
            let _finish = Finish(&tracker);
            Self::load_tracked(&files, &config, device, phase, known, &tracker)
        })?;
        mark_warm(marker.as_deref(), engine.chunk_bytes);
        Ok(engine)
    }

    /// Compile and tune the kernels a load of the model in `model_dir` needs,
    /// from its `config.json` and `tekken.json` alone, so that they can be
    /// built while the weights are still on their way.
    ///
    /// The kernels depend on the shapes, dtypes and layouts the model runs at,
    /// not on its weights, so this runs the warm-up on a model whose weights
    /// are zeros. Every encoder layer runs the same kernels at the same
    /// shapes, and so does every decoder layer, so it keeps [`BUILD_LAYERS`]
    /// of each. A later load of the model then finds them cached and is not an
    /// initial setup. Its memory is handed back before this returns, so the
    /// load that follows has the device to itself.
    pub fn build_kernels(
        model_dir: &Path,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<()> {
        let config = Checkpoint::read(&model_dir.join("config.json"))?.truncated(BUILD_LAYERS);
        let tekken_path = model_dir.join("tekken.json");
        let tokenizer = Tekkenizer::from_file(&tekken_path).map_err(Error::msg)?;
        let tekken_json = std::fs::read_to_string(&tekken_path)?;
        let (device, device_name) = select_device(device);
        let dtype = model_dtype(&device);
        let precision = model_precision(&device)?;
        info!(
            "building {}'s kernels from {} on {device_name}, in {dtype:?}, the decoder's weights {}",
            config.name(),
            model_dir.display(),
            precision.tag()
        );
        let tracker = Tracker::new(Phase::InitialSetup, report);
        let built = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            let _finish = Finish(&tracker);
            let engine = Self {
                model: Model::zeroed(&config, &tokenizer, &tekken_json, dtype, precision, &device)?,
                tokenizer,
                mel_filters: audio::mel_filters(),
                device_name,
                chunk_bytes: None,
            };
            let done = Arc::new(AtomicU64::new(0));
            tracker.enter(
                Step::BuildingKernels,
                Measure::warm_up(
                    config.warm_up_entries(),
                    Arc::clone(&done),
                    engine.warm_up_parts(true),
                ),
            );
            engine.warm_up(&done, true)
        });
        device.memory_cleanup();
        if let Err(err) = device.sync() {
            warn!("syncing the device after building the kernels failed: {err}");
        }
        mark_warm(warm_marker_for(model_dir).as_deref(), built?);
        Ok(())
    }

    /// Whether a load of the model in `model_dir` would find its kernels
    /// built by this build.
    pub fn kernels_built(model_dir: &Path) -> bool {
        warm_marker_for(model_dir).is_some_and(|marker| marker.exists())
    }

    /// [`Self::load`] under its tracker.
    fn load_tracked(
        files: &ModelFiles,
        config: &Checkpoint,
        device: Option<&str>,
        phase: Phase,
        known: Option<u64>,
        tracker: &Tracker<'_>,
    ) -> Result<Self> {
        let (device, device_name) = select_device(device);
        let dtype = model_dtype(&device);
        let precision = model_precision(&device)?;
        info!(
            "on {device_name}, in {dtype:?}, the decoder's weights {}",
            precision.tag()
        );
        let cache_dir = CACHE_DIR.get().map(PathBuf::as_path);
        let started = std::time::Instant::now();
        let total = files.weights.iter().try_fold(0, |sum, shard| {
            std::fs::metadata(shard).map(|m| sum + m.len())
        })?;
        let read = Arc::new(AtomicU64::new(0));
        tracker.enter(
            Step::LoadingWeights,
            Measure::Bytes {
                read: Arc::clone(&read),
                total,
            },
        );
        let tokenizer = Tekkenizer::from_file(&files.tokenizer).map_err(Error::msg)?;
        let model = match config {
            Checkpoint::Voxtral(config) => Model::Voxtral(
                Voxtral::load(
                    config,
                    &files.weights,
                    dtype,
                    &device,
                    &read,
                    precision,
                    cache_dir,
                )
                .map_err(Error::msg)?,
            ),
            Checkpoint::Realtime(config) => {
                let streaming =
                    realtime_streaming(config, &std::fs::read_to_string(&files.tokenizer)?)
                        .with_context(|| format!("parsing {}", files.tokenizer.display()))?;
                Model::Realtime {
                    model: VoxtralRealtime::load(
                        config,
                        &files.weights,
                        dtype,
                        &device,
                        &read,
                        precision,
                        cache_dir,
                    )
                    .map_err(Error::msg)?,
                    prompt: realtime_prompt(&tokenizer, &streaming)?,
                    streaming,
                }
            }
        };
        info!("{} mapped in {:.1?}", config.name(), started.elapsed());
        let mut engine = Self {
            model,
            tokenizer,
            mel_filters: audio::mel_filters(),
            device_name,
            chunk_bytes: None,
        };
        let step = match phase {
            Phase::InitialSetup => Step::BuildingKernels,
            Phase::Loading => Step::WarmingUp,
        };
        let built = phase == Phase::InitialSetup;
        let done = Arc::new(AtomicU64::new(0));
        tracker.enter(
            step,
            Measure::warm_up(
                config.warm_up_entries(),
                Arc::clone(&done),
                engine.warm_up_parts(built),
            ),
        );
        let measured = engine.warm_up(&done, built)?;
        // A load that finds the kernels built tunes nothing, so its own
        // measure is short of what a first run takes; the build's is kept.
        engine.chunk_bytes = if built { measured } else { known.or(measured) };
        Ok(engine)
    }

    /// Device label for `GET /v1/status`.
    pub fn device_label(&self) -> &'static str {
        self.device_name
    }

    /// Compile and tune the kernels a transcription runs before the first
    /// request needs them, counting the parts done into `done` (see
    /// [`Self::warm_up_parts`]).
    ///
    /// CubeCL compiles kernels the first time it meets them and tunes each
    /// operation against its candidates per bucket of its shape, so without
    /// this the first request at each bucket pays for all of it. With `build`,
    /// on a load that finds no kernels built for this build, the warm-up runs
    /// a clip of silence at every set of buckets a clip of up to two and a
    /// half minutes reaches (Voxtral Realtime's, fifty seconds) — the encoder,
    /// the projector, the prefill and a few decoding steps — and then a
    /// decoding step at every depth such a clip's transcript, or a session of
    /// five minutes, attends over. Without it, only the first clips and the
    /// steps of the cache a load keeps, see [`LOAD_WARM_UP_CHUNKS`]. A
    /// dictation's context changes no shape: the prompt has no place for it
    /// (see [`crate::vocabulary`]).
    ///
    /// A clip of Voxtral's longer than the first runs only where the device
    /// has room for it, by [`clip_bytes`]: a clip takes the memory a request
    /// of its length does, and its first run, which tunes, takes several
    /// times that. The warm-up stops at the last clip that fits, and a longer
    /// request then builds its kernels when it first comes, if the device has
    /// room for it then (see [`Self::transcribe_with`]).
    ///
    /// A failure fails the load. The warm-up runs what every transcription
    /// runs, so a kernel that will not compile or a card that runs out of
    /// memory here fails each request after it too; better the daemon hears
    /// it now, with the reason, than a backend that says `ready` and never
    /// transcribes.
    ///
    /// Returns what the first clip of Voxtral's took the pools, see
    /// [`VoxtralEngine::chunk_bytes`].
    fn warm_up(&self, done: &AtomicU64, build: bool) -> Result<Option<u64>> {
        let started = std::time::Instant::now();
        let entries = crate::progress::cache_entries();
        let result = match &self.model {
            Model::Voxtral(model) => self.warm_up_voxtral(model, done, build),
            Model::Realtime {
                model,
                streaming,
                prompt,
            } => self
                .warm_up_realtime(model, streaming, prompt, done, build)
                .map(|()| None),
        };
        self.model.release_scratch();
        let measured = result
            .with_context(|| format!("the warm-up failed after {:.1?}", started.elapsed()))?;
        // The entries written are what `WARM_UP_CACHE_ENTRIES` estimates
        // when the cache started empty.
        info!(
            "warmed up in {:.1?} ({} parts, {} new kernel-cache entries)",
            started.elapsed(),
            done.load(Ordering::Relaxed),
            crate::progress::cache_entries().saturating_sub(entries)
        );
        Ok(measured)
    }

    /// The parts [`Self::warm_up`] counts as it goes, with `build` or
    /// without: a clip each, then for Voxtral Realtime a session, then the
    /// decoding steps.
    fn warm_up_parts(&self, build: bool) -> u64 {
        let parts = match &self.model {
            Model::Voxtral(_) => {
                warm_up_clips(&WARM_UP_CHUNKS, LOAD_WARM_UP_CHUNKS, build).len() + 1
            }
            Model::Realtime { .. } => {
                warm_up_clips(&REALTIME_WARM_UP_BLOCKS, LOAD_WARM_UP_BLOCKS, build).len()
                    + 1
                    + usize::from(build)
            }
        };
        parts as u64
    }

    /// [`Self::warm_up`] for Voxtral: a clip of each of [`WARM_UP_CHUNKS`]
    /// the device has room for, then the steps; without `build`, the first
    /// clip and the steps the cache it keeps holds. Returns what the first
    /// clip took the pools.
    fn warm_up_voxtral(
        &self,
        model: &Voxtral,
        done: &AtomicU64,
        build: bool,
    ) -> Result<Option<u64>> {
        let config = model.config();
        let per_chunk = config.audio_tokens_per_chunk();
        let mels = config.audio_config.num_mel_bins;
        let device = model.device();
        let clips = warm_up_clips(&WARM_UP_CHUNKS, LOAD_WARM_UP_CHUNKS, build);
        let mut one = None;
        let mut longest = 0;
        for (i, &chunks) in clips.iter().enumerate() {
            // From empty pools, so that what a clip takes is its own, and what
            // the device has free is what it can have.
            model.release_scratch();
            let free = memory::free(device);
            if let (Some(one), Some(free)) = (one, free) {
                let needed = clip_bytes(one, chunks, per_chunk);
                if needed.saturating_add(HEADROOM_BYTES) > free {
                    info!(
                        "the warm-up stops before a clip of {chunks} chunks, which needs about \
                         {:.1} GiB where the device has {:.1} GiB free; a longer request builds \
                         its kernels when it first comes",
                        memory::gib(needed),
                        memory::gib(free)
                    );
                    done.fetch_add((clips.len() - i) as u64, Ordering::Relaxed);
                    break;
                }
            }
            let started = std::time::Instant::now();
            let held = memory::held(device);
            // Silence's spectrogram or any other: only the shapes matter.
            let features = audio::Features {
                data: vec![0.0; chunks * mels * audio::CHUNK_FRAMES],
                chunks,
            };
            let input_ids = prompt(
                &self.tokenizer,
                chunks * per_chunk,
                config.audio_token_id,
                "en",
            )?;
            let encoded = model.encode_audio(&features, &mut Taps::off());
            // Forced, since the model is right to answer silence with its
            // end-of-sequence token and a run that stops at the prefill
            // warms no decoding step.
            model
                .generate(
                    &input_ids,
                    encoded,
                    MAX_NEW_TOKENS,
                    Some(&WARM_UP_TOKENS),
                    &mut Taps::off(),
                )
                .map_err(|e| anyhow::anyhow!("Failed to warm a clip of {chunks} chunks: {e}"))?;
            let took = memory::held(device).saturating_sub(held);
            // Not under a floor: a pool that had the pages already says little.
            one.get_or_insert(took.max(1 << 26));
            done.fetch_add(1, Ordering::Relaxed);
            longest = chunks;
            info!(
                "warmed a clip of {chunks} chunks in {:.1?}: its pages took {:.2} GiB, \
                 {} free before it",
                started.elapsed(),
                memory::gib(took),
                free.map_or_else(
                    || "unknown".to_string(),
                    |f| format!("{:.2} GiB", memory::gib(f))
                )
            );
        }
        // The clips reach only the first depths of the decoder's cache; a
        // step at each of the others compiles and tunes the rest, as deep as
        // the longest clip run and its transcript reach, where the device has
        // room for a cache that deep.
        model.release_scratch();
        let mut positions = if build {
            warm_up_positions(longest, per_chunk, MAX_NEW_TOKENS)
        } else {
            RESERVED_POSITIONS
        };
        let deeper = model.cache_growth(positions);
        if let Some(free) = memory::free(device)
            && deeper.saturating_add(HEADROOM_BYTES) > free
        {
            info!(
                "the warm-up's decoding steps stop at {RESERVED_POSITIONS} positions: \
                 {positions} need {:.1} GiB where the device has {:.1} GiB free",
                memory::gib(deeper),
                memory::gib(free)
            );
            positions = RESERVED_POSITIONS;
        }
        model
            .warm_up_steps(positions)
            .map_err(|e| anyhow::anyhow!("Failed to warm the decoding steps: {e}"))?;
        done.fetch_add(1, Ordering::Relaxed);
        model.shrink_cache();
        Ok(one)
    }

    /// [`Self::warm_up`] for Voxtral Realtime: a clip of each of
    /// [`REALTIME_WARM_UP_BLOCKS`], a session, then the steps; without
    /// `build`, the first clips and the session.
    fn warm_up_realtime(
        &self,
        model: &VoxtralRealtime,
        streaming: &Streaming,
        prompt: &[u32],
        done: &AtomicU64,
        build: bool,
    ) -> Result<()> {
        let config = model.config();
        let per_token = config.audio_length_per_tok;
        let mels = config.audio_config.num_mel_bins;
        for &blocks in warm_up_clips(&REALTIME_WARM_UP_BLOCKS, LOAD_WARM_UP_BLOCKS, build) {
            let started = std::time::Instant::now();
            // Whole tokens that fill `blocks` blocks of the tower's attention.
            let frames = blocks * config.mel_frames_per_block() / per_token * per_token;
            let encoded = model
                .encode_audio(&vec![0.0; mels * frames], &mut Taps::off())
                .map_err(|e| anyhow::anyhow!("Failed to encode the audio: {e}"))?;
            // Bounded, not forced: the steps a transcription takes are
            // captured and replayed, feeding the model's own tokens back on
            // the device, and that is what the warm-up must run.
            model
                .generate(
                    prompt,
                    &encoded,
                    streaming.delay_tokens,
                    None,
                    Some(WARM_UP_TOKENS.len()),
                    &mut Taps::off(),
                )
                .map_err(|e| anyhow::anyhow!("Failed to warm a clip of {blocks} blocks: {e}"))?;
            done.fetch_add(1, Ordering::Relaxed);
            debug!(
                "warmed a clip of {blocks} blocks in {:.1?}",
                started.elapsed()
            );
        }
        self.warm_up_stream()?;
        done.fetch_add(1, Ordering::Relaxed);
        if !build {
            return Ok(());
        }
        let tokens = (REALTIME_WARM_UP_MAX_SECONDS * SAMPLE_RATE as usize)
            .div_ceil(streaming.samples_per_token)
            + streaming.left_pad_tokens
            + streaming.right_pad_tokens();
        model
            .warm_up_steps(depth_for(tokens - 1), streaming.delay_tokens)
            .map_err(|e| anyhow::anyhow!("Failed to warm the decoding steps: {e}"))?;
        done.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// A realtime session over [`REALTIME_WARM_UP_STREAM_SECONDS`] of
    /// silence, in the pieces the daemon sends: what a session runs that a
    /// clip does not, the encoder a chunk at a time and the decoder at a
    /// session's size.
    fn warm_up_stream(&self) -> Result<()> {
        let mut stream = self.stream()?;
        let silence = vec![0.0; REALTIME_WARM_UP_STREAM_SECONDS * SAMPLE_RATE as usize];
        for piece in silence.chunks(1280) {
            stream.push(piece)?;
        }
        stream.finish()?;
        Ok(())
    }

    /// Transcribe 16 kHz mono f32 audio (the daemon resamples upstream),
    /// scoring its tokens and checking their guesses when `words` asks for
    /// words: nothing is computed for a request that does not.
    ///
    /// Voxtral transcribes audio longer than the device has room for in
    /// pieces of whole 30-second chunks, each its own prompt, the longest the
    /// device has room for by [`clip_bytes`]: the chunks are read one at a
    /// time by the tower anyway, and a piece takes what a clip of its length
    /// does, tuning included on its length's first run.
    pub fn transcribe_with(
        &mut self,
        audio_data: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        words: bool,
    ) -> Result<Transcript> {
        if sample_rate != SAMPLE_RATE {
            warn!("Voxtral expects {SAMPLE_RATE}Hz; got {sample_rate}Hz (daemon should resample)");
        }
        // Voxtral conditions on a `lang:<code>` prompt token and has no
        // auto-detect mode, so the reserved `auto` (and an omitted language)
        // fall back to the model's primary (English). The daemon only sends
        // codes the model supports. Voxtral Realtime takes no language and
        // writes in the one it hears.
        let lang_code = match language {
            Some("auto") | None => "en",
            Some(code) => code,
        };
        let scoring = scoring_for(words);
        let pieces = self.pieces(audio_data);
        if pieces.len() > 1 {
            info!(
                "transcribing {:.1}s of audio in {} pieces of up to {:.0}s, the longest the \
                 device has room for",
                seconds(audio_data.len()),
                pieces.len(),
                seconds(pieces[0].len())
            );
        }
        let mut parts = Vec::with_capacity(pieces.len());
        for piece in pieces {
            parts.push(self.transcribe_piece(piece, lang_code, scoring)?);
        }
        Ok(Transcript::joined(parts))
    }

    /// The pieces [`Self::transcribe_with`] transcribes `audio_data` in: the
    /// whole of it, or for Voxtral where the device has no room for that,
    /// pieces of the most chunks it has room for.
    fn pieces<'a>(&self, audio_data: &'a [f32]) -> Vec<&'a [f32]> {
        let (Model::Voxtral(model), Some(one)) = (&self.model, self.chunk_bytes) else {
            return vec![audio_data];
        };
        let chunks = audio_data.len().div_ceil(CHUNK_SAMPLES);
        if chunks <= 1 {
            return vec![audio_data];
        }
        // The pools are empty: each request hands its memory back.
        let Some(free) = memory::free(model.device()) else {
            return vec![audio_data];
        };
        let per_chunk = model.config().audio_tokens_per_chunk();
        let fits = |n: usize| {
            let positions =
                depth_for(prompt_tokens(n, per_chunk) + MAX_NEW_TOKENS).next_power_of_two();
            clip_bytes(one, n, per_chunk)
                .saturating_add(model.cache_growth(positions))
                .saturating_add(HEADROOM_BYTES)
                <= free
        };
        let longest = (1..=chunks).rev().find(|&n| fits(n)).unwrap_or(1);
        audio_data.chunks(longest * CHUNK_SAMPLES).collect()
    }

    /// [`Self::transcribe_with`] of one piece.
    fn transcribe_piece(
        &self,
        audio_data: &[f32],
        lang_code: &str,
        scoring: Scoring,
    ) -> Result<Transcript> {
        let started = std::time::Instant::now();
        let (tokens, scores) = self.decode_scored(audio_data, lang_code, scoring)?;
        let text = self
            .tokenizer
            .decode(&tokens, tekken::SpecialTokenPolicy::Ignore)
            .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {e}"))?;
        info!(
            "transcribed {:.1}s of audio into {} tokens in {:.1?}",
            seconds(audio_data.len()),
            tokens.len(),
            started.elapsed()
        );
        let cleaned = post_process_transcription(&text);
        let traced = (scores.len() == tokens.len() && !scores.is_empty())
            .then(|| self.scored(&tokens, &scores, &cleaned))
            .flatten();
        Ok(Transcript {
            text: cleaned,
            scored: traced,
        })
    }

    /// The cleaned transcript `cleaned` of `tokens`, its characters traced to
    /// the tokens and their `scores`. `None` if the trace fails, and the
    /// response then carries no words.
    fn scored(
        &self,
        tokens: &[u32],
        scores: &[TokenScore],
        cleaned: &str,
    ) -> Option<words::Scored> {
        let decode = |ids: &[u32]| {
            self.tokenizer
                .decode(ids, tekken::SpecialTokenPolicy::Ignore)
        };
        let pieces = words::token_texts(tokens, decode).ok()?;
        let piece_of = |id: u32| self.piece(id);
        let ends = |next: u32| {
            self.piece(next)
                .is_none_or(|piece| words::ends_word(&piece))
        };
        let per_token = words::scored_tokens(&pieces, scores, tokens, piece_of, ends);
        let traced = words::Scored::from_pieces(&pieces, per_token).after_deletions(cleaned);
        if traced.is_none() {
            warn!("the transcript's words could not be traced to its tokens; sending none");
        }
        traced
    }

    /// The text of token `id`'s piece, empty for a special token: `None`
    /// when the tokenizer knows no such token.
    fn piece(&self, id: u32) -> Option<String> {
        self.tokenizer
            .id_to_byte_piece(id, tekken::SpecialTokenPolicy::Ignore)
            .ok()
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Whether the guess `guess`, of probability `prob`, at the choice
    /// `tokens[i]`, is worth the decoder's check that it is a whole word
    /// (see [`words::worth_checking`]).
    fn worth(&self, tokens: &[u32], i: usize, guess: u32, prob: f32) -> bool {
        if prob < words::ALTERNATIVE_FLOOR {
            return false;
        }
        let (Some(chosen), Some(guess)) = (self.piece(tokens[i]), self.piece(guess)) else {
            return false;
        };
        let previous = i.checked_sub(1).and_then(|p| self.piece(tokens[p]));
        words::worth_checking(previous.as_deref(), &chosen, &guess)
    }

    /// A transcription of audio as it comes, for a realtime session; see
    /// [`realtime::stream`]. Only Voxtral Realtime streams.
    pub fn stream(&self) -> Result<RealtimeStream<'_>> {
        self.stream_with(false)
    }

    /// [`Self::stream`], scoring its tokens when `words` asks for words, for
    /// the transcript [`RealtimeStream::finish_with`] gives.
    pub fn stream_with(&self, words: bool) -> Result<RealtimeStream<'_>> {
        let Model::Realtime {
            model,
            streaming,
            prompt,
        } = &self.model
        else {
            anyhow::bail!("the loaded model is not a realtime model");
        };
        Ok(RealtimeStream {
            stream: model.stream_scored(prompt, streaming, scoring_for(words)),
            engine: self,
            samples: 0,
            started: std::time::Instant::now(),
        })
    }

    /// Hand the last transcription's working memory back to the driver.
    ///
    /// The pools keep the pages a request's activations lived in, so an idle
    /// backend would otherwise hold its largest request's working memory on
    /// top of the weights for as long as it stays loaded. Releasing it, and
    /// the next request allocating it again, take a little time, so the
    /// caller runs this after replying, not before.
    pub fn release_memory(&self) {
        self.model.release_scratch();
    }

    /// Audio to generated tokens, with each token's scores as `scoring`
    /// asks, which only Voxtral Mini and Small keep.
    fn decode_scored(
        &self,
        audio_data: &[f32],
        lang_code: &str,
        scoring: Scoring,
    ) -> Result<(Vec<u32>, Vec<TokenScore>)> {
        let worth =
            |tokens: &[u32], i: usize, guess: u32, prob: f32| self.worth(tokens, i, guess, prob);
        match &self.model {
            Model::Voxtral(model) => {
                let padded = audio::pad_to_chunk(audio_data, CHUNK_SAMPLES);
                let features = audio::extract_features(&padded, &self.mel_filters);
                let config = model.config();
                let input_ids = prompt(
                    &self.tokenizer,
                    features.chunks * config.audio_tokens_per_chunk(),
                    config.audio_token_id,
                    lang_code,
                )?;
                let audio = model.encode_audio(&features, &mut Taps::off());
                model.generate_scored(
                    &input_ids,
                    audio,
                    MAX_NEW_TOKENS,
                    None,
                    scoring,
                    (scoring != Scoring::Off).then_some(&worth),
                    &mut Taps::off(),
                )
            }
            Model::Realtime {
                model,
                streaming,
                prompt,
            } => {
                let padded = realtime::audio::pad(audio_data, streaming);
                let mel = realtime::audio::log_mel_spectrogram(&padded, &self.mel_filters);
                let audio = model
                    .encode_audio(&mel, &mut Taps::off())
                    .map_err(|e| anyhow::anyhow!("Failed to encode the audio: {e}"))?;
                model.generate_scored(
                    prompt,
                    &audio,
                    streaming.delay_tokens,
                    None,
                    None,
                    scoring,
                    (scoring != Scoring::Off).then_some(&worth),
                    &mut Taps::off(),
                )
            }
        }
        .map_err(|e| anyhow::anyhow!("Failed to generate tokens: {e}"))
    }
}

/// What the decoder keeps of each token for a request that asks for words
/// or not.
fn scoring_for(words: bool) -> Scoring {
    if words {
        Scoring::Alternatives
    } else {
        Scoring::Off
    }
}

/// A transcription in progress over a realtime session's audio.
pub struct RealtimeStream<'e> {
    stream: realtime::stream::Stream<'e>,
    engine: &'e VoxtralEngine,
    samples: usize,
    started: std::time::Instant,
}

impl RealtimeStream<'_> {
    /// Takes 16 kHz `samples` in, and returns the transcript so far.
    pub fn push(&mut self, samples: &[f32]) -> Result<String> {
        self.samples += samples.len();
        self.stream
            .push(samples, &self.engine.mel_filters)
            .map_err(|e| anyhow::anyhow!("Failed to transcribe the stream: {e}"))?;
        let tokens = self
            .stream
            .tokens()
            .map_err(|e| anyhow::anyhow!("Failed to transcribe the stream: {e}"))?;
        self.text(&tokens)
    }

    /// Ends the stream and returns its transcript.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn finish(self) -> Result<String> {
        self.finish_with().map(|transcript| transcript.text)
    }

    /// Ends the stream and returns its transcript, traced to its tokens'
    /// scores when the stream keeps them; see [`VoxtralEngine::stream_with`].
    pub fn finish_with(mut self) -> Result<Transcript> {
        self.stream
            .end(&self.engine.mel_filters)
            .map_err(|e| anyhow::anyhow!("Failed to transcribe the stream: {e}"))?;
        let (tokens, mut scores) = self
            .stream
            .scored_tokens()
            .map_err(|e| anyhow::anyhow!("Failed to transcribe the stream: {e}"))?;
        if !scores.is_empty() {
            let engine = self.engine;
            let worth = |tokens: &[u32], i: usize, guess: u32, prob: f32| {
                engine.worth(tokens, i, guess, prob)
            };
            self.stream
                .check_guesses(&tokens, &mut scores, &worth)
                .map_err(|e| anyhow::anyhow!("Failed to check the stream's words: {e}"))?;
        }
        info!(
            "streamed {:.1}s of audio into {} tokens over {:.1?}",
            seconds(self.samples),
            tokens.len(),
            self.started.elapsed()
        );
        let text = self.text(&tokens)?;
        let traced = (scores.len() == tokens.len() && !scores.is_empty())
            .then(|| self.engine.scored(&tokens, &scores, &text))
            .flatten();
        Ok(Transcript {
            text,
            scored: traced,
        })
    }

    fn text(&self, tokens: &[u32]) -> Result<String> {
        let text = self
            .engine
            .tokenizer
            .decode(tokens, tekken::SpecialTokenPolicy::Ignore)
            .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {e}"))?;
        Ok(post_process_transcription(&text))
    }
}

/// Where a load or a kernel build records that the model in `model_dir`
/// finished a warm-up with this build, so that the next load of it is not an
/// initial setup. It sits beside the
/// kernels it vouches for, so clearing the cache clears it too. Without a
/// cache directory there is none, and every load is an initial setup, since
/// every load compiles everything.
///
/// Named by the binary's build ID, which is what CubeCL keys its compiled
/// kernels on: any rebuild, a release that keeps its version included,
/// recompiles all of them, and should say so. Without a build ID the crate
/// version stands in; every release asset has one.
fn warm_marker_for(model_dir: &Path) -> Option<PathBuf> {
    model_dir
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(warm_marker)
}

/// The clips of `all` a warm-up runs: every one with `build`, the first
/// `on_load` without.
fn warm_up_clips(all: &[usize], on_load: usize, build: bool) -> &[usize] {
    if build {
        all
    } else {
        &all[..on_load.min(all.len())]
    }
}

/// [`warm_marker_for`] by the model's name.
fn warm_marker(model: &str) -> Option<PathBuf> {
    let build = buildid::build_id().map_or_else(
        || env!("CARGO_PKG_VERSION").to_string(),
        |id| {
            id.iter().fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
        },
    );
    CACHE_DIR.get().map(|dir| {
        dir.join("voxtral-warm")
            .join(format!("{model}-{BUILT_FOR}-{build}"))
    })
}

/// Writes `marker`, if there is one, recording a finished warm-up, and in
/// it what its first clip took the pools, `chunk_bytes`, where it measured
/// that (see [`VoxtralEngine::chunk_bytes`]).
fn mark_warm(marker: Option<&Path>, chunk_bytes: Option<u64>) {
    let Some(marker) = marker else {
        return;
    };
    let contents = chunk_bytes.map_or_else(String::new, |bytes| bytes.to_string());
    let written = marker
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(marker, contents));
    if let Err(e) = written {
        warn!("could not mark {} warm: {e}", marker.display());
    }
}

/// What a marker [`mark_warm`] wrote says the first clip took the pools.
fn read_chunk_bytes(marker: &Path) -> Option<u64> {
    std::fs::read_to_string(marker).ok()?.trim().parse().ok()
}

/// Stops a [`Tracker`] when dropped.
struct Finish<'a, 'b>(&'a Tracker<'b>);

impl Drop for Finish<'_, '_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[allow(clippy::cast_precision_loss)]
fn seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(SAMPLE_RATE)
}

/// `<s>[INST][BEGIN_AUDIO][AUDIO]*N[/INST]lang:<code>[TRANSCRIBE]`.
///
/// The `lang:<code>` hint is tokenized: `lang:en` encodes to
/// `[9909, 1058, 1262]`.
fn prompt(
    tokenizer: &Tekkenizer,
    audio_tokens: usize,
    audio_token_id: u32,
    lang_code: &str,
) -> Result<Vec<u32>> {
    let lang = tokenizer
        .encode(&format!("lang:{lang_code}"), false, false)
        .map_err(|e| anyhow::anyhow!("encode lang prompt: {e}"))?;
    let mut tokens = Vec::with_capacity(PROMPT_OPEN.len() + audio_tokens + lang.len() + 2);
    tokens.extend(PROMPT_OPEN);
    tokens.extend(std::iter::repeat_n(audio_token_id, audio_tokens));
    tokens.push(INST_CLOSE);
    tokens.extend(lang);
    tokens.push(TRANSCRIBE);
    Ok(tokens)
}

/// The streaming settings of a Voxtral Realtime `tekken.json`, which must
/// agree with its `config.json` on the delay: the prompt is laid out by the
/// one, the decoder conditioned by the other.
fn realtime_streaming(config: &RealtimeConfig, tekken_json: &str) -> Result<Streaming> {
    let streaming = Streaming::from_tekken_json(tekken_json)?;
    anyhow::ensure!(
        streaming.delay_tokens == config.default_num_delay_tokens,
        "the tokenizer's delay of {} tokens is not the config's {}",
        streaming.delay_tokens,
        config.default_num_delay_tokens
    );
    Ok(streaming)
}

/// Voxtral Realtime's prompt for an offline transcription: `<s>`, then a
/// `[STREAMING_PAD]` over each token of the left padding and of the delay,
/// mistral-common's `encode_streaming_tokens`.
pub(crate) fn realtime_prompt(tokenizer: &Tekkenizer, streaming: &Streaming) -> Result<Vec<u32>> {
    let bos = tokenizer.bos_id().map_err(Error::msg)?;
    let pad = tokenizer
        .get_control_token("[STREAMING_PAD]")
        .map_err(Error::msg)?;
    let mut tokens = vec![bos];
    tokens.extend(std::iter::repeat_n(
        pad,
        streaming.left_pad_tokens + streaming.delay_tokens,
    ));
    Ok(tokens)
}

#[derive(Debug)]
struct ModelFiles {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: Vec<PathBuf>,
}

fn resolve_files(dir: &Path) -> Result<ModelFiles> {
    let config = dir.join("config.json");
    anyhow::ensure!(
        config.exists(),
        "config.json not found in {}",
        dir.display()
    );
    let tokenizer = dir.join("tekken.json");
    anyhow::ensure!(
        tokenizer.exists(),
        "tekken.json not found in {}",
        dir.display()
    );
    // The checkpoint's safetensors, or llama.cpp GGUF files in their place:
    // the text model and its `mmproj` (see `voxtral::gguf`), which a
    // directory holding any `.gguf` is taken to be.
    let mut weights = Vec::new();
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        let p = entry?.path();
        match p.extension().and_then(|s| s.to_str()) {
            Some("safetensors") => weights.push(p),
            Some("gguf") => ggufs.push(p),
            _ => {}
        }
    }
    if !ggufs.is_empty() {
        weights = ggufs;
    }
    anyhow::ensure!(
        !weights.is_empty(),
        "no .safetensors or .gguf in {}",
        dir.display()
    );
    weights.sort();
    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
    })
}

/// Clean up Voxtral output formatting artifacts.
///
/// Audio with no speech in it decodes to nothing, or to a lone `.`. Both come
/// back as an empty transcript, which the daemon reports as no speech rather
/// than as a failed take.
fn post_process_transcription(text: &str) -> String {
    let mut cleaned = text.trim().to_string();
    if cleaned.starts_with("\"'") || cleaned.starts_with("'\"") {
        cleaned = cleaned
            .trim_start_matches("\"'")
            .trim_start_matches("'\"")
            .trim()
            .to_string();
    }
    if cleaned.starts_with('\'') {
        cleaned = cleaned[1..].trim().to_string();
    }
    cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    cleaned = cleaned.replace(" \"' ", " ").replace(" '\" ", " ");
    if cleaned == "." || cleaned.trim().is_empty() {
        return String::new();
    }
    cleaned
        .trim_end_matches('\'')
        .trim_end_matches('"')
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tekken_path() -> Option<String> {
        std::env::var("SUPER_VOICE_TEST_TEKKEN")
            .ok()
            .or_else(|| {
                std::env::var("SUPER_VOICE_BACKEND_DIR")
                    .ok()
                    .map(|d| format!("{d}/models/voxtral-mini-3b-2507/tekken.json"))
            })
            .filter(|p| Path::new(p).exists())
    }

    /// Every clip of up to [`REALTIME_WARM_UP_MAX_SECONDS`] runs the tower
    /// and the projector in the buckets one of [`REALTIME_WARM_UP_BLOCKS`]
    /// does: its block count, its frames and its tokens, each rounded up to
    /// a power of two, as CubeCL tunes them.
    #[test]
    fn the_realtime_warm_up_covers_every_clip() {
        // Voxtral Mini 4B Realtime's: a 750-frame window, four frames a
        // token, 1280 samples a token, 32 tokens of left padding and a delay
        // of six.
        let (window, fold, per_token) = (750, 4, 1280);
        let streaming = Streaming {
            samples_per_token: per_token,
            left_pad_tokens: 32,
            delay_tokens: 6,
        };
        let buckets = |blocks: usize| {
            [
                blocks.next_power_of_two(),
                (window * blocks).next_power_of_two(),
                (window * blocks / fold).next_power_of_two(),
            ]
        };
        let warmed: Vec<_> = REALTIME_WARM_UP_BLOCKS
            .iter()
            .map(|&b| buckets(b))
            .collect();
        // The longest clip, padded: its tokens, two mel frames an encoder
        // frame, a window of encoder frames a block.
        let tokens = (REALTIME_WARM_UP_CLIP_SECONDS * SAMPLE_RATE as usize).div_ceil(per_token)
            + streaming.left_pad_tokens
            + streaming.right_pad_tokens();
        let most = (tokens * per_token / 160).div_ceil(2 * window);
        assert!(most >= *REALTIME_WARM_UP_BLOCKS.last().unwrap());
        for blocks in 1..=most {
            assert!(
                warmed.contains(&buckets(blocks)),
                "a clip of {blocks} blocks runs at buckets the warm-up does not"
            );
        }
    }

    /// A clip's estimate grows with its prompt's bucket: two chunks double
    /// one's, three to five share a bucket, six double that.
    #[test]
    fn a_clip_is_sized_by_its_prompts_bucket() {
        let one = 1 << 30;
        let sized: Vec<u64> = (1..=6)
            .map(|c| clip_bytes(one, c, 375) / (one / 2))
            .collect();
        assert_eq!(sized, [3, 6, 12, 12, 12, 24]);
    }

    fn transcript(text: &str, scored: bool) -> Transcript {
        let pieces = vec![format!(" {text}")];
        let tokens = vec![words::ScoredToken {
            prob: 0.5,
            punctuation: false,
            alternatives: Vec::new(),
        }];
        Transcript {
            text: text.to_string(),
            scored: scored.then(|| {
                words::Scored::from_pieces(&pieces, tokens)
                    .after_deletions(text)
                    .unwrap()
            }),
        }
    }

    #[test]
    fn pieces_join_into_one_transcript() {
        let joined = Transcript::joined(vec![
            transcript("one", true),
            transcript("", false),
            transcript("two", true),
        ]);
        assert_eq!(joined.text, "one two");
        let words = joined.scored.unwrap().words().unwrap();
        assert_eq!(words.len(), 2);
        // A piece without its words leaves the whole without them.
        let joined = Transcript::joined(vec![transcript("one", true), transcript("two", false)]);
        assert_eq!(joined.text, "one two");
        assert!(joined.scored.is_none());
        // One piece is the transcript as it was.
        let one = Transcript::joined(vec![transcript("one", false)]);
        assert_eq!(one.text, "one");
    }

    /// With a model at hand, words asked for leave the JFK clip's transcript
    /// as it was, line up with it, and carry at most three alternatives, each
    /// one word; a realtime model's stream gives them too. Self-skips unless
    /// `SUPER_VOICE_TEST_WORDS_MODEL` names a model under
    /// `SUPER_VOICE_BACKEND_DIR`'s `models`.
    #[test]
    fn scores_the_words_of_a_clip() {
        let (Ok(model), Ok(dir)) = (
            std::env::var("SUPER_VOICE_TEST_WORDS_MODEL"),
            std::env::var("SUPER_VOICE_BACKEND_DIR"),
        ) else {
            return;
        };
        let mut reader = hound::WavReader::open(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jfk.wav"),
        )
        .expect("the clip");
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("a sample")) / 32768.0)
            .collect();
        let mut engine =
            VoxtralEngine::load(&Path::new(&dir).join("models").join(&model), None, &|_| {})
                .expect("loading the model");
        let check = |text: &str, scored: Option<words::Scored>| {
            let words = scored
                .and_then(|scored| scored.words())
                .expect("words for an English transcript");
            eprintln!("{}", serde_json::to_string(&words).unwrap());
            assert!(
                words
                    .iter()
                    .map(|w| w.text.as_str())
                    .eq(text.split_whitespace())
            );
            for word in &words {
                assert!((0.0..=1.0).contains(&word.confidence), "{word:?}");
                assert!(word.alternatives.len() <= 3, "{word:?}");
                for alternative in &word.alternatives {
                    assert!(!alternative.is_empty(), "{word:?}");
                    assert!(!alternative.contains(char::is_whitespace), "{word:?}");
                }
            }
        };
        let plain = engine
            .transcribe_with(&samples, SAMPLE_RATE, Some("en"), false)
            .unwrap();
        assert!(plain.scored.is_none());
        let scored = engine
            .transcribe_with(&samples, SAMPLE_RATE, Some("en"), true)
            .unwrap();
        assert_eq!(scored.text, plain.text);
        check(&scored.text, scored.scored);
        // The clip under loud noise too, for words the model is unsure of.
        let mut seed = 1u32;
        let noisy: Vec<f32> = samples
            .iter()
            .map(|s| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                #[allow(clippy::cast_precision_loss)]
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                s + noise * 0.6
            })
            .collect();
        let plain_noisy = engine
            .transcribe_with(&noisy, SAMPLE_RATE, Some("en"), false)
            .unwrap();
        let scored_noisy = engine
            .transcribe_with(&noisy, SAMPLE_RATE, Some("en"), true)
            .unwrap();
        assert_eq!(scored_noisy.text, plain_noisy.text);
        check(&scored_noisy.text, scored_noisy.scored);
        if matches!(engine.model, Model::Realtime { .. }) {
            let mut stream = engine.stream_with(true).unwrap();
            for piece in samples.chunks(1280) {
                stream.push(piece).unwrap();
            }
            let streamed = stream.finish_with().unwrap();
            assert_eq!(streamed.text, plain.text);
            check(&streamed.text, streamed.scored);
        }
    }

    #[test]
    fn post_process_trims_and_collapses_whitespace() {
        assert_eq!(
            post_process_transcription("  hello   world  "),
            "hello world"
        );
    }

    /// Guards the `lang:<code>` prompt tokenization: `lang:en` must encode to
    /// `[9909, 1058, 1262]`, or the transcription prompt would silently break
    /// on a tokenizer change.
    /// Tokenizer-only (no model/GPU); self-skips unless a `tekken.json` is
    /// provisioned via `SUPER_VOICE_TEST_TEKKEN` or `SUPER_VOICE_BACKEND_DIR`.
    #[test]
    fn lang_prompt_encoding_is_stable() {
        let Some(path) = tekken_path() else {
            return; // no tokenizer provisioned
        };
        let t = Tekkenizer::from_file(&path).expect("load tekken.json");
        assert_eq!(
            t.encode("lang:en", false, false).expect("encode lang:en"),
            vec![9909, 1058, 1262],
            "lang:en tokenization changed — the Voxtral prompt would break",
        );
    }

    /// The whole prompt around the audio, id for id. Self-skips without a
    /// tokenizer, as above.
    #[test]
    fn prompt_wraps_the_audio_placeholders() {
        let Some(path) = tekken_path() else {
            return;
        };
        let t = Tekkenizer::from_file(&path).expect("load tekken.json");
        // One 30-second chunk's 375 audio tokens, what a clip under 30
        // seconds gets.
        let ids = prompt(&t, 375, 24, "en").unwrap();
        assert_eq!(&ids[..3], &[1, 3, 25]);
        assert!(ids[3..378].iter().all(|&id| id == 24));
        assert_eq!(&ids[378..], &[4, 9909, 1058, 1262, 34]);
    }

    #[test]
    fn post_process_strips_leading_quote_apostrophe() {
        assert_eq!(post_process_transcription("\"'hello world"), "hello world");
        assert_eq!(post_process_transcription("'\"hello world"), "hello world");
    }

    #[test]
    fn post_process_strips_leading_apostrophe() {
        assert_eq!(post_process_transcription("'hello"), "hello");
    }

    #[test]
    fn post_process_strips_trailing_quote_and_apostrophe() {
        assert_eq!(post_process_transcription("hello\""), "hello");
        assert_eq!(post_process_transcription("hello'"), "hello");
    }

    #[test]
    fn post_process_reads_no_speech_as_an_empty_transcript() {
        assert_eq!(post_process_transcription(""), "");
        assert_eq!(post_process_transcription("    "), "");
        assert_eq!(post_process_transcription("."), "");
        assert_eq!(post_process_transcription(" . "), "");
    }

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"x").unwrap();
    }

    #[test]
    fn resolve_files_requires_config() {
        let d = tempfile::tempdir().unwrap();
        let err = resolve_files(d.path()).unwrap_err().to_string();
        assert!(err.contains("config.json not found"), "{err}");
    }

    #[test]
    fn resolve_files_requires_tokenizer() {
        let d = tempfile::tempdir().unwrap();
        touch(d.path(), "config.json");
        let err = resolve_files(d.path()).unwrap_err().to_string();
        assert!(err.contains("tekken.json not found"), "{err}");
    }

    #[test]
    fn resolve_files_requires_safetensors() {
        let d = tempfile::tempdir().unwrap();
        touch(d.path(), "config.json");
        touch(d.path(), "tekken.json");
        let err = resolve_files(d.path()).unwrap_err().to_string();
        assert!(err.contains("no .safetensors"), "{err}");
    }

    #[test]
    fn resolve_files_sorts_weight_shards() {
        let d = tempfile::tempdir().unwrap();
        touch(d.path(), "config.json");
        touch(d.path(), "tekken.json");
        touch(d.path(), "model-00002.safetensors");
        touch(d.path(), "model-00001.safetensors");
        let files = resolve_files(d.path()).unwrap();
        let names: Vec<_> = files
            .weights
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            ["model-00001.safetensors", "model-00002.safetensors"]
        );
    }

    // Naming the device creates nothing, so these run without a GPU; asking
    // it anything, the dtypes it supports included, would not.
    #[test]
    fn the_reported_accelerator_matches_the_compiled_backend() {
        assert_eq!(select_device(None).1, BUILT_FOR);
    }

    #[test]
    fn a_mismatched_device_request_still_uses_the_compiled_backend() {
        let other = if BUILT_FOR == "cuda" { "rocm" } else { "cuda" };
        assert_eq!(select_device(Some(other)).1, BUILT_FOR);
        assert_eq!(select_device(Some("")).1, BUILT_FOR);
    }
}

/// Transcribes a list of clips and writes what each took, for comparing
/// builds and weights (`docs/port-notes.md`). Gated: it needs the weights,
/// the clips and a GPU.
///
/// ```sh
/// VOXTRAL_BENCH_LIST=list.jsonl VOXTRAL_BENCH_MODEL=<model dir> \
///   VOXTRAL_BENCH_OUT=out.jsonl VOXTRAL_BENCH_CACHE=<kernel and block cache> \
///   cargo test --release librispeech_bench -- --nocapture --test-threads=1
/// ```
///
/// The list has a JSON object a line with `id` and `wav`, a 16 kHz mono WAV
/// file; the output a line per clip with its transcript and timings, after a
/// first line with the load's.
#[cfg(test)]
mod bench {
    use std::io::Write as _;

    use super::*;

    fn unix_now() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    }

    #[test]
    fn librispeech_bench() {
        let Some(list) = std::env::var_os("VOXTRAL_BENCH_LIST") else {
            return;
        };
        let model_dir =
            PathBuf::from(std::env::var_os("VOXTRAL_BENCH_MODEL").expect("VOXTRAL_BENCH_MODEL"));
        let out = PathBuf::from(std::env::var_os("VOXTRAL_BENCH_OUT").expect("VOXTRAL_BENCH_OUT"));
        let cache = std::env::var_os("VOXTRAL_BENCH_CACHE").map(PathBuf::from);
        let limit: usize =
            std::env::var("VOXTRAL_BENCH_LIMIT").map_or(usize::MAX, |n| n.parse().unwrap());
        configure_cubecl(cache.as_deref());
        let mut out = std::fs::File::create(&out).expect("the output file");
        let started = std::time::Instant::now();
        let mut engine = VoxtralEngine::load(&model_dir, None, &|_| {}).expect("loading");
        let loaded = started.elapsed().as_secs_f64();
        let precision = model_precision(&select_device(None).0).unwrap().tag();
        writeln!(
            out,
            "{}",
            serde_json::json!({
                "event": "loaded", "seconds": loaded, "weights": precision,
                "device": engine.device_label(), "unix": unix_now(),
            })
        )
        .unwrap();
        eprintln!("loaded in {loaded:.1}s ({precision})");
        // A pause the VRAM sampler sees the loaded model's idle use in.
        std::thread::sleep(std::time::Duration::from_secs(3));
        // Set and not `0`, asks for words, to time them.
        let words_mode =
            std::env::var("VOXTRAL_BENCH_WORDS").is_ok_and(|v| !v.is_empty() && v != "0");
        let list = std::fs::read_to_string(list).expect("the list");
        for line in list.lines().take(limit) {
            let clip: serde_json::Value = serde_json::from_str(line).expect("a JSON line");
            let id = clip["id"].as_str().expect("an id").to_string();
            let mut reader =
                hound::WavReader::open(clip["wav"].as_str().expect("a wav")).expect("a WAV file");
            let samples: Vec<f32> = reader
                .samples::<i16>()
                .map(|s| f32::from(s.expect("a sample")) / 32768.0)
                .collect();
            let begun = std::time::Instant::now();
            let transcript = engine
                .transcribe_with(&samples, SAMPLE_RATE, Some("en"), words_mode)
                .expect("transcribing");
            let text = transcript.text;
            let words = transcript.scored.and_then(|traced| traced.words());
            let latency = begun.elapsed().as_secs_f64();
            let (ttft, decode_ms, tokens) = match &engine.model {
                Model::Voxtral(model) => model.last_times().map_or((None, None, None), |t| {
                    let ttft = t.first_token.duration_since(begun).as_secs_f64();
                    let decode = t.last_token.duration_since(t.first_token).as_secs_f64();
                    #[allow(clippy::cast_precision_loss)]
                    let per = (t.tokens > 1).then(|| 1000.0 * decode / (t.tokens - 1) as f64);
                    (Some(ttft), per, Some(t.tokens))
                }),
                Model::Realtime { .. } => (None, None, None),
            };
            engine.release_memory();
            writeln!(
                out,
                "{}",
                serde_json::json!({
                    "id": id, "hyp": text, "seconds": seconds(samples.len()), "latency": latency,
                    "ttft": ttft, "decode_ms_per_token": decode_ms, "tokens": tokens,
                    "unix": unix_now(), "words": words,
                })
            )
            .unwrap();
            eprintln!("{id}: {latency:.3}s, ttft {ttft:?}, {decode_ms:?} ms/token");
        }
    }
}
