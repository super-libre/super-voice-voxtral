// SPDX-License-Identifier: GPL-3.0-only
//! Voxtral, Mistral's speech-understanding model, ported to Burn.
//!
//! The architecture is three pieces, each a module here:
//!
//! - [`encoder`]: the audio tower, a Whisper-style encoder — two convolutions
//!   over a 128-bin log-mel spectrogram, learnt positions, 32 pre-norm
//!   transformer layers — and the projector that folds four encoder frames into
//!   one text-sized embedding;
//! - [`transformer`]: the text decoder, a Llama/Mistral stack (RMS norm, rotary
//!   positions, grouped-query attention, SwiGLU);
//! - [`model`]: the two joined — the projected audio replaces the `[AUDIO]`
//!   placeholders of the prompt — and greedy decoding over the result.
//!
//! [`audio`] turns 16 kHz samples into the spectrogram the encoder reads.
//!
//! # Provenance
//!
//! Ported from `candle_transformers::models::voxtral` at
//! `jorge-menjivar/candle@eef47d5`, and checked against it layer by layer
//! (see `parity`, and `parity/` at the root of the repository for the candle
//! side). The decoder stack and the checkpoint adapter below are adapted from
//! the `qwen3-tts` example of `jorge-menjivar/burn` at `1e9de733d`, with what
//! Qwen3 has and Llama does not (per-head query/key norms, layer scales,
//! sliding windows) taken out.

pub mod audio;
pub mod config;
pub mod decode;
pub mod encoder;
pub mod gguf;
pub mod kquant;
pub mod model;
#[cfg(test)]
mod parity;
pub mod realtime;
pub mod transformer;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::nn::{LinearConfig, LinearLayout};
use burn::tensor::{DType, TensorData, bf16, f16};
use burn_kquant::BlockKind;
use burn_kquant::loader::{Mix, Placement, Role, layer_role};
use burn_store::{ApplyResult, ModuleAdapter, ModuleContext, StoreTensor, bridge};

/// The configuration of every linear layer here: the weight keeps the
/// column-major, `[d_output, d_input]` layout of the checkpoints.
///
/// That is not only about loading without a transpose. Decoding a token runs
/// every linear layer of the decoder on a single row, and the matmul kernels
/// for that product are very sensitive to the layout of the matrix: with a
/// column-major weight they run at the memory-bandwidth limit, with a
/// row-major one several times slower.
pub(crate) fn linear_config(d_input: usize, d_output: usize) -> LinearConfig {
    LinearConfig::new(d_input, d_output).with_layout(LinearLayout::Col)
}

/// Which of the text decoder's matrices a load keeps as Q4_K and Q6_K blocks:
/// its layers' projections, and its output head. The audio tower, the
/// projector and the embeddings stay dense: they run once a clip, like a
/// prefill, compute-bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Precision {
    pub decoder: Mix,
    pub head: Mix,
}

impl Precision {
    /// Every weight dense.
    pub const DENSE: Self = Self {
        decoder: Mix::Dense,
        head: Mix::Dense,
    };

    /// llama.cpp's Q4_K_M for the layers, Q6_K for the head.
    pub const DEFAULT: Self = Self {
        decoder: Mix::Q4KM,
        head: Mix::Q6K,
    };

    /// What `VOXTRAL_WEIGHTS` says: `dense`, nothing or `blocks` for the
    /// default, a mix for the layers (`q4km`, `q4km+`, `q4k`, `q6k`), or parts
    /// named `decoder=…,head=…`, the parts left out keeping the default's.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim() {
            "" | "blocks" | "default" => return Ok(Self::DEFAULT),
            "dense" => return Ok(Self::DENSE),
            _ => {}
        }
        let mut precision = Self::DEFAULT;
        for part in spec.split(',') {
            let (name, mix) = part.split_once('=').unwrap_or(("decoder", part));
            let mix = Mix::parse(mix).ok_or_else(|| format!("unknown mix {mix:?}"))?;
            match name.trim() {
                "decoder" => precision.decoder = mix,
                "head" => precision.head = mix,
                other => return Err(format!("unknown part {other:?}")),
            }
        }
        Ok(precision)
    }

    /// [`Self::parse`] of `VOXTRAL_WEIGHTS`.
    pub fn from_env() -> Result<Self, String> {
        let spec = std::env::var("VOXTRAL_WEIGHTS").unwrap_or_default();
        Self::parse(&spec).map_err(|err| format!("VOXTRAL_WEIGHTS: {err}"))
    }

    /// Whether any matrix is blocks.
    pub fn any_blocks(self) -> bool {
        self != Self::DENSE
    }

    /// The precision as the block cache's name and the logs give it.
    pub fn tag(self) -> String {
        format!("decoder={},head={}", self.decoder, self.head)
    }

    /// The weights part of the confidence `scorer` id the contract asks for
    /// (`<weights>.<recipe>`, `[a-z0-9_.-]`): `q4km` for the default, the
    /// compute dtype when every weight is dense. A 4-bit decoder's softmax is
    /// not the dense one's, so scores from each need their own calibration.
    pub fn scorer_weights(self, dtype: burn::tensor::DType) -> String {
        if self == Self::DENSE {
            return format!("{dtype:?}").to_lowercase();
        }
        let name = |mix: Mix| mix.to_string().replace('+', "p");
        let mut weights = name(self.decoder);
        if self.head != Mix::Q6K {
            weights.push_str("-head");
            weights.push_str(&name(self.head));
        }
        weights
    }

    /// The kind the checkpoint's tensor `name` is kept as, of a decoder of
    /// `layers` layers, `None` for dense.
    pub fn kind(self, name: &str, layers: usize) -> Option<BlockKind> {
        if name == model::HEAD {
            return self.head.kind(Role::Head, 0, 1);
        }
        let (layer, role) = layer_role(name, transformer::LAYERS)?;
        self.decoder.kind(role, layer, layers)
    }

    /// [`Self::kind`] as the loader takes it.
    pub fn placement(self, layers: usize) -> Placement {
        Box::new(move |name| self.kind(name, layers))
    }
}

/// Counts the checkpoint's bytes into `read` as each tensor's are drawn,
/// which is how far a load has got. First in the chain, so it counts what the
/// file holds rather than what a cast turns it into.
#[derive(Debug, Clone)]
pub(crate) struct ReadCounter(pub Arc<AtomicU64>);

impl ModuleAdapter for ReadCounter {
    fn adapt(&self, tensor: StoreTensor, _ctx: ModuleContext<'_>) -> StoreTensor {
        let read = Arc::clone(&self.0);
        let bytes = tensor.byte_len() as u64;
        let (name, dtype, shape) = (
            tensor.name().to_string(),
            tensor.dtype(),
            tensor.shape().into(),
        );
        bridge::map_data(tensor, name, dtype, shape, move |data| {
            read.fetch_add(bytes, Ordering::Relaxed);
            data
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Casts the checkpoint's bf16 weights to f16 on every core, when f16 is
/// what the model runs in.
///
/// burn-store's `FloatCastAdapter` converts one element at a time on one
/// thread, which a model of billions of weights waits on at every load. The
/// arithmetic is the same — through f32, rounding to nearest even — so the
/// weights come out bit for bit as `FloatCastAdapter`'s. Any other tensor is
/// left to the `FloatCastAdapter` after it.
#[derive(Debug, Clone)]
pub(crate) struct HalfCast {
    pub target: DType,
}

impl ModuleAdapter for HalfCast {
    fn adapt(&self, tensor: StoreTensor, _ctx: ModuleContext<'_>) -> StoreTensor {
        if self.target != DType::F16 || tensor.dtype() != DType::BF16 {
            return tensor;
        }
        let (name, shape) = (tensor.name().to_string(), tensor.shape().into());
        bridge::map_data(tensor, name, DType::F16, shape, |data| bf16_to_f16(&data))
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Below this many elements a tensor is converted on the calling thread.
const PARALLEL_CAST_MIN: usize = 1 << 16;

fn bf16_to_f16(data: &TensorData) -> TensorData {
    let source = data.as_slice::<bf16>().expect("a bf16 tensor holds bf16");
    let mut out = vec![f16::ZERO; source.len()];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(source.len().div_ceil(PARALLEL_CAST_MIN))
        .max(1);
    let chunk = source.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (from, to) in source.chunks(chunk).zip(out.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (value, cast) in from.iter().zip(to) {
                    *cast = f16::from_f32(value.to_f32());
                }
            });
        }
    });
    TensorData::new(out, data.shape().clone())
}

/// Loads the PyTorch checkpoints into modules built with [`linear_config`].
///
/// Renames the parameters of the normalization layers — `weight` and `bias` in
/// PyTorch, `gamma` and `beta` in Burn — and leaves the linear weights alone: a
/// column-major linear layer stores its weight as `[d_output, d_input]`, which
/// is exactly the PyTorch layout, so there is nothing to transpose.
#[derive(Debug, Clone, Default)]
pub(crate) struct CheckpointAdapter;

impl CheckpointAdapter {
    fn is_normalization_layer(module_type: &str) -> bool {
        matches!(
            module_type,
            "Struct:BatchNorm" | "Struct:LayerNorm" | "Struct:GroupNorm" | "Struct:RmsNorm"
        )
    }
}

impl ModuleAdapter for CheckpointAdapter {
    fn adapt(&self, mut tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        if !Self::is_normalization_layer(module_type) {
            return tensor;
        }
        let name = tensor.name();
        let start = name.rfind('.').map_or(0, |dot| dot + 1);
        let renamed = match &name[start..] {
            "weight" => "gamma",
            "bias" => "beta",
            _ => return tensor,
        };
        let renamed = format!("{}{renamed}", &name[..start]);
        tensor.set_name(renamed);
        tensor
    }

    /// The store looks the parameters up under their Burn names, which the
    /// checkpoint does not use for the normalization layers.
    fn get_alternative_param_name(&self, param_name: &str, module_type: &str) -> Option<String> {
        if !Self::is_normalization_layer(module_type) {
            return None;
        }
        match param_name {
            "gamma" => Some("weight".to_string()),
            "beta" => Some("bias".to_string()),
            _ => None,
        }
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Folds the outcome of loading every shard of a checkpoint into one verdict.
///
/// A sharded checkpoint is loaded one file at a time, each allowed to be
/// partial, so a parameter one shard does not carry is reported missing by
/// that shard even when another fills it. What is really missing is what
/// *every* shard reported missing. Tensors no parameter claims are an error
/// too: a checkpoint carrying weights this port never reads is one it does not
/// implement, and running it anyway would be quietly wrong.
pub(crate) fn check_shards(results: &[ApplyResult]) -> Result<(), String> {
    let errors: Vec<String> = results
        .iter()
        .flat_map(|r| r.errors.iter().map(ToString::to_string))
        .collect();
    if !errors.is_empty() {
        return Err(errors.join(", "));
    }
    let Some((first, rest)) = results.split_first() else {
        return Err("the checkpoint has no shards".to_string());
    };
    let missing: Vec<&str> = first
        .missing
        .iter()
        .map(|(path, _)| path.as_str())
        .filter(|path| {
            rest.iter()
                .all(|r| r.missing.iter().any(|(p, _)| p == path))
        })
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{} parameters were not found in any shard, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(5)]
        ));
    }
    let unused: Vec<&str> = results
        .iter()
        .flat_map(|r| r.unused.iter().map(String::as_str))
        .collect();
    if !unused.is_empty() {
        return Err(format!(
            "{} tensors of the checkpoint belong to no parameter, e.g. {:?}",
            unused.len(),
            &unused[..unused.len().min(5)]
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_precision_is_q4_k_m_with_a_q6_k_head() {
        let p = Precision::DEFAULT;
        let kind = |name: &str| p.kind(name, 30);
        assert_eq!(kind("language_model.lm_head.weight"), Some(BlockKind::Q6K));
        assert_eq!(
            kind("language_model.model.layers.0.self_attn.q_proj.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(
            kind("language_model.model.layers.0.self_attn.v_proj.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(
            kind("language_model.model.layers.3.mlp.down_proj.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(
            kind("language_model.model.layers.5.mlp.down_proj.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(kind("language_model.model.embed_tokens.weight"), None);
        assert_eq!(
            kind("language_model.model.layers.0.input_layernorm.weight"),
            None
        );
        assert_eq!(kind("audio_tower.layers.0.self_attn.q_proj.weight"), None);
        assert_eq!(kind("multi_modal_projector.linear_1.weight"), None);
        assert_eq!(
            Precision::DENSE.kind("language_model.lm_head.weight", 30),
            None
        );
    }

    #[test]
    fn the_scorer_names_the_weights() {
        use burn::tensor::DType;
        assert_eq!(Precision::DEFAULT.scorer_weights(DType::F16), "q4km");
        assert_eq!(Precision::DENSE.scorer_weights(DType::F16), "f16");
        assert_eq!(
            Precision::parse("q4km+")
                .unwrap()
                .scorer_weights(DType::F16),
            "q4kmp"
        );
        assert_eq!(
            Precision::parse("decoder=q4km,head=dense")
                .unwrap()
                .scorer_weights(DType::F16),
            "q4km-headdense"
        );
    }

    #[test]
    fn a_precision_is_parsed_from_its_parts() {
        assert_eq!(Precision::parse("dense"), Ok(Precision::DENSE));
        assert_eq!(Precision::parse(""), Ok(Precision::DEFAULT));
        assert_eq!(
            Precision::parse("q4km+"),
            Ok(Precision {
                decoder: Mix::Q4KMPlus,
                head: Mix::Q6K,
            })
        );
        assert_eq!(
            Precision::parse("decoder=q6k, head=dense"),
            Ok(Precision {
                decoder: Mix::Q6K,
                head: Mix::Dense,
            })
        );
        assert!(Precision::parse("decoder=q3k").is_err());
        assert!(Precision::parse("encoder=q4k").is_err());
    }

    #[test]
    fn the_parallel_cast_matches_burns_bit_for_bit() {
        // Every bf16 bit pattern, several times over so the cast is split
        // across threads: normals, subnormals, values past f16's range, both
        // infinities and NaNs.
        let values: Vec<bf16> = (0..4 * 65_536_u32)
            .map(|bits| bf16::from_bits(u16::try_from(bits % 65_536).unwrap()))
            .collect();
        let data = TensorData::new(values, [4, 65_536]);
        let ours = bf16_to_f16(&data);
        let burns = data.convert_dtype(DType::F16);
        assert_eq!(ours.shape(), burns.shape());
        let ours = ours.as_slice::<f16>().unwrap();
        let burns = burns.as_slice::<f16>().unwrap();
        for (i, (a, b)) in ours.iter().zip(burns).enumerate() {
            let same = a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            assert!(same, "element {i}: {a} against {b}");
        }
    }
}
