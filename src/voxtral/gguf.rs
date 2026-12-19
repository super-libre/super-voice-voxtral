// SPDX-License-Identifier: GPL-3.0-only
//! A checkpoint published as llama.cpp GGUF files: the text decoder as one
//! file, already `Q4_K_M`, and the audio tower with its projector as the
//! `mmproj` beside it.
//!
//! - **Voxtral Mini 3B** (`llama` and `clip` with projector `voxtral`): the
//!   decoder from `bartowski/mistralai_Voxtral-Mini-3B-2507-GGUF`, the
//!   Whisper encoder from its `bf16` `mmproj`.
//! - **Voxtral Mini 4B Realtime** (`mistral3` and `clip` with projector
//!   `voxtral_rt`): the decoder from
//!   `mradermacher/Voxtral-Mini-4B-Realtime-2602-GGUF`, the causal encoder from
//!   ggml-org's `BF16` `mmproj`.
//!
//! The decoder's matrices are taken as the file's blocks, as the file places
//! them ([`GgufBlocks`]), with no quantizing and no block cache: a `Q4_K_M`
//! file has the placement this backend's `q4km` makes, the value and down
//! projections of llama.cpp's `use_more_bits` layers and the head in `Q6_K`,
//! the rest in `Q4_K`. Every other tensor is dequantized as it is applied,
//! into the type the model computes in, under the checkpoint's own names, by
//! the same store path a safetensors checkpoint takes.
//!
//! What the files do differently from the checkpoints:
//!
//! - **Query and key rows.** llama.cpp's Llama-family converter stores the
//!   decoder's query and key projections with each head's two halves
//!   interleaved, the pairs its RoPE rotates; Realtime's encoder converter does
//!   the same to its query and key weights and the query bias. This port
//!   rotates halves, as Hugging Face does, so those rows are put back
//!   ([`RowOrder::UndoRopePermute`]), on the file's bytes: whole rows move, and
//!   a k-quant row is whole blocks, so nothing is requantized. Mini 3B's
//!   Whisper encoder has no rotary positions, and is read as stored.
//! - **The token embedding** is a `Q4_K` (Mini 3B) or `Q6_K` (Realtime, tied to
//!   the head) matrix, where the safetensors path keeps the checkpoint's bf16;
//!   it is dequantized into the dense table the model has.
//! - **Realtime's `ada_rms_norm`** is `Q4_K` (`linear1`) and `Q5_0`
//!   (`linear2`, 32 columns, too few for a k-quant block); both are
//!   dequantized, as the model keeps them dense.
//! - **Convolution biases** are written `[n, 1]`, flattened back here.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use burn::prelude::*;
use burn::tensor::{DType, Shape, TensorData, bf16, f16};
use burn_kquant::BlockKind;
use burn_kquant::gguf::{Dense, Gguf, GgufBlocks, RowOrder};
use burn_store::burn_pack::Error as PackError;
use burn_store::{FloatCastAdapter, ModuleAdapter, ModuleSnapshot, StoreTensor, bridge};

use super::kquant::{BlockSource, Weights};
use super::model::remapper;
use super::{CheckpointAdapter, Precision, check_shards};

/// Whether `weights` are GGUF files rather than safetensors.
pub fn is_gguf(weights: &[PathBuf]) -> bool {
    !weights.is_empty() && weights.iter().all(|w| has_gguf_extension(w))
}

fn has_gguf_extension(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gguf")
}

/// Which model the files are, and the head counts their query and key rows
/// are interleaved by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub family: Family,
    /// The decoder's query heads and key-value heads.
    pub heads: usize,
    pub kv_heads: usize,
    /// Realtime's encoder's query heads and key-value heads; unused for Mini,
    /// whose encoder has no rotary positions.
    pub audio_heads: usize,
    pub audio_kv_heads: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Voxtral Mini 3B and Small 24B: a Whisper encoder (`voxtral`).
    Mini,
    /// Voxtral Mini 4B Realtime: a causal encoder with rotary positions
    /// (`voxtral_rt`).
    Realtime,
}

impl Family {
    fn projector(self) -> &'static str {
        match self {
            Family::Mini => "voxtral",
            Family::Realtime => "voxtral_rt",
        }
    }
}

const TEXT_LAYERS: &str = "language_model.model.layers.";
const AUDIO_LAYERS: &str = "audio_tower.layers.";

/// The decoder's tensors by layer, the checkpoint's name and the file's.
const TEXT_TENSORS: [(&str, &str); 11] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("ada_rms_norm.linear1", "ffn_norm_ada_down"),
    ("ada_rms_norm.linear2", "ffn_norm_ada_up"),
];

/// Mini's Whisper encoder layer's tensors.
const MINI_AUDIO_TENSORS: [(&str, &str); 8] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.out_proj", "attn_out"),
    ("self_attn_layer_norm", "ln1"),
    ("final_layer_norm", "ln2"),
    ("fc1", "ffn_up"),
    ("fc2", "ffn_down"),
];

/// Realtime's encoder layer's tensors.
const REALTIME_AUDIO_TENSORS: [(&str, &str); 9] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_out"),
    ("self_attn_layer_norm", "ln1"),
    ("final_layer_norm", "ln2"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
];

/// The tensors outside the layers, the checkpoint's stem and the file's.
fn top_tensors(family: Family) -> &'static [(&'static str, &'static str)] {
    match family {
        Family::Mini => &[
            ("language_model.model.embed_tokens", "token_embd"),
            ("language_model.lm_head", "output"),
            ("language_model.model.norm", "output_norm"),
            ("audio_tower.conv1", "a.conv1d.1"),
            ("audio_tower.conv2", "a.conv1d.2"),
            ("audio_tower.embed_positions", "a.position_embd"),
            ("audio_tower.layer_norm", "a.post_ln"),
            ("multi_modal_projector.linear_1", "mm.a.mlp.1"),
            ("multi_modal_projector.linear_2", "mm.a.mlp.2"),
        ],
        Family::Realtime => &[
            ("language_model.model.embed_tokens", "token_embd"),
            ("language_model.model.norm", "output_norm"),
            ("audio_tower.embedder.conv1", "a.conv1d.1"),
            ("audio_tower.embedder.conv2", "a.conv1d.2"),
            ("audio_tower.norm", "a.post_ln"),
            ("multi_modal_projector.linear_1", "mm.a.mlp.1"),
            ("multi_modal_projector.linear_2", "mm.a.mlp.2"),
        ],
    }
}

fn audio_tensors(family: Family) -> &'static [(&'static str, &'static str)] {
    match family {
        Family::Mini => &MINI_AUDIO_TENSORS,
        Family::Realtime => &REALTIME_AUDIO_TENSORS,
    }
}

impl Layout {
    /// The file's tensor of the checkpoint's tensor `name`, and the order to
    /// read its rows in; `None` for a name the files do not carry.
    pub fn gguf_name(&self, name: &str) -> Option<(String, RowOrder)> {
        let (stem, suffix) = name.rsplit_once('.')?;
        if !matches!(suffix, "weight" | "bias") {
            return None;
        }
        if let Some(&(_, file)) = top_tensors(self.family).iter().find(|(c, _)| *c == stem) {
            return Some((format!("{file}.{suffix}"), RowOrder::AsStored));
        }
        if let Some(rest) = stem.strip_prefix(TEXT_LAYERS) {
            let (layer, tensor) = rest.split_once('.')?;
            let layer: usize = layer.parse().ok()?;
            let &(_, file) = TEXT_TENSORS.iter().find(|(c, _)| *c == tensor)?;
            // Every Voxtral decoder goes through llama.cpp's `LlamaModel`.
            let order = match file {
                "attn_q" => RowOrder::UndoRopePermute { heads: self.heads },
                "attn_k" => RowOrder::UndoRopePermute {
                    heads: self.kv_heads,
                },
                _ => RowOrder::AsStored,
            };
            return Some((format!("blk.{layer}.{file}.{suffix}"), order));
        }
        let rest = stem.strip_prefix(AUDIO_LAYERS)?;
        let (layer, tensor) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let &(_, file) = audio_tensors(self.family)
            .iter()
            .find(|(c, _)| *c == tensor)?;
        let order = match (self.family, file) {
            (Family::Realtime, "attn_q") => RowOrder::UndoRopePermute {
                heads: self.audio_heads,
            },
            (Family::Realtime, "attn_k") => RowOrder::UndoRopePermute {
                heads: self.audio_kv_heads,
            },
            _ => RowOrder::AsStored,
        };
        Some((format!("a.blk.{layer}.{file}.{suffix}"), order))
    }

    /// The checkpoint's name of the file's tensor `gguf`, the inverse of
    /// [`Self::gguf_name`]; `None` for one this port has no parameter for.
    pub fn checkpoint_name(&self, gguf: &str) -> Option<String> {
        let (stem, suffix) = gguf.rsplit_once('.')?;
        if let Some(&(checkpoint, _)) = top_tensors(self.family).iter().find(|(_, f)| *f == stem) {
            return Some(format!("{checkpoint}.{suffix}"));
        }
        if let Some(rest) = stem.strip_prefix("a.blk.") {
            let (layer, tensor) = rest.split_once('.')?;
            let layer: usize = layer.parse().ok()?;
            let &(checkpoint, _) = audio_tensors(self.family)
                .iter()
                .find(|(_, f)| *f == tensor)?;
            return Some(format!("{AUDIO_LAYERS}{layer}.{checkpoint}.{suffix}"));
        }
        let rest = stem.strip_prefix("blk.")?;
        let (layer, tensor) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let &(checkpoint, _) = TEXT_TENSORS.iter().find(|(_, f)| *f == tensor)?;
        Some(format!("{TEXT_LAYERS}{layer}.{checkpoint}.{suffix}"))
    }
}

/// The files, with the blocks they hold found by the checkpoint's names.
pub struct GgufSource {
    blocks: GgufBlocks,
    layout: Layout,
}

impl GgufSource {
    /// Opens `files`, the text model and its `mmproj`, in either order, and
    /// checks that they are the two pieces of a `layout` checkpoint.
    ///
    /// # Errors
    /// If a file cannot be read, or they are not that checkpoint's.
    pub fn open(files: &[PathBuf], layout: Layout, read: &Arc<AtomicU64>) -> Result<Self, String> {
        let gguf = Gguf::open(files).map_err(|e| format!("reading the GGUF files: {e}"))?;
        let text = gguf.text().and_then(|f| f.architecture()).unwrap_or("none");
        let expected: &[&str] = match layout.family {
            Family::Mini => &["llama", "mistral3"],
            Family::Realtime => &["mistral3", "llama"],
        };
        if !expected.contains(&text) {
            return Err(format!(
                "the text model's GGUF is of architecture {text}, not one llama.cpp writes \
                 Voxtral's decoder as ({expected:?})"
            ));
        }
        let projector = gguf
            .mmproj()
            .and_then(|f| f.get("clip.projector_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("none");
        if projector != layout.family.projector() {
            return Err(format!(
                "no mmproj GGUF with this model's audio tower (projector {}) among the files, \
                 found {projector}",
                layout.family.projector()
            ));
        }
        let names = Box::new(move |name: &str| layout.gguf_name(name));
        Ok(Self {
            blocks: GgufBlocks::new(gguf, names).with_read_counter(Arc::clone(read)),
            layout,
        })
    }

    /// The first failure to read blocks, if there was one.
    pub fn error(&self) -> Option<String> {
        self.blocks.error()
    }

    /// The checkpoint names taken as blocks.
    pub fn taken(&self) -> Vec<String> {
        self.blocks.taken()
    }

    /// The checkpoint's names of the file's matrices of kinds other than
    /// `precision` places them, of a decoder of `layers` layers: where its
    /// placement differs from this backend's own.
    pub fn placement_differences(&self, precision: Precision, layers: usize) -> Vec<String> {
        let gguf = self.blocks.gguf();
        gguf.names()
            .filter_map(|name| self.layout.checkpoint_name(name))
            .filter(|name| name.starts_with(TEXT_LAYERS) || name == super::model::HEAD)
            .filter(|name| {
                let ours = precision.kind(name, layers);
                ours.is_some() && ours != self.blocks.kind(name)
            })
            .collect()
    }

    /// Every tensor the model takes dense, under the checkpoint's name and
    /// shape, to be dequantized into `dtype` as it is applied: all of the
    /// files' tensors but those in `taken`.
    ///
    /// # Errors
    /// If the files hold a tensor this port has no name for.
    pub fn dense_tensors(self: &Arc<Self>, dtype: DType) -> Result<Vec<StoreTensor>, String> {
        let taken = self.taken();
        let gguf = self.blocks.gguf();
        let dtype = match dtype {
            DType::F16 | DType::BF16 => dtype,
            _ => DType::F32,
        };
        let mut tensors = Vec::new();
        for name in gguf.names() {
            let checkpoint = self
                .layout
                .checkpoint_name(name)
                .ok_or_else(|| format!("the GGUF tensor {name} belongs to no parameter"))?;
            if taken.contains(&checkpoint) {
                continue;
            }
            let info = gguf.tensor(name).expect("listed");
            // A bias is a vector, whatever trailing dimensions llama.cpp gave it.
            #[allow(
                clippy::case_sensitive_file_extension_comparisons,
                reason = "a parameter's name, not a file's: `.bias` is its last segment"
            )]
            let shape = if checkpoint.ends_with(".bias") {
                vec![info.elements()]
            } else {
                info.shape.clone()
            };
            let source = Arc::clone(self);
            let (key, data_shape) = (checkpoint.clone(), shape.clone());
            tensors.push(StoreTensor::from(bridge::deferred(
                checkpoint,
                dtype,
                Shape::from(shape),
                None,
                move || {
                    let fail =
                        |e: std::io::Error| PackError::IoError(format!("reading {key}: {e}"));
                    match dtype {
                        DType::F16 => data::<f16>(&source.blocks, &key, &data_shape),
                        DType::BF16 => data::<bf16>(&source.blocks, &key, &data_shape),
                        _ => data::<f32>(&source.blocks, &key, &data_shape),
                    }
                    .map_err(fail)
                },
            )));
        }
        Ok(tensors)
    }
}

/// The checkpoint's tensor `name`, dequantized into `E`, as `shape`.
fn data<E: Dense + burn::tensor::Element>(
    blocks: &GgufBlocks,
    name: &str,
    shape: &[usize],
) -> std::io::Result<TensorData> {
    let (_, values) = blocks.dense::<E>(name)?;
    Ok(TensorData::new(values, shape.to_vec()))
}

impl BlockSource for GgufSource {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, TensorData)> {
        let (kind, words) = self.blocks.blocks(name, rows, cols)?;
        let len = words.len();
        Some((kind, TensorData::new(words, [len])))
    }

    fn kind(&self, name: &str, _cols: usize) -> Option<BlockKind> {
        self.blocks.kind(name)
    }
}

/// Builds a model from the GGUF `files`: `init` given how its decoder's
/// weights are kept, its matrices as the file's blocks where `precision` keeps
/// any (on a GPU), every other tensor dequantized into `dtype`. `read` counts
/// the files' bytes as they are read.
pub fn load<M: Module>(
    init: impl FnOnce(Weights<'_>) -> M,
    files: &[PathBuf],
    layout: Layout,
    precision: Precision,
    layers: usize,
    dtype: DType,
    read: &Arc<AtomicU64>,
) -> Result<M, String> {
    let source = Arc::new(GgufSource::open(files, layout, read)?);
    let weights = if precision.any_blocks() {
        if precision != Precision::DEFAULT {
            log::warn!(
                "the decoder's weights are the GGUF's blocks as it places them, not {}",
                precision.tag()
            );
        }
        let differ = source.placement_differences(Precision::DEFAULT, layers);
        if differ.is_empty() {
            log::info!("the GGUF places its blocks as this backend's q4km does");
        } else {
            log::info!(
                "the GGUF places {} matrices other than this backend's q4km, e.g. {:?}",
                differ.len(),
                &differ[..differ.len().min(3)]
            );
        }
        Weights::Blocks(source.as_ref())
    } else {
        Weights::Dense
    };
    let mut model = init(weights);
    if let Some(error) = source.error() {
        return Err(format!("reading the decoder's blocks: {error}"));
    }
    let blocks = source.taken();
    log::info!(
        "took {} of the decoder's matrices as the GGUF's blocks",
        blocks.len()
    );
    let tensors = source.dense_tensors(dtype)?;
    let (tensors, _) = remapper()?.remap(tensors);
    let adapter: Box<dyn ModuleAdapter> =
        Box::new(CheckpointAdapter.chain(FloatCastAdapter::to(dtype)));
    let mut result = model.apply(tensors, None, Some(adapter), false);
    if !blocks.is_empty() {
        result
            .missing
            .retain(|(path, _)| !path.ends_with(".blocks"));
    }
    check_shards(&[result])?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI: Layout = Layout {
        family: Family::Mini,
        heads: 32,
        kv_heads: 8,
        audio_heads: 20,
        audio_kv_heads: 20,
    };
    const REALTIME: Layout = Layout {
        family: Family::Realtime,
        heads: 32,
        kv_heads: 8,
        audio_heads: 32,
        audio_kv_heads: 32,
    };

    #[test]
    fn every_checkpoint_name_maps_there_and_back() {
        let mini = [
            "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight",
            "language_model.model.norm.weight",
            "language_model.model.layers.29.input_layernorm.weight",
            "language_model.model.layers.0.mlp.down_proj.weight",
            "audio_tower.conv1.bias",
            "audio_tower.embed_positions.weight",
            "audio_tower.layer_norm.bias",
            "audio_tower.layers.31.self_attn.out_proj.weight",
            "audio_tower.layers.0.fc2.bias",
            "multi_modal_projector.linear_2.weight",
        ];
        for name in mini {
            let (gguf, _) = MINI.gguf_name(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(MINI.checkpoint_name(&gguf).as_deref(), Some(name), "{gguf}");
        }
        let realtime = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.25.ada_rms_norm.linear1.weight",
            "language_model.model.layers.3.ada_rms_norm.linear2.weight",
            "audio_tower.embedder.conv2.weight",
            "audio_tower.norm.weight",
            "audio_tower.layers.7.self_attn.o_proj.bias",
            "audio_tower.layers.7.mlp.gate_proj.weight",
            "audio_tower.layers.0.final_layer_norm.weight",
        ];
        for name in realtime {
            let (gguf, _) = REALTIME.gguf_name(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(
                REALTIME.checkpoint_name(&gguf).as_deref(),
                Some(name),
                "{gguf}"
            );
        }
        assert!(
            REALTIME
                .gguf_name("language_model.lm_head.weight")
                .is_none()
        );
        assert_eq!(
            REALTIME
                .gguf_name("language_model.model.layers.2.ada_rms_norm.linear2.weight")
                .unwrap()
                .0,
            "blk.2.ffn_norm_ada_up.weight"
        );
        assert_eq!(
            MINI.gguf_name("audio_tower.layers.4.fc1.weight").unwrap().0,
            "a.blk.4.ffn_up.weight"
        );
    }

    #[test]
    fn query_and_key_rows_are_put_back_where_llama_cpp_interleaved_them() {
        let order = |layout: Layout, name: &str| layout.gguf_name(name).unwrap().1;
        let text = "language_model.model.layers.0.self_attn.";
        assert_eq!(
            order(MINI, &format!("{text}q_proj.weight")),
            RowOrder::UndoRopePermute { heads: 32 }
        );
        assert_eq!(
            order(MINI, &format!("{text}k_proj.weight")),
            RowOrder::UndoRopePermute { heads: 8 }
        );
        assert_eq!(
            order(MINI, &format!("{text}v_proj.weight")),
            RowOrder::AsStored
        );
        // Mini's Whisper encoder has no rotary positions; Realtime's has.
        let audio = "audio_tower.layers.0.self_attn.";
        assert_eq!(
            order(MINI, &format!("{audio}q_proj.weight")),
            RowOrder::AsStored
        );
        assert_eq!(
            order(REALTIME, &format!("{audio}q_proj.bias")),
            RowOrder::UndoRopePermute { heads: 32 }
        );
        assert_eq!(
            order(REALTIME, &format!("{audio}k_proj.weight")),
            RowOrder::UndoRopePermute { heads: 32 }
        );
        assert_eq!(
            order(REALTIME, &format!("{audio}v_proj.bias")),
            RowOrder::AsStored
        );
    }
}
