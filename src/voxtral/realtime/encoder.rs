// SPDX-License-Identifier: GPL-3.0-only
//! Voxtral Realtime's audio tower: causal convolutions over the spectrogram,
//! then pre-norm transformer layers with rotary positions, RMS norms and
//! SwiGLU MLPs, each frame attending to the [`EncoderConfig::sliding_window`]
//! frames up to itself.
//!
//! `transformers` runs the tower a few frames at a time against a cache while
//! it decodes. Every frame depends only on the ones before it, so running the
//! whole clip at once is the same computation. To keep the attention the same
//! size whatever the clip's length, the frames are cut into blocks of one
//! window: a block's queries attend to its own keys and the block before's,
//! through a mask that keeps each to its window. The blocks are a batch, so a
//! clip of any length runs the same kernels at one shape per block count.

use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Linear, PaddingConfig1d, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::DType;
use burn::tensor::activation::gelu;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;

use crate::voxtral::config::Activation;
use crate::voxtral::linear_config;
use crate::voxtral::model::Taps;
use crate::voxtral::realtime::config::EncoderConfig;
use crate::voxtral::transformer::{RotaryEmbedding, RotarySlice};

#[derive(Module, Debug)]
struct Attention {
    q_proj: Linear,
    /// Whisper's key projection alone has no bias.
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn init(cfg: &EncoderConfig, device: &Device) -> Self {
        let d = cfg.hidden_size;
        let inner = cfg.num_attention_heads * cfg.head_dim;
        Self {
            q_proj: linear_config(d, inner).init(device),
            k_proj: linear_config(d, inner).with_bias(false).init(device),
            v_proj: linear_config(d, inner).init(device),
            o_proj: linear_config(inner, d).init(device),
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
        }
    }

    /// `xs` `(blocks, W, hidden)`; `mask` `(blocks, heads, W, 2W)`, `true`
    /// where a query must not look.
    fn forward(&self, xs: Tensor<3>, rotary: &RotarySlice, mask: &Tensor<4, Bool>) -> Tensor<3> {
        let [blocks, len, _] = xs.dims();
        // (B, L, H * D) -> (B, H, L, D)
        let split = |xs: Tensor<3>| {
            xs.reshape([blocks, len, self.num_heads, self.head_dim])
                .swap_dims(1, 2)
        };
        let q = rotary.apply(split(self.q_proj.forward(xs.clone())));
        let k = rotary.apply(split(self.k_proj.forward(xs.clone())));
        let v = split(self.v_proj.forward(xs));
        // Each block's keys and values after the previous block's. The first
        // block's previous ones are zeros its mask hides.
        let k = Tensor::cat(vec![previous(k.clone()), k], 2);
        let v = Tensor::cat(vec![previous(v.clone()), v], 2);
        let options = AttentionModuleOptions {
            scale: None,
            softcap: None,
            is_causal: false,
            ..AttentionModuleOptions::default()
        };
        let out = attention(q, k, v, Some(mask.clone()), None, None, options)
            .swap_dims(1, 2)
            .reshape([blocks, len, self.num_heads * self.head_dim]);
        self.o_proj.forward(out)
    }
}

impl Attention {
    /// One chunk of a stream: `xs` `(1, len, hidden)` at the frames the
    /// rotary rows are for, its keys and values after `cached`'s, the
    /// `window` frames before the chunk; `mask` `(1, heads, len, window +
    /// len)`. Returns the output and the chunk's keys and values, which the
    /// cache takes once the chunk is final.
    fn forward_chunk(
        &self,
        xs: Tensor<3>,
        rotary: &RotarySlice,
        cached: &(Tensor<4>, Tensor<4>),
        mask: &Tensor<4, Bool>,
    ) -> (Tensor<3>, (Tensor<4>, Tensor<4>)) {
        let [batch, len, _] = xs.dims();
        let split = |xs: Tensor<3>| {
            xs.reshape([batch, len, self.num_heads, self.head_dim])
                .swap_dims(1, 2)
        };
        let q = rotary.apply(split(self.q_proj.forward(xs.clone())));
        let k = rotary.apply(split(self.k_proj.forward(xs.clone())));
        let v = split(self.v_proj.forward(xs));
        let keys = Tensor::cat(vec![cached.0.clone(), k.clone()], 2);
        let values = Tensor::cat(vec![cached.1.clone(), v.clone()], 2);
        let options = AttentionModuleOptions {
            scale: None,
            softcap: None,
            is_causal: false,
            ..AttentionModuleOptions::default()
        };
        let out = attention(q, keys, values, Some(mask.clone()), None, None, options)
            .swap_dims(1, 2)
            .reshape([batch, len, self.num_heads * self.head_dim]);
        (self.o_proj.forward(out), (k, v))
    }
}

/// `xs` `(blocks, ...)` moved one block along: block `b` of the result is
/// block `b - 1` of `xs`, and block 0 is zeros.
fn previous(xs: Tensor<4>) -> Tensor<4> {
    let [blocks, h, l, d] = xs.dims();
    let zeros = Tensor::zeros([1, h, l, d], (&xs.device(), xs.dtype()));
    if blocks == 1 {
        return zeros;
    }
    Tensor::cat(vec![zeros, xs.narrow(0, 0, blocks - 1)], 0)
}

/// SwiGLU, with a bias on the down projection alone.
#[derive(Module, Debug)]
struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    #[module(skip)]
    act: Activation,
}

impl Mlp {
    fn init(cfg: &EncoderConfig, device: &Device) -> Self {
        let (d, inner) = (cfg.hidden_size, cfg.intermediate_size);
        Self {
            gate_proj: linear_config(d, inner).with_bias(false).init(device),
            up_proj: linear_config(d, inner).with_bias(false).init(device),
            down_proj: linear_config(inner, d).init(device),
            act: cfg.hidden_act,
        }
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        let gate = self.act.forward(self.gate_proj.forward(xs.clone()));
        self.down_proj.forward(gate * self.up_proj.forward(xs))
    }
}

#[derive(Module, Debug)]
struct EncoderLayer {
    self_attn: Attention,
    self_attn_layer_norm: RmsNorm,
    mlp: Mlp,
    final_layer_norm: RmsNorm,
}

impl EncoderLayer {
    fn init(cfg: &EncoderConfig, device: &Device) -> Self {
        let norm = || {
            RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device)
        };
        Self {
            self_attn: Attention::init(cfg, device),
            self_attn_layer_norm: norm(),
            mlp: Mlp::init(cfg, device),
            final_layer_norm: norm(),
        }
    }

    fn forward(&self, xs: Tensor<3>, rotary: &RotarySlice, mask: &Tensor<4, Bool>) -> Tensor<3> {
        let xs = xs.clone()
            + self
                .self_attn
                .forward(self.self_attn_layer_norm.forward(xs), rotary, mask);
        xs.clone() + self.mlp.forward(self.final_layer_norm.forward(xs))
    }
    fn forward_chunk(
        &self,
        xs: Tensor<3>,
        rotary: &RotarySlice,
        cached: &(Tensor<4>, Tensor<4>),
        mask: &Tensor<4, Bool>,
    ) -> (Tensor<3>, (Tensor<4>, Tensor<4>)) {
        let (attended, kv) = self.self_attn.forward_chunk(
            self.self_attn_layer_norm.forward(xs.clone()),
            rotary,
            cached,
            mask,
        );
        let xs = xs + attended;
        (
            xs.clone() + self.mlp.forward(self.final_layer_norm.forward(xs)),
            kv,
        )
    }
}

/// The two causal convolutions: each output frame sees only the input
/// frames up to its own, the second halving the frames.
#[derive(Module, Debug)]
struct Embedder {
    conv1: Conv1d,
    conv2: Conv1d,
}

#[derive(Module, Debug)]
pub struct AudioEncoder {
    embedder: Embedder,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    num_heads: usize,
    window: usize,
    rope_theta: f64,
    head_dim: usize,
}

impl AudioEncoder {
    pub fn init(cfg: &EncoderConfig, device: &Device) -> Self {
        let d = cfg.hidden_size;
        Self {
            embedder: Embedder {
                // Left padding of `kernel - stride`: `transformers`'
                // `VoxtralRealtimeCausalConv1d`.
                conv1: Conv1dConfig::new(cfg.num_mel_bins, d, 3)
                    .with_padding(PaddingConfig1d::Explicit(2, 0))
                    .init(device),
                conv2: Conv1dConfig::new(d, d, 3)
                    .with_stride(2)
                    .with_padding(PaddingConfig1d::Explicit(1, 0))
                    .init(device),
            },
            layers: (0..cfg.num_hidden_layers)
                .map(|_| EncoderLayer::init(cfg, device))
                .collect(),
            norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            num_heads: cfg.num_attention_heads,
            window: cfg.sliding_window,
            rope_theta: cfg.rope_theta,
            head_dim: cfg.head_dim,
        }
    }

    /// `features` `(1, num_mel_bins, frames)`, `frames` a whole number of
    /// blocks of `2 * sliding_window`, to `(frames / 2, hidden_size)`. The
    /// taps record the first `real` frames, the rest being padding.
    pub fn forward(&self, features: Tensor<3>, real: usize, taps: &mut Taps) -> Tensor<2> {
        let dtype = features.dtype();
        let device = features.device();
        let xs = gelu(self.embedder.conv1.forward(features));
        let xs = gelu(self.embedder.conv2.forward(xs)).swap_dims(1, 2);
        let [_, frames, d] = xs.dims();
        let real = real.min(frames);
        taps.record("enc.embed", &xs.clone().narrow(1, 0, real));
        assert!(
            frames.is_multiple_of(self.window),
            "{frames} encoder frames are not whole {}-frame blocks",
            self.window
        );
        let blocks = frames / self.window;
        let rotary = RotaryEmbedding::new(self.head_dim, self.rope_theta, frames, dtype, &device)
            .blocks(blocks, self.window);
        let mask = self.mask(blocks, &device);
        let mut xs = xs.reshape([blocks, self.window, d]);
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(xs, &rotary, &mask);
            if taps.is_on() {
                let frames = xs.clone().reshape([frames, d]).narrow(0, 0, real);
                taps.record(&format!("enc.layer.{i}"), &frames);
            }
        }
        let xs = self.norm.forward(xs).reshape([frames, d]);
        taps.record("enc.norm", &xs.clone().narrow(0, 0, real));
        xs
    }

    /// Which keys each query of each block must not see, `(blocks, heads, W,
    /// 2W)`: of the block before's `W` keys and its own `W`, query `i` sees
    /// keys `i + 1..=i + W`, the `W` frames up to and including itself. The
    /// first block has no block before, and sees only its own.
    fn mask(&self, blocks: usize, device: &Device) -> Tensor<4, Bool> {
        let w = self.window;
        let block = |first: bool| {
            (0..w).flat_map(move |i| {
                (0..2 * w).map(move |j| !(j > i && j <= i + w) || (first && j < w))
            })
        };
        let hidden: Vec<bool> = (0..blocks).flat_map(|b| block(b == 0)).collect();
        Tensor::<4, Bool>::from_data(TensorData::new(hidden, [blocks, 1, w, 2 * w]), device)
            .expand([blocks, self.num_heads, w, 2 * w])
    }
}

/// What a stream keeps of the encoder between chunks: each layer's keys and
/// values, `(1, heads, window, head_dim)`, of the `window` frames before the
/// next chunk. Zeros before the stream's first frame, which the masks hide.
pub struct EncoderCache {
    layers: Vec<(Tensor<4>, Tensor<4>)>,
}

/// A chunk encoded from the frames of the stream so far: its output, and
/// each layer's keys and values, for [`AudioEncoder::commit`] once every
/// frame of the chunk is final.
pub struct Chunk {
    pub frames: Tensor<2>,
    keys_values: Vec<(Tensor<4>, Tensor<4>)>,
}

impl AudioEncoder {
    /// A stream's cache before its first frame.
    pub fn cache(&self, dtype: DType, device: &Device) -> EncoderCache {
        let shape = [1, self.num_heads, self.window, self.head_dim];
        EncoderCache {
            layers: self
                .layers
                .iter()
                .map(|_| {
                    (
                        Tensor::zeros(shape, (device, dtype)),
                        Tensor::zeros(shape, (device, dtype)),
                    )
                })
                .collect(),
        }
    }

    /// Encodes the `len` frames from frame `start` of a stream, the frames
    /// of `cache` before them: `features` `(1, num_mel_bins, 2 * len + 3)`
    /// holds the spectrogram's frames `2 * start - 3..2 * (start + len)`,
    /// zeros before the stream's first, and zeros after the last it has.
    /// Every frame depends only on the ones before it, so a frame whose
    /// spectrogram frames are all there is what [`Self::forward`] makes of
    /// it, and those after it are not, until the spectrogram catches up and
    /// the chunk is encoded again.
    ///
    /// The convolutions read the three spectrogram frames before the chunk
    /// rather than padding, which is what makes a chunk continue the one
    /// before; at the stream's start, those are the zeros the padding
    /// would be, and the second convolution's padding, an output of the
    /// first, is zeroed to match.
    pub fn forward_chunk(&self, features: Tensor<3>, start: usize, cache: &EncoderCache) -> Chunk {
        use burn::tensor::module::conv1d;
        use burn::tensor::ops::ConvOptions;

        let dtype = features.dtype();
        let device = features.device();
        let len = (features.dims()[2] - 3) / 2;
        let conv = |conv: &Conv1d, xs: Tensor<3>| {
            conv1d(
                xs,
                conv.weight.val(),
                conv.bias.as_ref().map(burn::module::Param::val),
                ConvOptions::new([conv.stride], [0], [1], 1),
            )
        };
        // The first convolution's outputs for frames `2 * start - 1..`.
        let mut xs = gelu(conv(&self.embedder.conv1, features));
        if start == 0 {
            let [b, d, l] = xs.dims();
            xs = Tensor::cat(
                vec![
                    Tensor::zeros([b, d, 1], (&device, dtype)),
                    xs.narrow(2, 1, l - 1),
                ],
                2,
            );
        }
        let xs = gelu(conv(&self.embedder.conv2, xs)).swap_dims(1, 2);
        let rotary =
            RotaryEmbedding::span(self.head_dim, self.rope_theta, start, len, dtype, &device);
        let mask = self.chunk_mask(start, len, &device);
        let mut xs = xs;
        let mut keys_values = Vec::with_capacity(self.layers.len());
        for (layer, cached) in self.layers.iter().zip(&cache.layers) {
            let (out, kv) = layer.forward_chunk(xs, &rotary, cached, &mask);
            xs = out;
            keys_values.push(kv);
        }
        let [_, _, d] = xs.dims();
        Chunk {
            frames: self.norm.forward(xs).reshape([len, d]),
            keys_values,
        }
    }

    /// Takes a final chunk's keys and values into `cache`, for the chunk
    /// after it: the last `window` frames, the chunk's last.
    pub fn commit(&self, cache: &mut EncoderCache, chunk: Chunk) {
        for (cached, (k, v)) in cache.layers.iter_mut().zip(chunk.keys_values) {
            let len = k.dims()[2];
            let keep = self.window - len;
            cached.0 = Tensor::cat(vec![cached.0.clone().narrow(2, len, keep), k], 2);
            cached.1 = Tensor::cat(vec![cached.1.clone().narrow(2, len, keep), v], 2);
        }
    }

    /// Which keys each query of a chunk must not see, `(1, heads, len,
    /// window + len)`: of the `window` cached keys and the chunk's `len`,
    /// query `i` sees keys `i + 1..=i + window`, as a block's do in
    /// [`Self::mask`], and none from before the stream's first frame.
    fn chunk_mask(&self, start: usize, len: usize, device: &Device) -> Tensor<4, Bool> {
        let w = self.window;
        let before = w.saturating_sub(start);
        let hidden: Vec<bool> = (0..len)
            .flat_map(|i| (0..w + len).map(move |j| !(j > i && j <= i + w) || j < before))
            .collect();
        Tensor::<4, Bool>::from_data(TensorData::new(hidden, [1, 1, len, w + len]), device)
            .expand([1, self.num_heads, len, w + len])
    }
}

/// The frames of a spectrogram the encoder reads: `mel` `(N_MELS, frames)`
/// zero-padded at the end to a whole number of blocks of `block` frames, as
/// `(1, N_MELS, padded)`. The padding comes after every real frame, which
/// never sees it.
pub fn features(
    mel: &[f32],
    mels: usize,
    block: usize,
    dtype: DType,
    device: &Device,
) -> Tensor<3> {
    let frames = mel.len() / mels;
    let padded = frames.div_ceil(block).max(1) * block;
    let mut data = vec![0.0f32; mels * padded];
    for m in 0..mels {
        data[m * padded..m * padded + frames].copy_from_slice(&mel[m * frames..(m + 1) * frames]);
    }
    Tensor::<3>::from_data(TensorData::new(data, [1, mels, padded]), device).cast(dtype)
}
