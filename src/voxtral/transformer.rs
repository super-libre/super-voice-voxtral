// SPDX-License-Identifier: GPL-3.0-only
//! The text decoder: a Llama stack — pre-norm, SwiGLU MLP, rotary positions,
//! grouped-query attention.
//!
//! Adapted from the Qwen3 decoder of the Burn fork's `qwen3-tts` example (see
//! the provenance note in [`crate::voxtral`]), which is the same stack plus
//! per-head query/key norms, layer scales and sliding windows; those are gone.
//! The decoding step is S1-mini's (`super-voice-s1-mini`, `src/qwen3`).
//!
//! The parameters live in [`Transformer`]; everything that changes while
//! generating — the rotary tables and the key/value cache — lives in
//! [`TransformerState`], one per transcription.
//!
//! The projections are dense or Q4_K/Q6_K blocks, as the load chose (see
//! [`crate::voxtral::kquant`]); with blocks, a decoding step runs the query,
//! key and value projections as one matvec where they are blocks of one kind,
//! and the gate and up projections as one, read by the down projection's.
//!
//! The cache is preallocated, and a decoding step attends over a bucket of
//! its first positions, `depth`, through Burn's attention over a cache: every
//! step of one depth is the same computation on tensors of the same shapes,
//! whatever its position, so CubeCL compiles and tunes its kernels once per
//! depth, and the step is captured as a graph once per depth. A step reads the
//! cache and writes nothing (Burn writes nothing in place while it captures):
//! it returns its keys and values, which the caller stores in place after it.

use burn::nn::{Linear, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::module::{AttentionCache, RotaryPairing, attention, rotary_encoding};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{DType, IndexingUpdateOp};

use crate::voxtral::config::{Activation, TextConfig};
use crate::voxtral::kquant::{QFused, QLinear, Weights};
use crate::voxtral::linear_config;
use crate::voxtral::model::Taps;

/// Rotary tables, `(positions, head_dim)`, as the realtime audio tower
/// applies them.
///
/// The rotation pairs channel `i` with `i + D / 2` — Llama's `rotate_half`:
/// `out = x * cos + rotate_half(x) * sin`. The tables are stored full width
/// with the sign of the rotated half folded into `sin`, so the rotation is one
/// gather along the channels and arithmetic the fusion folds into the
/// surrounding kernels.
#[derive(Debug, Clone)]
pub(crate) struct RotaryEmbedding {
    cos: Tensor<2>,
    sin: Tensor<2>,
    /// The channel each output channel is rotated with.
    rotate: Tensor<1, Int>,
}

impl RotaryEmbedding {
    /// Tables for positions `0..positions` of heads `dim` wide.
    ///
    /// The frequencies are computed as candle computes them — `theta` narrowed
    /// to f32 first, then `theta^(2i / D)` in f32 — which keeps the tables
    /// bit-identical to candle's.
    pub(crate) fn new(
        dim: usize,
        theta: f64,
        positions: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        Self::rows(dim, theta, 0, positions, dtype, device)
    }

    /// Tables for positions `start..start + len` only, row `i` holding
    /// position `start + i`: the rows [`Self::new`] would hold there.
    fn rows(
        dim: usize,
        theta: f64,
        start: usize,
        len: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let half = dim / 2;
        #[allow(clippy::cast_possible_truncation)]
        let theta = theta as f32;
        #[allow(clippy::cast_precision_loss)]
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / theta.powf(i as f32 / dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(len * dim);
        let mut sin = Vec::with_capacity(len * dim);
        for pos in start..start + len {
            #[allow(clippy::cast_precision_loss)]
            let angles: Vec<f32> = inv_freq.iter().map(|freq| pos as f32 * freq).collect();
            // Both halves see the same angle; the first half subtracts its
            // rotated partner.
            cos.extend(angles.iter().map(|a| a.cos()));
            cos.extend(angles.iter().map(|a| a.cos()));
            sin.extend(angles.iter().map(|a| -a.sin()));
            sin.extend(angles.iter().map(|a| a.sin()));
        }
        let rotate: Vec<i64> = (half..dim)
            .chain(0..half)
            .map(|i| i64::try_from(i).expect("a head dimension fits in i64"))
            .collect();
        let shape = [len, dim];
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, shape), device).cast(dtype),
            sin: Tensor::<2>::from_data(TensorData::new(sin, shape), device).cast(dtype),
            rotate: Tensor::<1, Int>::from_data(TensorData::new(rotate, [dim]), device),
        }
    }

    /// The rows for positions `start..start + len`, broadcastable over `(B,
    /// H, len, D)`, computed for those positions alone: a stream's, whose
    /// positions have no end to build a table up to.
    pub(crate) fn span(
        dim: usize,
        theta: f64,
        start: usize,
        len: usize,
        dtype: DType,
        device: &Device,
    ) -> RotarySlice {
        Self::rows(dim, theta, start, len, dtype, device).slice(0, len)
    }

    /// The rows for `seq_len` positions from `offset`, broadcastable over
    /// `(B, H, L, D)`. Sliced once per forward and shared by every layer.
    fn slice(&self, offset: usize, seq_len: usize) -> RotarySlice {
        let dim = self.cos.dims()[1];
        let rows = |table: &Tensor<2>| {
            table
                .clone()
                .narrow(0, offset, seq_len)
                .reshape([1, 1, seq_len, dim])
        };
        RotarySlice {
            cos: rows(&self.cos),
            sin: rows(&self.sin),
            rotate: self.rotate.clone(),
        }
    }

    /// The rows for `blocks` runs of `len` positions from 0, one run per
    /// batch entry: `(blocks, 1, len, D)`.
    pub(crate) fn blocks(&self, blocks: usize, len: usize) -> RotarySlice {
        let dim = self.cos.dims()[1];
        let rows = |table: &Tensor<2>| {
            table
                .clone()
                .narrow(0, 0, blocks * len)
                .reshape([blocks, 1, len, dim])
        };
        RotarySlice {
            cos: rows(&self.cos),
            sin: rows(&self.sin),
            rotate: self.rotate.clone(),
        }
    }
}

/// The rotary tables narrowed to the positions of one forward pass.
#[derive(Debug, Clone)]
pub(crate) struct RotarySlice {
    cos: Tensor<4>,
    sin: Tensor<4>,
    rotate: Tensor<1, Int>,
}

impl RotarySlice {
    /// Applies RoPE to `xs` `(B, H, L, D)`.
    pub(crate) fn apply(&self, xs: Tensor<4>) -> Tensor<4> {
        let rotated = xs.clone().select(3, self.rotate.clone());
        xs * self.cos.clone() + rotated * self.sin.clone()
    }
}

/// The text decoder's rotary tables, `(positions, head_dim / 2)`: the cosine
/// and the sine of every position's angle for each pair of channels, computed
/// as [`RotaryEmbedding`]'s, and applied by Burn's `rotary_encoding` op, one
/// kernel on a GPU, at positions read on the device.
#[derive(Debug, Clone)]
struct HalfTables {
    cos: Tensor<2>,
    sin: Tensor<2>,
}

impl HalfTables {
    fn new(dim: usize, theta: f64, positions: usize, dtype: DType, device: &Device) -> Self {
        let half = dim / 2;
        #[allow(clippy::cast_possible_truncation)]
        let theta = theta as f32;
        #[allow(clippy::cast_precision_loss)]
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / theta.powf(i as f32 / dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for pos in 0..positions {
            #[allow(clippy::cast_precision_loss)]
            let angles = inv_freq.iter().map(|freq| pos as f32 * freq);
            cos.extend(angles.clone().map(f32::cos));
            sin.extend(angles.map(f32::sin));
        }
        let shape = [positions, half];
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, shape), device).cast(dtype),
            sin: Tensor::<2>::from_data(TensorData::new(sin, shape), device).cast(dtype),
        }
    }

    /// The rotation at `positions` (1, L).
    fn at(&self, positions: Tensor<2, Int>) -> Rotation {
        Rotation {
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            positions,
        }
    }
}

/// The rotary tables and the positions, (1, L), of one forward pass.
#[derive(Debug, Clone)]
struct Rotation {
    cos: Tensor<2>,
    sin: Tensor<2>,
    positions: Tensor<2, Int>,
}

impl Rotation {
    /// `RoPE` on `xs` `(B, H, L, D)`, pairing channel `i` with `i + D / 2`.
    fn apply(&self, xs: Tensor<4>) -> Tensor<4> {
        rotary_encoding(
            xs,
            self.cos.clone(),
            self.sin.clone(),
            self.positions.clone(),
            RotaryPairing::Halves,
        )
    }
}

/// The keys and values of every attention layer in one buffer, `(2 × layers,
/// Hkv, capacity, D)`: layer `i`'s keys at `2i`, its values at `2i + 1`.
/// Preallocated to a capacity, so that a decoding step's shapes do not change
/// with its position, and written only in place, so that the buffer never
/// moves under the captured steps that read it.
#[derive(Debug, Clone)]
struct KvCache {
    kv: Tensor<4>,
}

impl KvCache {
    /// The first `len` positions of layer `layer`'s keys and values, `(1, Hkv,
    /// len, D)` each.
    fn layer(&self, layer: usize, len: usize) -> (Tensor<4>, Tensor<4>) {
        let at = |row| self.kv.clone().narrow(0, row, 1).narrow(2, 0, len);
        (at(2 * layer), at(2 * layer + 1))
    }

    /// Stores layer `layer`'s keys and values `k` and `v` `(1, Hkv, L, D)` at
    /// positions `pos..pos + L` and returns the cache up to them.
    fn append(
        &mut self,
        layer: usize,
        k: Tensor<4>,
        v: Tensor<4>,
        pos: usize,
    ) -> (Tensor<4>, Tensor<4>) {
        let [_, h, capacity, d] = self.kv.dims();
        let len = k.dims()[2];
        assert!(
            pos + len <= capacity,
            "a cache of {capacity} positions cannot hold positions {pos}..{}",
            pos + len
        );
        // The state holds the only reference to the buffer, so the
        // assignments write into it rather than into a copy.
        let at = |row: usize| [row..row + 1, 0..h, pos..pos + len, 0..d];
        self.kv
            .inplace(|cache| cache.slice_assign(at(2 * layer), k));
        self.kv
            .inplace(|cache| cache.slice_assign(at(2 * layer + 1), v));
        self.layer(layer, pos + len)
    }
}

/// What a generation keeps between forward passes.
#[derive(Debug, Clone)]
pub struct TransformerState {
    tables: HalfTables,
    cache: KvCache,
    /// Each layer's `1 + ada_rms_norm(t_cond)`, `(1, 1, hidden)`, for a
    /// decoder conditioned on time; see [`Transformer::condition`].
    ada_scales: Option<Vec<Tensor<3>>>,
    /// Positions a query attends back to, itself included, when the decoder
    /// attends through a sliding window.
    window: Option<usize>,
    head_dim: usize,
    rope_theta: f64,
    dtype: DType,
    device: Device,
}

impl TransformerState {
    /// A state for a sequence of at most `capacity` tokens.
    pub fn new(cfg: &TextConfig, capacity: usize, dtype: DType, device: &Device) -> Self {
        let shape = [
            2 * cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim(),
        ];
        Self {
            tables: HalfTables::new(cfg.head_dim(), cfg.rope_theta, capacity, dtype, device),
            cache: KvCache {
                kv: Tensor::zeros(shape, (device, dtype)),
            },
            ada_scales: None,
            window: cfg.sliding_window,
            head_dim: cfg.head_dim(),
            rope_theta: cfg.rope_theta,
            dtype,
            device: device.clone(),
        }
    }

    /// The positions the state holds.
    pub fn capacity(&self) -> usize {
        self.cache.kv.dims()[2]
    }

    /// Makes room for `capacity` positions, keeping the keys and values
    /// written so far. The cache moves, so a graph captured over it must be
    /// dropped before, and captured again after.
    pub fn grow(&mut self, capacity: usize) {
        let old = self.capacity();
        if capacity <= old {
            return;
        }
        let [rows, h, _, d] = self.cache.kv.dims();
        self.cache.kv = Tensor::zeros([rows, h, capacity, d], (&self.device, self.dtype))
            .slice_assign([0..rows, 0..h, 0..old, 0..d], self.cache.kv.clone());
        self.tables = HalfTables::new(
            self.head_dim,
            self.rope_theta,
            capacity,
            self.dtype,
            &self.device,
        );
    }

    /// Stores the keys and values `new` `(2 × layers, Hkv, 1, D)` that
    /// [`Transformer::forward_at`] returned for the token at the position
    /// `pos` (1) holds, in place.
    pub fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        self.cache
            .kv
            .inplace(|cache| cache.select_assign(2, pos, new, IndexingUpdateOp::Assign));
    }
}

/// `xs` normalized by `norm`: `burn-kquant`'s RMS norm, one launch of cubek's
/// tuned kernel on a GPU, where Burn's own is a composition its fusion
/// compiles into kernels shared with the neighbouring operations.
fn rms_norm<const D: usize>(norm: &RmsNorm, xs: Tensor<D>) -> Tensor<D> {
    burn_kquant::rms_norm(xs, norm.gamma.val(), norm.epsilon)
}

/// The checkpoint's name of layer `layer`'s tensor `tensor`.
fn tensor_name(layer: usize, tensor: &str) -> String {
    format!("{LAYERS}{layer}.{tensor}.weight")
}

/// Where the checkpoints keep the decoder's layers.
pub const LAYERS: &str = "language_model.model.layers.";

#[derive(Module, Debug)]
struct Mlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    /// The gate and up projections as one matrix, when their weights are
    /// blocks of one kind; `gate_proj` and `up_proj` are then
    /// [`QLinear::absent`].
    gate_up: Option<QFused>,
    down_proj: QLinear,
    #[module(skip)]
    act: Activation,
}

impl Mlp {
    fn init(cfg: &TextConfig, layer: usize, weights: Weights<'_>, device: &Device) -> Self {
        let linear = |d_in, d_out, tensor: &str| {
            let config = linear_config(d_in, d_out).with_bias(false);
            QLinear::init(&config, &tensor_name(layer, tensor), weights, device)
        };
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let names = [
            tensor_name(layer, "mlp.gate_proj"),
            tensor_name(layer, "mlp.up_proj"),
        ];
        let gate_up = weights
            .same_kind(&names, hidden)
            .then(|| QFused::init(&names, hidden, &[inter, inter], weights, device))
            .flatten();
        let (gate_proj, up_proj) = if gate_up.is_some() {
            (
                QLinear::absent(hidden, inter),
                QLinear::absent(hidden, inter),
            )
        } else {
            (
                linear(hidden, inter, "mlp.gate_proj"),
                linear(hidden, inter, "mlp.up_proj"),
            )
        };
        Self {
            gate_proj,
            up_proj,
            gate_up,
            down_proj: linear(inter, hidden, "mlp.down_proj"),
            act: cfg.hidden_act,
        }
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        // A decoding step on blocks: the gate and up projections in one
        // matvec, and the SiLU and product in the down projection's, which
        // reads them side by side.
        if let Some(fused) = &self.gate_up
            && matches!(self.act, Activation::Silu)
            && self.down_proj.is_blocks()
            && let Some(gate_up) = fused.forward_row(xs.clone())
        {
            return self
                .down_proj
                .forward_gated(gate_up)
                .expect("a row, and blocks");
        }
        let (gate, up) = match &self.gate_up {
            Some(fused) => {
                let mut parts = fused.forward(xs).into_iter();
                (parts.next().expect("a gate"), parts.next().expect("an up"))
            }
            None => (self.gate_proj.forward(xs.clone()), self.up_proj.forward(xs)),
        };
        self.down_proj.forward(self.act.forward(gate) * up)
    }
}

/// Repeats each key/value head `n_rep` times: the grouped-query expansion.
fn repeat_kv(xs: Tensor<4>, n_rep: usize) -> Tensor<4> {
    if n_rep == 1 {
        return xs;
    }
    let [b, h, l, d] = xs.dims();
    xs.unsqueeze_dim::<5>(2)
        .expand([b, h, n_rep, l, d])
        .reshape([b, h * n_rep, l, d])
}

/// The fused kernel's options for causal attention, aligned on the bottom
/// right corner, through `window` positions when there is one. Leaving
/// `scale` unset keeps the default `1/sqrt(head_dim)`.
fn causal(window: Option<usize>) -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: true,
        causal_alignment: CausalAlignment::BottomRight,
        sliding_window: window.map(|w| u32::try_from(w).expect("a window fits in u32")),
    }
}

#[derive(Module, Debug)]
struct Attention {
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    /// The query, key and value projections as one matrix, when their weights
    /// are blocks of one kind, or else the query and key projections when
    /// theirs are; the projections it holds are then [`QLinear::absent`].
    fused: Option<QFused>,
    /// How many projections `fused` holds: 3, 2, or 0 without it.
    fused_parts: usize,
    o_proj: QLinear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn init(cfg: &TextConfig, layer: usize, weights: Weights<'_>, device: &Device) -> Self {
        let head_dim = cfg.head_dim();
        let (hidden, q_out, kv_out) = (
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            cfg.num_key_value_heads * head_dim,
        );
        let linear = |d_in, d_out, tensor: &str| {
            let config = linear_config(d_in, d_out).with_bias(cfg.attention_bias);
            QLinear::init(&config, &tensor_name(layer, tensor), weights, device)
        };
        let names: Vec<String> = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            .iter()
            .map(|t| tensor_name(layer, t))
            .collect();
        // Fused only without biases, which blocks never have.
        let fuse = |n: usize| {
            (!cfg.attention_bias && weights.same_kind(&names[..n], hidden))
                .then(|| {
                    QFused::init(
                        &names[..n],
                        hidden,
                        &[q_out, kv_out, kv_out][..n],
                        weights,
                        device,
                    )
                })
                .flatten()
        };
        let (fused, parts) = match fuse(3) {
            Some(fused) => (Some(fused), 3),
            None => match fuse(2) {
                Some(fused) => (Some(fused), 2),
                None => (None, 0),
            },
        };
        let q_proj = if parts >= 1 {
            QLinear::absent(hidden, q_out)
        } else {
            linear(hidden, q_out, "self_attn.q_proj")
        };
        let k_proj = if parts >= 2 {
            QLinear::absent(hidden, kv_out)
        } else {
            linear(hidden, kv_out, "self_attn.k_proj")
        };
        let v_proj = if parts >= 3 {
            QLinear::absent(hidden, kv_out)
        } else {
            linear(hidden, kv_out, "self_attn.v_proj")
        };
        Self {
            q_proj,
            k_proj,
            v_proj,
            fused,
            fused_parts: parts,
            o_proj: linear(q_out, hidden, "self_attn.o_proj"),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
        }
    }

    /// The queries `(B, H, L, D)` and the keys and values `(B, Hkv, L, D)` of
    /// `xs` `(B, L, hidden)`, the queries and keys rotated.
    // Shape letters, as the attention literature writes them.
    #[allow(clippy::many_single_char_names)]
    fn project(&self, xs: Tensor<3>, rotation: &Rotation) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, l, _] = xs.dims();
        // (B, L, H * D) -> (B, H, L, D)
        let split =
            |xs: Tensor<3>, heads: usize| xs.reshape([b, l, heads, self.head_dim]).swap_dims(1, 2);
        let (h, hkv) = (self.num_heads, self.num_kv_heads);
        // One token's queries and keys from the fused projection are one row:
        // viewed as H + Hkv heads, they are rotated in one launch, not two.
        if let Some(fused) = &self.fused
            && let Some(row) = fused.forward_row(xs.clone())
        {
            let heads = h + hkv + if self.fused_parts == 3 { hkv } else { 0 };
            let all = split(row, heads);
            let v = if self.fused_parts == 3 {
                all.clone().narrow(1, h + hkv, hkv)
            } else {
                split(self.v_proj.forward(xs), hkv)
            };
            let qk = rotation.apply(all.narrow(1, 0, h + hkv));
            let q = qk.clone().narrow(1, 0, h);
            let k = qk.narrow(1, h, hkv);
            return (q, k, v);
        }
        let (q, k, v) = match &self.fused {
            Some(fused) => {
                let mut parts = fused.forward(xs.clone()).into_iter();
                let q = parts.next().expect("a query");
                let k = parts.next().expect("a key");
                let v = parts.next().unwrap_or_else(|| self.v_proj.forward(xs));
                (q, k, v)
            }
            None => (
                self.q_proj.forward(xs.clone()),
                self.k_proj.forward(xs.clone()),
                self.v_proj.forward(xs),
            ),
        };
        (
            rotation.apply(split(q, h)),
            rotation.apply(split(k, hkv)),
            split(v, hkv),
        )
    }

    /// Attention of the tokens `xs` `(1, L, hidden)` at positions `offset..offset
    /// + L`, which stores their keys and values in `cache` as layer `layer`'s.
    // Shape letters, as the attention literature writes them.
    #[allow(clippy::many_single_char_names)]
    fn forward(
        &self,
        xs: Tensor<3>,
        rotation: &Rotation,
        cache: &mut KvCache,
        layer: usize,
        offset: usize,
    ) -> Tensor<3> {
        let [b, l, _] = xs.dims();
        let (q, k, v) = self.project(xs, rotation);
        let (k, v) = cache.append(layer, k, v, offset);
        let groups = self.num_heads / self.num_kv_heads;
        // One fused kernel rather than a matmul/softmax/matmul chain.
        let out = attention(
            q,
            repeat_kv(k, groups),
            repeat_kv(v, groups),
            None,
            None,
            None,
            causal(None),
        )
        .swap_dims(1, 2)
        .reshape([b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(out)
    }

    /// Attention of one token `xs` `(1, 1, hidden)` over the positions of
    /// layer `layer`'s cache before its own, `step.position` of the first
    /// `depth`, and over the token itself.
    ///
    /// Reads the cache and writes nothing: the token's keys and values come
    /// back with the output, `(2, Hkv, 1, D)`, for the caller to store.
    // Shape letters, as the attention literature writes them.
    #[allow(clippy::many_single_char_names)]
    fn forward_step(
        &self,
        xs: Tensor<3>,
        cache: &KvCache,
        layer: usize,
        step: &StepAttention,
    ) -> (Tensor<3>, Tensor<4>) {
        let [b, l, _] = xs.dims();
        let (cached_k, cached_v) = cache.layer(layer, step.depth);
        let (q, k, v) = self.project(xs, &step.rotation);
        // The token's own keys and values follow the cached ones: the cache
        // holds them only once the caller stores what the step returns.
        let cached = AttentionCache::new(step.position.clone(), step.depth)
            .with_appended(k.clone(), v.clone());
        let out = attention(
            q,
            cached_k,
            cached_v,
            None,
            None,
            Some(cached),
            causal(step.window),
        )
        .swap_dims(1, 2)
        .reshape([b, l, self.num_heads * self.head_dim]);
        (self.o_proj.forward(out), Tensor::cat(vec![k, v], 0))
    }
}

/// What a decoding step attends with besides the cache.
struct StepAttention {
    /// The step's position (1): the cached positions it attends before its
    /// own.
    position: Tensor<1, Int>,
    /// The cached positions the step's attention reads: a bucket at least
    /// `position`, so that it is the same launch for every position in it.
    depth: usize,
    /// The rotation at that position.
    rotation: Rotation,
    window: Option<usize>,
}

/// The time conditioning of Voxtral Realtime's decoder: a bottleneck from
/// the time embedding to a per-channel scale on the MLP's input.
#[derive(Module, Debug)]
struct AdaRmsNorm {
    linear1: Linear,
    linear2: Linear,
}

impl AdaRmsNorm {
    fn init(hidden: usize, bottleneck: usize, device: &Device) -> Self {
        Self {
            linear1: linear_config(hidden, bottleneck)
                .with_bias(false)
                .init(device),
            linear2: linear_config(bottleneck, hidden)
                .with_bias(false)
                .init(device),
        }
    }

    /// `1 + linear2(gelu(linear1(t_cond)))`: what the MLP's normalized input
    /// is multiplied by. The exact GELU, as `transformers` computes it.
    fn scale(&self, t_cond: Tensor<3>) -> Tensor<3> {
        let hidden = burn::tensor::activation::gelu(self.linear1.forward(t_cond));
        self.linear2.forward(hidden).add_scalar(1.0)
    }
}

#[derive(Module, Debug)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    /// Only in a decoder conditioned on time.
    ada_rms_norm: Option<AdaRmsNorm>,
}

impl DecoderLayer {
    fn init(cfg: &TextConfig, layer: usize, weights: Weights<'_>, device: &Device) -> Self {
        let norm = || {
            RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device)
        };
        Self {
            self_attn: Attention::init(cfg, layer, weights, device),
            mlp: Mlp::init(cfg, layer, weights, device),
            input_layernorm: norm(),
            post_attention_layernorm: norm(),
            ada_rms_norm: cfg
                .ada_rms_norm_dim
                .map(|dim| AdaRmsNorm::init(cfg.hidden_size, dim, device)),
        }
    }

    /// The layer on `xs` given what its attention made of them, `attend`.
    fn around(
        &self,
        xs: Tensor<3>,
        ada_scale: Option<&Tensor<3>>,
        attend: impl FnOnce(Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        let xs = xs.clone() + attend(rms_norm(&self.input_layernorm, xs));
        let hidden = rms_norm(&self.post_attention_layernorm, xs.clone());
        let hidden = match ada_scale {
            Some(scale) => hidden * scale.clone(),
            None => hidden,
        };
        xs + self.mlp.forward(hidden)
    }
}

/// The decoder layers and the final norm. Works on embeddings rather than
/// token ids, since the prompt's embeddings have the audio spliced in.
#[derive(Module, Debug)]
pub struct Transformer {
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
}

impl Transformer {
    /// The stack `cfg` describes, its projections' weights kept as `weights`
    /// says.
    pub fn init(cfg: &TextConfig, weights: Weights<'_>, device: &Device) -> Self {
        Self {
            layers: (0..cfg.num_hidden_layers)
                .map(|layer| DecoderLayer::init(cfg, layer, weights, device))
                .collect(),
            norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
        }
    }

    /// Conditions `state` on the time embedding `t_cond` `(1, 1, hidden)`:
    /// each layer's scale is the same for every token, so it is computed once
    /// per transcription rather than at every step. A decoder without time
    /// conditioning leaves `state` as it is.
    pub fn condition(&self, t_cond: &Tensor<3>, state: &mut TransformerState) {
        let scales: Option<Vec<Tensor<3>>> = self
            .layers
            .iter()
            .map(|layer| {
                layer
                    .ada_rms_norm
                    .as_ref()
                    .map(|ada| ada.scale(t_cond.clone()))
            })
            .collect();
        state.ada_scales = scales;
    }

    /// Runs `xs` `(1, L, hidden)`, whose first token sits at `offset`, and
    /// returns the normalized hidden states. Their keys and values are written
    /// into `state` at their positions.
    pub fn forward(
        &self,
        xs: Tensor<3>,
        offset: usize,
        state: &mut TransformerState,
        taps: &mut Taps,
    ) -> Tensor<3> {
        let [_, seq_len, _] = xs.dims();
        assert!(
            offset + seq_len <= state.capacity(),
            "positions {offset}..{} are past the {} the state holds",
            offset + seq_len,
            state.capacity()
        );
        // The prefill attends causally to everything before it; a sliding
        // window would have to be a mask there, and no prompt is that long.
        assert!(
            state.window.is_none_or(|window| offset + seq_len <= window),
            "a prefill to {} reaches past the decoder's window",
            offset + seq_len
        );
        let range = |at: usize| i64::try_from(at).expect("a position fits in i64");
        let positions =
            Tensor::<1, Int>::arange(range(offset)..range(offset + seq_len), &state.device);
        let rotation = state.tables.at(positions.unsqueeze());
        let mut xs = xs;
        for (i, layer) in self.layers.iter().enumerate() {
            let scale = state.ada_scales.as_ref().map(|scales| &scales[i]);
            let cache = &mut state.cache;
            xs = layer.around(xs, scale, |xs| {
                layer.self_attn.forward(xs, &rotation, cache, i, offset)
            });
            taps.record_with(|| format!("dec.layer.{i}"), &xs);
        }
        let xs = rms_norm(&self.norm, xs);
        taps.record("dec.norm", &xs);
        xs
    }

    /// Runs one token `xs` `(1, 1, hidden)` at the position held by `pos`
    /// (1), which is never read on the host, attending over the first `depth`
    /// positions of the cache, which must hold the position: the pass is the
    /// same for every position up to `depth`, so its kernels are compiled and
    /// tuned, and it is captured, once per depth.
    ///
    /// Reads `state` and writes nothing: returns the normalized hidden state
    /// and the token's keys and values, `(2 × layers, Hkv, 1, D)`, which the
    /// caller stores with [`TransformerState::store`] before the next step.
    pub fn forward_at(
        &self,
        xs: Tensor<3>,
        pos: &Tensor<1, Int>,
        state: &TransformerState,
        depth: usize,
    ) -> (Tensor<3>, Tensor<4>) {
        let step = StepAttention {
            position: pos.clone(),
            depth,
            rotation: state.tables.at(pos.clone().unsqueeze()),
            window: state.window,
        };
        let mut kvs = Vec::with_capacity(self.layers.len());
        let mut xs = xs;
        for (i, layer) in self.layers.iter().enumerate() {
            let scale = state.ada_scales.as_ref().map(|scales| &scales[i]);
            xs = layer.around(xs, scale, |xs| {
                let (out, kv) = layer.self_attn.forward_step(xs, &state.cache, i, &step);
                kvs.push(kv);
                out
            });
        }
        (rms_norm(&self.norm, xs), Tensor::cat(kvs, 0))
    }
}
