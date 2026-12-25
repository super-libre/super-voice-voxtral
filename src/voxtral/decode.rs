// SPDX-License-Identifier: GPL-3.0-only
//! Decoding steps captured as graphs and replayed, for both models.
//!
//! Run as plain operations, a step is a couple of thousand tensor operations,
//! each through Burn's fusion thread, and the host takes longer to queue them
//! than the GPU to run them (see `docs/port-notes.md`). Captured once with
//! [`capture`], a step replays as one driver call.
//!
//! A step reads the buffers it was captured with: the decoder's cache, the
//! token it feeds and the position it is at, and for Voxtral Realtime the
//! audio embedding of every position. It writes nothing in place — Burn
//! writes nothing in place while it captures, so a write would land in a
//! buffer of the capture's own — and returns the token it chose and the keys
//! and values of the token it fed. The host stores those after each replay,
//! writes that land in place: the keys and values at the token's position,
//! and, for a decoder that keeps every token on the device, the choice in a
//! buffer of tokens by position.
//!
//! A step attends over a bucket of the cache's first positions, its depth: a
//! power of two from [`MIN_DEPTH`] that holds the step's position. Its shapes
//! are the depth's, not the position's, so a handful of graphs, one per
//! depth, serve every position, all over the same cache. The cache is sized
//! up front; past its capacity it grows by doubling, and every graph captured
//! over the old one is captured again, lazily.
//!
//! On a device without graphs, a replay runs the step as plain operations,
//! through the same buffers.
//!
//! Taken from S1-mini's decoder (`super-voice-s1-mini`, `src/qwen3/model.rs`).

// `slice_assign` takes one range per dimension, in an array: one for a
// one-dimensional tensor.
#![allow(clippy::single_range_in_vec_init)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, PoisonError};

use burn::prelude::*;
use burn::tensor::{DType, Graph, IndexingUpdateOp, capture};
use burn_std::RuntimeKind;

use crate::voxtral::model::LanguageModel;
use crate::voxtral::transformer::TransformerState;

/// The smallest attention depth a step uses.
pub const MIN_DEPTH: usize = 256;

/// The depth a step at `pos` attends over: the smallest power of two that
/// holds its position, and at least [`MIN_DEPTH`].
pub fn depth_for(pos: usize) -> usize {
    (pos + 1).next_power_of_two().max(MIN_DEPTH)
}

/// What the captured steps read besides the model, shared by all of them and
/// by the host, which writes them between replays.
struct StepState {
    transformer: TransformerState,
    /// The token a step feeds and its position, (2).
    inputs: Tensor<1, Int>,
    /// `(capacity, hidden)`: the audio embedding added at every position, for
    /// Voxtral Realtime.
    audio: Option<Tensor<2>>,
    /// `(capacity)`: the token chosen at every position, for a decoder that
    /// reads them once rather than a step at a time.
    tokens: Option<Tensor<1, Int>>,
    /// `(capacity)`, f32: the probability of the choice at every position,
    /// when the decoder keeps scores.
    probs: Option<Tensor<1>>,
    /// `(capacity, K)`: the likeliest tokens at every position and their
    /// probabilities, when it keeps alternatives.
    top: Option<(Tensor<2>, Tensor<2, Int>)>,
}

/// What a step returns: the token it chose, (1), the keys and values of the
/// token it fed, for the host to store, and when the decoder keeps scores,
/// the choice's scores.
type StepOutput = (Tensor<1, Int>, Tensor<4>, Option<ScoreRow>);

/// What a step's logits say of its choice: the choice's probability, (1),
/// and the [`ALTERNATIVES`] likeliest tokens, choice included, and their
/// probabilities, (K) each.
#[derive(Clone)]
pub struct ScoreRow {
    prob: Tensor<1>,
    top: (Tensor<1>, Tensor<1, Int>),
}

/// How many of the likeliest tokens a step keeps when words are asked for:
/// the choice and up to three others, a word's alternatives.
pub const ALTERNATIVES: usize = 4;

/// What a decoder keeps of every choice besides the token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scoring {
    /// Nothing: a request that asks for no words pays for none.
    Off,
    /// The choice's probability and the likeliest tokens at its position.
    Alternatives,
}

/// What the logits of a step say of their choice, the argmax: its softmax
/// probability, `exp(max - logsumexp)`, which is one over the sum of
/// `exp(logit - max)`; and the [`ALTERNATIVES`] likeliest tokens and theirs.
/// Computed in f32 on the device, so only these few numbers are ever read.
pub fn score_logits(logits: Tensor<1>) -> ScoreRow {
    let logits = logits.cast(DType::F32);
    // `(1)`, which broadcasts over the vocabulary.
    let max = logits.clone().max();
    let shifted = logits - max;
    let sum = shifted.clone().exp().sum();
    let prob = sum.recip();
    let (values, ids) = shifted.topk_with_indices(ALTERNATIVES, 0);
    let top = (values.exp() * prob.clone(), ids);
    ScoreRow { prob, top }
}

/// The scores of one choice, as read back.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenScore {
    /// The choice's probability.
    pub prob: f32,
    /// The likeliest tokens at its position and their probabilities,
    /// likeliest first, the choice among them; empty unless asked for.
    pub top: Vec<(u32, f32)>,
    /// The guesses of `top` the decoder checked (see
    /// [`StepDecoder::check_guesses`]), each with the model's choice after
    /// it, fed in place of this one.
    pub checked: Vec<(u32, u32)>,
}

/// Whether the guess `guess`, of probability `prob`, at the choice
/// `tokens[i]` is worth a check that it is a whole word: one decoder step.
pub type Worth<'a> = &'a dyn Fn(&[u32], usize, u32, f32) -> bool;

/// A captured step.
type Step = Graph<StepOutput, Box<dyn FnMut() -> StepOutput>>;

/// The token a step is fed.
// One lives at a time, for the call it is passed to.
#[allow(clippy::large_enum_variant)]
pub enum Fed {
    /// Chosen by the host: the prefill's choice, or a forced token.
    Host(u32),
    /// The choice a previous step left on the device, (1).
    Device(Tensor<1, Int>),
}

/// A transcription's decoder: its cache, and its steps, captured.
pub struct StepDecoder {
    state: Rc<RefCell<StepState>>,
    steps: HashMap<usize, Step>,
    lm: LanguageModel,
    device: Device,
    scoring: Scoring,
    /// How many steps were captured, recaptures included.
    captures: usize,
}

impl StepDecoder {
    /// A decoder over `state`, conditioned already where its model is.
    /// `audio`, `(capacity, hidden)`, is added to every position's
    /// embedding; `keep_tokens` keeps every choice in a buffer for
    /// [`Self::read`], and `scoring` what [`Self::read_scores`] gives of
    /// each.
    pub fn new(
        lm: &LanguageModel,
        state: TransformerState,
        audio: Option<Tensor<2>>,
        keep_tokens: bool,
        scoring: Scoring,
        device: &Device,
    ) -> Self {
        let capacity = state.capacity();
        Self {
            state: Rc::new(RefCell::new(StepState {
                transformer: state,
                inputs: Tensor::zeros([2], device),
                audio,
                tokens: keep_tokens.then(|| Tensor::zeros([capacity], device)),
                probs: (scoring != Scoring::Off)
                    .then(|| Tensor::zeros([capacity], (device, DType::F32))),
                top: (scoring != Scoring::Off).then(|| {
                    (
                        Tensor::zeros([capacity, ALTERNATIVES], (device, DType::F32)),
                        Tensor::zeros([capacity, ALTERNATIVES], device),
                    )
                }),
            })),
            steps: HashMap::new(),
            lm: lm.clone(),
            device: device.clone(),
            scoring,
            captures: 0,
        }
    }

    /// The positions the cache holds.
    pub fn capacity(&self) -> usize {
        self.state.borrow().transformer.capacity()
    }

    /// Runs `f` on the transformer's state, for a prefill.
    pub fn with_state<T>(&mut self, f: impl FnOnce(&mut TransformerState) -> T) -> T {
        f(&mut self.state.borrow_mut().transformer)
    }

    /// Makes sure the cache holds at least `needed` positions, growing it to
    /// a power of two — and dropping every captured step, which reads the old
    /// one — when it does not. Everything written so far is kept.
    pub fn ensure_capacity(&mut self, needed: usize) {
        let old = self.capacity();
        if needed <= old {
            return;
        }
        let capacity = needed.next_power_of_two();
        // The steps replay against the old buffers, so they go before those
        // move.
        self.steps.clear();
        let state = &mut *self.state.borrow_mut();
        state.transformer.grow(capacity);
        if let Some(audio) = &mut state.audio {
            let [_, hidden] = audio.dims();
            *audio = Tensor::zeros([capacity, hidden], (&self.device, audio.dtype()))
                .slice_assign([0..old, 0..hidden], audio.clone());
        }
        if let Some(tokens) = &mut state.tokens {
            *tokens =
                Tensor::zeros([capacity], &self.device).slice_assign([0..old], tokens.clone());
        }
        if let Some(probs) = &mut state.probs {
            *probs = Tensor::zeros([capacity], (&self.device, DType::F32))
                .slice_assign([0..old], probs.clone());
        }
        if let Some((probs, ids)) = &mut state.top {
            *probs = Tensor::zeros([capacity, ALTERNATIVES], (&self.device, DType::F32))
                .slice_assign([0..old, 0..ALTERNATIVES], probs.clone());
            *ids = Tensor::zeros([capacity, ALTERNATIVES], &self.device)
                .slice_assign([0..old, 0..ALTERNATIVES], ids.clone());
        }
    }

    /// Writes the scores of the choice at position `pos`, in place: the
    /// prefill's, which no step chose.
    pub fn write_scores(&mut self, pos: usize, row: ScoreRow) {
        self.ensure_capacity(pos + 1);
        let at = position(pos, &self.device);
        store_scores(&mut self.state.borrow_mut(), &at, row);
    }

    /// Writes `rows` `(len, hidden)` of audio at positions `at..at + len`, in
    /// place.
    pub fn write_audio(&mut self, at: usize, rows: Tensor<2>) {
        let [len, hidden] = rows.dims();
        self.ensure_capacity(at + len);
        if let Some(audio) = &mut self.state.borrow_mut().audio {
            audio.inplace(|audio| audio.slice_assign([at..at + len, 0..hidden], rows));
        }
    }

    /// The audio rows `start..start + len`, for a prefill.
    pub fn audio_rows(&self, start: usize, len: usize) -> Option<Tensor<2>> {
        self.state
            .borrow()
            .audio
            .as_ref()
            .map(|audio| audio.clone().narrow(0, start, len))
    }

    /// Writes `token` (1), on the device, as the choice at position `pos`.
    pub fn write_token(&mut self, pos: usize, token: Tensor<1, Int>) {
        let pos = position(pos, &self.device);
        if let Some(tokens) = &mut self.state.borrow_mut().tokens {
            tokens.inplace(|tokens| tokens.select_assign(0, pos, token, IndexingUpdateOp::Assign));
        }
    }

    /// Queues the step that feeds `token` at `pos`, and returns the token it
    /// chooses, on the device: an output of the captured step, which its next
    /// replay overwrites, so it is read, or fed, before that one is queued.
    pub fn enqueue(&mut self, pos: usize, token: Fed) -> Tensor<1, Int> {
        let depth = depth_for(pos);
        self.ensure_capacity(depth);
        let at = position(pos, &self.device);
        let inputs = match token {
            Fed::Host(token) => Tensor::cat(
                vec![
                    Tensor::<1, Int>::from_data([i64::from(token)], &self.device),
                    at.clone(),
                ],
                0,
            ),
            Fed::Device(token) => Tensor::cat(vec![token, at.clone()], 0),
        };
        // In place: the buffer is what the captured steps read.
        self.state
            .borrow_mut()
            .inputs
            .inplace(|buffer| buffer.slice_assign([0..2], inputs));
        let (next, kv, row) = match self.steps.entry(depth) {
            // Safety: every buffer the step reads or writes is kept alive by
            // the shared state, by the modules its closure owns or by the
            // graph, the writes before and after go through the same device
            // client and stream as the replay, and nothing else touches those
            // buffers meanwhile.
            Entry::Occupied(mut step) => unsafe { step.get_mut().replay() }.clone(),
            // A capture ends by running the step once, on the inputs just
            // written.
            Entry::Vacant(slot) => {
                self.captures += 1;
                slot.insert(capture_step(
                    &self.lm,
                    &self.state,
                    depth,
                    self.scoring,
                    &self.device,
                ))
                .output()
                .clone()
            }
        };
        // Also in place, for the steps to read at the next positions. The
        // position is this step's own, not the shared buffer's, which the
        // next step overwrites: a tensor written before a replay keeps its
        // value through it, as CubeCL hands a replay none of the memory it
        // gave out since the capture.
        let state = &mut *self.state.borrow_mut();
        state.transformer.store(kv, at.clone());
        if let Some(row) = row {
            store_scores(state, &at, row);
        }
        if let Some(tokens) = &mut state.tokens {
            tokens.inplace(|tokens| {
                tokens.select_assign(0, at, next.clone(), IndexingUpdateOp::Assign)
            });
        }
        next
    }

    /// The cache, once the decoder is done: the graphs, which read it, go
    /// first.
    pub fn into_state(mut self) -> TransformerState {
        self.steps.clear();
        let state = Rc::clone(&self.state);
        drop(self);
        Rc::try_unwrap(state)
            .ok()
            .expect("the graphs held the only other references to the state")
            .into_inner()
            .transformer
    }

    /// The tokens kept at positions `from..from + len`; see
    /// [`Self::new`]'s `keep_tokens`. A failed read — the device out of
    /// memory, say — is the request's error, not a panic.
    pub fn read(&self, from: usize, len: usize) -> Result<Vec<u32>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let tokens = self
            .state
            .borrow()
            .tokens
            .clone()
            .ok_or("this decoder keeps no tokens")?;
        tokens
            .narrow(0, from, len)
            .try_into_data()
            .map_err(|err| format!("reading the tokens failed: {err}"))?
            .convert::<i64>()
            .iter::<i64>()
            .map(|id| u32::try_from(id).map_err(|_| "the argmax is not a token id".to_string()))
            .collect()
    }
}

impl StepDecoder {
    /// The scores kept at positions `from..from + len`; see [`Self::new`]'s
    /// `scoring`. Empty when it keeps none. A few numbers a position: the
    /// vocabulary's logits never leave the device.
    pub fn read_scores(&self, from: usize, len: usize) -> Result<Vec<TokenScore>, String> {
        let state = self.state.borrow();
        let Some(probs) = state.probs.clone() else {
            return Ok(Vec::new());
        };
        if len == 0 {
            return Ok(Vec::new());
        }
        let probs = read_f32(probs.narrow(0, from, len))?;
        let top = match &state.top {
            Some((top_probs, ids)) => {
                let top_probs = read_f32(top_probs.clone().narrow(0, from, len))?;
                let ids = ids
                    .clone()
                    .narrow(0, from, len)
                    .try_into_data()
                    .map_err(|err| format!("reading the alternatives failed: {err}"))?
                    .convert::<i64>()
                    .iter::<i64>()
                    .collect::<Vec<i64>>();
                Some((top_probs, ids))
            }
            None => None,
        };
        Ok(probs
            .into_iter()
            .enumerate()
            .map(|(i, prob)| TokenScore {
                prob,
                top: top.as_ref().map_or_else(Vec::new, |(top_probs, ids)| {
                    (0..ALTERNATIVES)
                        .filter_map(|k| {
                            let at = i * ALTERNATIVES + k;
                            u32::try_from(ids[at]).ok().map(|id| (id, top_probs[at]))
                        })
                        .collect()
                }),
                checked: Vec::new(),
            })
            .collect())
    }

    /// Checks the guesses at `tokens`' choices that `worth` picks: each is
    /// fed in place of its choice, at the position after the one that chose
    /// it, and the model's next choice is kept in [`TokenScore::checked`],
    /// which shows whether the guess is a whole word (see
    /// [`crate::words::ends_word`]). `scores[i]` is the choice `tokens[i]`
    /// made at position `from + i`; a guess whose position is `end` or past
    /// it, where no step ran, is not checked.
    ///
    /// Runs once the decoder's tokens and scores are read: a check writes
    /// its guess's keys and values, choice and scores at its own position.
    /// A later step only reads those, so the checks go from the last
    /// position back, each reading the decode's own context before it.
    /// Nothing decodes on this cache after them but a new prompt.
    pub fn check_guesses(
        &mut self,
        from: usize,
        end: usize,
        tokens: &[u32],
        scores: &mut [TokenScore],
        worth: Worth<'_>,
    ) -> Result<(), String> {
        let mut reads = Vec::new();
        for (i, score) in scores.iter().enumerate().rev() {
            let at = from + i + 1;
            if at >= end || i >= tokens.len() {
                continue;
            }
            for &(guess, prob) in &score.top {
                if guess == tokens[i] || !worth(tokens, i, guess, prob) {
                    continue;
                }
                let next = self.enqueue(at, Fed::Host(guess));
                // Read before the next check is queued: it writes the same
                // output buffer, and the copy runs in stream order.
                reads.push((i, guess, start_read(next)));
            }
        }
        let checked = reads.len();
        for (i, guess, read) in reads {
            let next = finish_read(read)?;
            scores[i].checked.push((guess, next));
        }
        log::debug!("checked {checked} guesses for whole words");
        Ok(())
    }
}

/// `tensor`'s values, read back as f32.
fn read_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, String> {
    Ok(tensor
        .try_into_data()
        .map_err(|err| format!("reading the scores failed: {err}"))?
        .convert::<f32>()
        .iter::<f32>()
        .collect())
}

/// Writes `row` at position `at` (1) of the score buffers, in place.
fn store_scores(state: &mut StepState, at: &Tensor<1, Int>, row: ScoreRow) {
    if let Some(probs) = &mut state.probs {
        probs.inplace(|probs| {
            probs.select_assign(0, at.clone(), row.prob, IndexingUpdateOp::Assign)
        });
    }
    if let Some((probs, ids)) = &mut state.top {
        let (top_probs, top_ids) = row.top;
        probs.inplace(|probs| {
            probs.select_assign(
                0,
                at.clone(),
                top_probs.unsqueeze::<2>(),
                IndexingUpdateOp::Assign,
            )
        });
        ids.inplace(|ids| {
            ids.select_assign(
                0,
                at.clone(),
                top_ids.unsqueeze::<2>(),
                IndexingUpdateOp::Assign,
            )
        });
    }
}

impl Drop for StepDecoder {
    fn drop(&mut self) {
        // The graphs go before the buffers they were captured on.
        self.steps.clear();
    }
}

/// `pos` as a one-element tensor on `device`.
fn position(pos: usize, device: &Device) -> Tensor<1, Int> {
    let pos = i64::try_from(pos).expect("a position fits in i64");
    Tensor::<1, Int>::from_data([pos], device)
}

/// Captures the step attending over `depth` positions of the cache in
/// `state`.
fn capture_step(
    lm: &LanguageModel,
    state: &Rc<RefCell<StepState>>,
    depth: usize,
    scoring: Scoring,
    device: &Device,
) -> Step {
    let lm = lm.clone();
    let state = Rc::clone(state);
    let mut run: Box<dyn FnMut() -> StepOutput> = Box::new(move || {
        let state = &*state.borrow();
        let token = state.inputs.clone().narrow(0, 0, 1).reshape([1, 1]);
        let pos = state.inputs.clone().narrow(0, 1, 1);
        let mut xs = lm.model.embed_tokens.forward(token);
        if let Some(audio) = &state.audio {
            xs = xs + audio.clone().select(0, pos.clone()).unsqueeze::<3>();
        }
        let (hidden, kv) = lm
            .model
            .transformer
            .forward_at(xs, &pos, &state.transformer, depth);
        let logits = lm.logits(hidden);
        let row = (scoring != Scoring::Off).then(|| score_logits(logits.clone()));
        (logits.argmax(0), kv, row)
    });
    // Compiled and autotuned outside the capture: tuning allocates the buffers
    // of every candidate it benchmarks, which a capture would keep. The step
    // writes nothing, so running it is harmless.
    let _ = run().0.into_data();
    capture(device, run)
}

/// Starts reading `token` now, in stream order: an ordinary read copies the
/// bytes only once they are first looked at, after whatever was queued
/// meanwhile, the next step included.
pub fn start_read(
    token: Tensor<1, Int>,
) -> impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>> {
    // Eager reads are what a backend serving an async runtime does.
    eager_reads(|| token.into_data_async())
}

/// Held while [`eager_reads`] has every read of the process declared eager:
/// the kind is one process-wide switch, so two threads flipping it at once
/// would interleave, one's restore ending the other's eager read early or
/// leaving every read eager for good.
static EAGER_READS: Mutex<()> = Mutex::new(());

/// Runs `read` with the reads it starts declared eager, then puts back the
/// kind it found, on a panic too.
///
/// A per-read way to ask for an eager read in Burn would replace this flip of
/// a global (see the Qwen TTS port's notes).
fn eager_reads<T>(read: impl FnOnce() -> T) -> T {
    /// Restores the kind when dropped, before it releases the lock.
    struct Restore {
        kind: RuntimeKind,
        _held: MutexGuard<'static, ()>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            burn_std::set_runtime_kind(self.kind);
        }
    }
    // A thread that panicked holding the lock has already put the kind back.
    let held = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = Restore {
        kind: burn_std::runtime_kind(),
        _held: held,
    };
    burn_std::set_runtime_kind(RuntimeKind::Async);
    read()
}

/// The token `read` was started on. A failed read — the device out of
/// memory, say — is the request's error, not a panic.
pub fn finish_read(
    read: impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>>,
) -> Result<u32, String> {
    let data =
        burn::tensor::read_sync(read).map_err(|err| format!("reading the token failed: {err}"))?;
    let value = data
        .convert::<i64>()
        .iter::<i64>()
        .next()
        .ok_or("a token tensor holds one value")?;
    u32::try_from(value).map_err(|_| "the argmax is not a token id".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depths_come_in_powers_of_two_that_hold_the_position() {
        assert_eq!(depth_for(0), MIN_DEPTH);
        assert_eq!(depth_for(255), 256);
        assert_eq!(depth_for(256), 512);
        assert_eq!(depth_for(383), 512);
        assert_eq!(depth_for(1023), 1024);
        assert_eq!(depth_for(1024), 2048);
        for pos in 0..5000 {
            assert!(depth_for(pos) > pos);
        }
    }
}
