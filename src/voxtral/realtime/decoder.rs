// SPDX-License-Identifier: GPL-3.0-only
//! Decoding steps captured as a graph and replayed.
//!
//! Run as plain operations, a step is about 1,800 tensor operations, each
//! through Burn's fusion thread, and the host takes longer to queue them than
//! the GPU to run them (see `docs/port-notes.md`). Captured once with
//! [`capture`], a step replays as one driver call. A replay reads and writes
//! the buffers it was captured with, in place: the decoder's caches, the
//! audio, the token it reads and the position it is at, and a buffer of every
//! token by position, which the step writes its argmax into. The host writes
//! the position before each replay and reads the tokens when it needs them.
//!
//! On a device without graphs, a replay runs the step as plain operations,
//! through the same buffers.

use std::cell::RefCell;
use std::rc::Rc;

use burn::prelude::*;
use burn::tensor::{Graph, IndexingUpdateOp, capture};

use crate::voxtral::config::TextConfig;
use crate::voxtral::model::{LanguageModel, Taps};
use crate::voxtral::transformer::TransformerState;

/// `</s>`: the model ends a transcript with it when it ends early.
pub(super) const EOS: u32 = 2;

/// The buffers a captured step reads and writes.
struct Step {
    state: TransformerState,
    /// `(capacity, hidden)`: the audio embedding of every position.
    audio: Tensor<2>,
    /// The token the step reads, the one written at the position before.
    token: Tensor<1, Int>,
    /// The position the step is at.
    pos: Tensor<1, Int>,
    /// `(capacity)`: the token written at every position.
    tokens: Tensor<1, Int>,
}

type Pass = Graph<Tensor<1, Int>, Box<dyn FnMut() -> Tensor<1, Int>>>;

/// A transcription's decoder: its state and audio, and its step, captured.
pub(super) struct Decoder {
    buffers: Rc<RefCell<Step>>,
    graph: Option<Pass>,
    lm: LanguageModel,
    device: Device,
}

impl Decoder {
    /// A decoder over `state`, conditioned already, and `audio` `(capacity,
    /// hidden)`, as long as the state's caches. Its step is captured by
    /// [`Self::capture`].
    pub(super) fn new(
        lm: &LanguageModel,
        state: TransformerState,
        audio: Tensor<2>,
        device: &Device,
    ) -> Self {
        let capacity = state.capacity();
        Self {
            buffers: Rc::new(RefCell::new(Step {
                state,
                audio,
                token: Tensor::zeros([1], device),
                pos: Tensor::zeros([1], device),
                tokens: Tensor::zeros([capacity], device),
            })),
            graph: None,
            lm: lm.clone(),
            device: device.clone(),
        }
    }

    /// The positions the decoder holds. The last is the captures' scratch,
    /// which no step may reach.
    pub(super) fn capacity(&self) -> usize {
        self.buffers.borrow().state.capacity()
    }

    /// Runs the prompt `input_ids` over the first positions, with its audio,
    /// and returns the logits it ends with, for [`Self::start`].
    pub(super) fn prefill(&mut self, input_ids: &[u32]) -> Tensor<1> {
        {
            let step = &mut *self.buffers.borrow_mut();
            let embeds = self.lm.embed(input_ids, &self.device)
                + step
                    .audio
                    .clone()
                    .narrow(0, 0, input_ids.len())
                    .unsqueeze::<3>();
            let hidden =
                self.lm
                    .model
                    .transformer
                    .forward(embeds, 0, &mut step.state, &mut Taps::off());
            self.lm.logits(hidden.narrow(1, input_ids.len() - 1, 1))
        }
    }

    /// Writes the argmax of `logits` as the token at position `at`, the one
    /// the step at `at + 1` reads.
    pub(super) fn start(&mut self, logits: &Tensor<1>, at: usize) {
        let first = logits.clone().argmax(0);
        let step = &mut *self.buffers.borrow_mut();
        step.write_position(at, &self.device);
        let at = step.pos.clone();
        step.tokens
            .inplace(|tokens| tokens.select_assign(0, at, first.clone(), IndexingUpdateOp::Assign));
        step.token.inplace(|token| token.slice_assign(0..1, first));
    }

    /// Captures the step. Its runs before and during the capture write their
    /// keys, values and token at the last position, which no step reaches,
    /// and the token the next step reads, which [`Self::start`] or
    /// [`Self::grow`] writes again. The first run compiles and tunes the
    /// step's kernels outside the capture, which would otherwise keep every
    /// buffer the tuning allocates.
    pub(super) fn capture(&mut self) -> Result<(), String> {
        self.graph = None;
        let capacity = self.capacity();
        self.buffers
            .borrow_mut()
            .write_position(capacity - 1, &self.device);
        let lm = self.lm.clone();
        let buffers = Rc::clone(&self.buffers);
        let mut run: Box<dyn FnMut() -> Tensor<1, Int>> = Box::new(move || {
            let step = &mut *buffers.borrow_mut();
            let pos = step.pos.clone();
            let embeds = lm
                .model
                .embed_tokens
                .forward(step.token.clone().reshape([1, 1]))
                + step.audio.clone().select(0, pos.clone()).unsqueeze::<3>();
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
        run()
            .try_into_data()
            .map_err(|err| format!("running the decoding step failed: {err}"))?;
        self.graph = Some(capture(&self.device, run));
        Ok(())
    }

    /// One step at `pos`: reads the token at `pos - 1` and the audio at
    /// `pos`, and writes the token at `pos`.
    pub(super) fn step(&mut self, pos: usize) {
        self.buffers.borrow_mut().write_position(pos, &self.device);
        let graph = self
            .graph
            .as_mut()
            .expect("a step before the decoder's capture");
        // Safety: every buffer the step reads or writes is the model's, held
        // by `self.lm`, or `self.buffers`', all alive as long as the graph,
        // which is dropped first (see `Drop`) or before they move (see
        // `grow`); the host writes and reads them through the same device
        // client as the replay; and nothing else touches them.
        let _ = unsafe { graph.replay() };
    }

    /// Writes `rows` `(len, hidden)` of audio at positions `at..at + len`,
    /// in place.
    pub(super) fn write_audio(&mut self, at: usize, rows: Tensor<2>) {
        let [len, hidden] = rows.dims();
        self.buffers
            .borrow_mut()
            .audio
            .inplace(|audio| audio.slice_assign([at..at + len, 0..hidden], rows));
    }

    /// The tokens at positions `from..from + len`, up to the end-of-sequence
    /// token, which they include. A failed read — the device out of memory,
    /// say — is the request's error, not a panic; see `Voxtral::generate`.
    pub(super) fn read(&self, from: usize, len: usize) -> Result<Vec<u32>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let tokens = self.buffers.borrow().tokens.clone();
        let ids = tokens
            .narrow(0, from, len)
            .try_into_data()
            .map_err(|err| format!("reading the tokens failed: {err}"))?
            .convert::<i64>()
            .try_into_vec::<i64>()
            .map_err(|err| format!("reading the tokens failed: {err:?}"))?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let token = u32::try_from(id).map_err(|_| "the argmax is not a token id")?;
            out.push(token);
            if token == EOS {
                break;
            }
        }
        Ok(out)
    }

    /// Makes room for `capacity` positions, keeping everything written so
    /// far, and captures the step again over the moved buffers, if it was
    /// captured. `next` is the position the next step is at, whose token
    /// the capture overwrites and which is written back.
    pub(super) fn grow(
        &mut self,
        cfg: &TextConfig,
        capacity: usize,
        next: usize,
    ) -> Result<(), String> {
        let old = self.capacity();
        if capacity <= old {
            return Ok(());
        }
        let captured = self.graph.is_some();
        // The step replays against the old buffers, so it goes before they
        // move.
        self.graph = None;
        {
            let step = &mut *self.buffers.borrow_mut();
            step.state.grow(cfg, capacity);
            let [_, hidden] = step.audio.dims();
            step.audio = Tensor::zeros([capacity, hidden], (&self.device, step.audio.dtype()))
                .slice_assign([0..old, 0..hidden], step.audio.clone());
            step.tokens =
                Tensor::zeros([capacity], &self.device).slice_assign(0..old, step.tokens.clone());
        }
        if captured {
            self.capture()?;
            let step = &mut *self.buffers.borrow_mut();
            let last = step.tokens.clone().narrow(0, next - 1, 1);
            step.token.inplace(|token| token.slice_assign(0..1, last));
        }
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // The graph goes before the buffers it was captured on.
        self.graph = None;
    }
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
