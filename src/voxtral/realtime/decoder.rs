// SPDX-License-Identifier: GPL-3.0-only
//! Voxtral Realtime's decoding steps, captured as graphs and replayed.
//!
//! The steps are [`crate::voxtral::decode`]'s, with the audio embedding of
//! every position added to the token's: each step reads the token the step
//! before chose, on the device, and keeps its own choice in a buffer of every
//! token by position, which the host reads when it needs them. The host
//! writes the audio as it comes, the position before each replay, and the
//! step's keys and values after it.

use burn::prelude::*;

use crate::voxtral::decode::{Fed, Scoring, StepDecoder, TokenScore, Worth, score_logits};
use crate::voxtral::model::{LanguageModel, Taps};
use crate::voxtral::transformer::TransformerState;

/// `</s>`: the model ends a transcript with it when it ends early.
pub(super) const EOS: u32 = 2;

/// A transcription's decoder: its state and audio, and its steps, captured.
pub(super) struct Decoder {
    steps: StepDecoder,
    /// The token the last step chose, on the device, which the next step
    /// reads.
    last: Option<Tensor<1, Int>>,
    scoring: Scoring,
    lm: LanguageModel,
    device: Device,
}

impl Decoder {
    /// A decoder over `state`, conditioned already, and `audio` `(capacity,
    /// hidden)`, as long as the state's cache, keeping what `scoring` asks of
    /// every token.
    pub(super) fn new(
        lm: &LanguageModel,
        state: TransformerState,
        audio: Tensor<2>,
        scoring: Scoring,
        device: &Device,
    ) -> Self {
        Self {
            steps: StepDecoder::new(lm, state, Some(audio), true, scoring, device),
            scoring,
            last: None,
            lm: lm.clone(),
            device: device.clone(),
        }
    }

    /// The positions the decoder holds.
    pub(super) fn capacity(&self) -> usize {
        self.steps.capacity()
    }

    /// Runs the prompt `input_ids` over the first positions, with its audio,
    /// and returns the logits it ends with, for [`Self::start`].
    pub(super) fn prefill(&mut self, input_ids: &[u32]) -> Tensor<1> {
        let len = input_ids.len();
        let audio = self
            .steps
            .audio_rows(0, len)
            .expect("a realtime decoder has audio");
        let embeds = self.lm.embed(input_ids, &self.device) + audio.unsqueeze::<3>();
        let lm = &self.lm;
        let hidden = self.steps.with_state(|state| {
            lm.model
                .transformer
                .forward(embeds, 0, state, &mut Taps::off())
        });
        self.lm.logits(hidden.narrow(1, len - 1, 1))
    }

    /// Writes the argmax of `logits` as the token at position `at`, the one
    /// the step at `at + 1` reads.
    pub(super) fn start(&mut self, logits: &Tensor<1>, at: usize) {
        let first = logits.clone().argmax(0);
        self.steps.write_token(at, first.clone());
        if self.scoring != Scoring::Off {
            let row = score_logits(logits.clone());
            self.steps.write_scores(at, row);
        }
        self.last = Some(first);
    }

    /// One step at `pos`: reads the token at `pos - 1` and the audio at
    /// `pos`, and writes the token at `pos`.
    pub(super) fn step(&mut self, pos: usize) {
        let last = self.last.take().expect("a step after the decoder's start");
        self.last = Some(self.steps.enqueue(pos, Fed::Device(last)));
    }

    /// Writes `rows` `(len, hidden)` of audio at positions `at..at + len`,
    /// in place.
    pub(super) fn write_audio(&mut self, at: usize, rows: Tensor<2>) {
        self.steps.write_audio(at, rows);
    }

    /// The tokens at positions `from..from + len`, up to the end-of-sequence
    /// token, which they include. A failed read — the device out of memory,
    /// say — is the request's error, not a panic; see `Voxtral::generate`.
    pub(super) fn read(&self, from: usize, len: usize) -> Result<Vec<u32>, String> {
        let mut tokens = self.steps.read(from, len)?;
        if let Some(end) = tokens.iter().position(|&t| t == EOS) {
            tokens.truncate(end + 1);
        }
        Ok(tokens)
    }

    /// [`Self::read`], with each token's scores, as the decoder's `scoring`
    /// keeps them: none when it keeps none.
    pub(super) fn read_scored(
        &self,
        from: usize,
        len: usize,
    ) -> Result<(Vec<u32>, Vec<TokenScore>), String> {
        let tokens = self.read(from, len)?;
        let scores = self.steps.read_scores(from, tokens.len())?;
        Ok((tokens, scores))
    }

    /// Checks the guesses at `tokens`, read from position `from` with their
    /// `scores`, that `worth` picks, fed at positions before `end`; see
    /// [`StepDecoder::check_guesses`]. The decoder writes nothing after.
    pub(super) fn check_guesses(
        &mut self,
        from: usize,
        end: usize,
        tokens: &[u32],
        scores: &mut [TokenScore],
        worth: Worth<'_>,
    ) -> Result<(), String> {
        self.last = None;
        self.steps.check_guesses(from, end, tokens, scores, worth)
    }

    /// Makes room for `capacity` positions, keeping everything written so
    /// far. The steps captured over the old buffers are captured again, at
    /// their next use.
    pub(super) fn grow(&mut self, capacity: usize) {
        self.steps.ensure_capacity(capacity);
    }
}
