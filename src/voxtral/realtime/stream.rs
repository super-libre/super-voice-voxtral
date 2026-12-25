// SPDX-License-Identifier: GPL-3.0-only
//! A transcription of audio as it comes, which is what Voxtral Realtime was
//! made for: each token is written as soon as the audio it is for is in, a
//! fixed delay behind.
//!
//! The stream is padded as an offline transcription's clip is, silence on
//! the left from the start and on the right at [`Stream::end`], so it makes
//! the tokens [`VoxtralRealtime::generate`] makes of the whole clip.
//!
//! - The spectrogram grows a frame at a time ([`MelStream`]).
//! - The audio tower encodes a chunk of [`CHUNK_FRAMES`] frames at a time
//!   against a cache of the window before it
//!   ([`AudioEncoder::forward_chunk`]). A chunk whose spectrogram is still
//!   coming is encoded again as it does, its frames final as far as their
//!   input is in, and is taken into the cache once it is whole. A chunk is
//!   the same shape however much of it is in, so its kernels are compiled
//!   once.
//! - The decoder runs its prompt once its audio is in, then one captured
//!   step for each audio token the tower finishes ([`decoder`]).
//!
//! [`AudioEncoder::forward_chunk`]: crate::voxtral::realtime::encoder::AudioEncoder::forward_chunk
//! [`decoder`]: crate::voxtral::realtime::decoder

use burn::prelude::*;

use crate::voxtral::audio::N_MELS;
use crate::voxtral::decode::{Scoring, TokenScore, Worth};
use crate::voxtral::realtime::audio::MelStream;
use crate::voxtral::realtime::config::Streaming;
use crate::voxtral::realtime::decoder::Decoder;
use crate::voxtral::realtime::encoder::EncoderCache;
use crate::voxtral::realtime::{VoxtralRealtime, time_embedding};
use crate::voxtral::transformer::TransformerState;

/// Encoder frames a chunk holds: eight tokens, 640 ms of audio.
pub const CHUNK_FRAMES: usize = 32;

/// The positions a stream's decoder holds at first, about 80 s of audio. It
/// doubles when a stream outgrows it.
const FIRST_CAPACITY: usize = 1024;

/// A transcription in progress over a stream of 16 kHz samples.
pub struct Stream<'m> {
    model: &'m VoxtralRealtime,
    streaming: Streaming,
    prompt: Vec<u32>,
    mel: MelStream,
    cache: EncoderCache,
    /// The first frame of the chunk being encoded.
    chunk: usize,
    /// The encoder frames whose audio tokens are written, final.
    encoded: usize,
    decoder: Decoder,
    prefilled: bool,
    /// The position the next decoding step is at.
    next: usize,
}

impl VoxtralRealtime {
    /// A stream decoded with `prompt`, padded as `streaming` says, keeping
    /// what `scoring` asks of every token, for [`Stream::scored_tokens`].
    pub fn stream_scored(
        &self,
        prompt: &[u32],
        streaming: &Streaming,
        scoring: Scoring,
    ) -> Stream<'_> {
        self.stream_holding(prompt, streaming, FIRST_CAPACITY, scoring)
    }

    /// [`Self::stream_scored`], its decoder holding `capacity` positions at first.
    fn stream_holding(
        &self,
        prompt: &[u32],
        streaming: &Streaming,
        capacity: usize,
        scoring: Scoring,
    ) -> Stream<'_> {
        let text = &self.config.text_config;
        let lm = &self.model.language_model;
        let mut state = TransformerState::new(text, capacity, self.dtype, &self.device);
        let t_cond = time_embedding(
            streaming.delay_tokens,
            text.hidden_size,
            self.dtype,
            &self.device,
        );
        lm.model.transformer.condition(&t_cond, &mut state);
        let audio = Tensor::zeros([capacity, text.hidden_size], (&self.device, self.dtype));
        Stream {
            model: self,
            streaming: *streaming,
            prompt: prompt.to_vec(),
            mel: MelStream::new(streaming),
            cache: self.model.audio_tower.cache(self.dtype, &self.device),
            chunk: 0,
            encoded: 0,
            decoder: Decoder::new(lm, state, audio, scoring, &self.device),
            prefilled: false,
            next: 0,
        }
    }
}

impl Stream<'_> {
    /// Takes `samples` in and writes every token the audio so far allows.
    pub fn push(&mut self, samples: &[f32], filters: &[f32]) -> Result<(), String> {
        self.mel.push(samples, filters);
        self.advance()
    }

    /// Ends the stream and writes the tokens left, returning them all.
    pub fn end(&mut self, filters: &[f32]) -> Result<Vec<u32>, String> {
        self.mel.end(&self.streaming, filters);
        self.advance()?;
        self.tokens()
    }

    /// [`Self::tokens`], with their scores as the stream keeps them.
    pub fn scored_tokens(&self) -> Result<(Vec<u32>, Vec<TokenScore>), String> {
        if !self.prefilled {
            return Ok((Vec::new(), Vec::new()));
        }
        let first = self.prompt.len() - 1;
        self.decoder.read_scored(first, self.next - first)
    }

    /// Checks the guesses at `tokens`, as [`Self::scored_tokens`] gave them
    /// with their `scores`, that `worth` picks, each at a position a step
    /// ran at; see [`crate::voxtral::decode::StepDecoder::check_guesses`].
    /// The stream writes no token after.
    pub fn check_guesses(
        &mut self,
        tokens: &[u32],
        scores: &mut [TokenScore],
        worth: Worth<'_>,
    ) -> Result<(), String> {
        if !self.prefilled {
            return Ok(());
        }
        let first = self.prompt.len() - 1;
        self.decoder
            .check_guesses(first, self.next, tokens, scores, worth)
    }

    /// The tokens written so far, up to the end-of-sequence token.
    pub fn tokens(&self) -> Result<Vec<u32>, String> {
        if !self.prefilled {
            return Ok(Vec::new());
        }
        let first = self.prompt.len() - 1;
        self.decoder.read(first, self.next - first)
    }

    fn advance(&mut self) -> Result<(), String> {
        let model = self.model;
        let config = &model.config;
        let fold = config.downsample_factor;
        // An encoder frame reads two spectrogram frames, its own and the one
        // before, and the ones before those.
        let ready = self.mel.frames() / 2;
        while ready > self.encoded {
            let start = self.chunk;
            self.make_room((start + CHUNK_FRAMES) / fold);
            let len = 2 * CHUNK_FRAMES + 3;
            let first = isize::try_from(2 * start).map_err(|_| "a frame past isize")? - 3;
            let window = self.mel.window(first, len);
            let features =
                Tensor::<3>::from_data(TensorData::new(window, [1, N_MELS, len]), &model.device)
                    .cast(model.dtype);
            let tower = &model.model.audio_tower;
            let chunk = tower.forward_chunk(features, start, &self.cache);
            let audio = model
                .model
                .multi_modal_projector
                .forward(chunk.frames.clone().unsqueeze());
            self.decoder.write_audio(start / fold, audio);
            self.encoded = ready.min(start + CHUNK_FRAMES);
            if ready < start + CHUNK_FRAMES {
                break;
            }
            tower.commit(&mut self.cache, chunk);
            self.chunk += CHUNK_FRAMES;
        }

        let tokens = self.encoded / fold;
        let prompt_len = self.prompt.len();
        if !self.prefilled && tokens >= prompt_len {
            let logits = self.decoder.prefill(&self.prompt);
            self.decoder.start(&logits, prompt_len - 1);
            self.prefilled = true;
            self.next = prompt_len;
        }
        if !self.prefilled {
            return Ok(());
        }
        // A step reads its own position's audio. Once the stream has ended,
        // the steps stop a position short of its end, as the whole clip's do.
        let end = if self.mel.ended() {
            (self.mel.samples() / self.streaming.samples_per_token - 1).min(tokens)
        } else {
            tokens
        };
        while self.next < end {
            self.make_room(self.next + 1);
            self.decoder.step(self.next);
            self.next += 1;
        }
        Ok(())
    }

    /// Grows the decoder until it holds `positions`, its last, the captures'
    /// scratch, besides.
    fn make_room(&mut self, positions: usize) {
        let mut capacity = self.decoder.capacity();
        if positions < capacity {
            return;
        }
        while positions >= capacity {
            capacity *= 2;
        }
        self.decoder.grow(capacity);
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use burn::tensor::DType;

    use crate::inference::{realtime_prompt, select_device};
    use crate::voxtral::audio::mel_filters;
    use crate::voxtral::model::Taps;
    use crate::voxtral::realtime::VoxtralRealtime;
    use crate::voxtral::realtime::audio::{log_mel_spectrogram, pad};
    use crate::voxtral::realtime::config::{RealtimeConfig, Streaming};

    /// The samples of a 16 kHz mono 16-bit WAV file.
    fn read_wav(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("reading the WAV file");
        let mut at = 12;
        while at + 8 <= bytes.len() {
            let id = &bytes[at..at + 4];
            let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
            if id == b"data" {
                return bytes[at + 8..at + 8 + len]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&s| f32::from(i16::from_le_bytes(s)) / 32768.0)
                    .collect();
            }
            at += 8 + len + len % 2;
        }
        panic!("no data chunk in {}", path.display());
    }

    /// Streamed in pieces of any size, with a decoder that has to grow
    /// twice on the way, a clip gives the tokens the whole clip does.
    /// Needs the checkpoint: `SUPER_VOICE_BACKEND_DIR` holding
    /// `models/voxtral-mini-4b-realtime-2602`, or
    /// `SUPER_VOICE_PARITY_MODEL_DIR` naming it. `SUPER_VOICE_STREAM_AUDIO`
    /// picks the clip, `tests/data/jfk.wav` by default.
    #[test]
    fn a_stream_gives_the_whole_clips_tokens() {
        let Some(dir) = std::env::var_os("SUPER_VOICE_PARITY_MODEL_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("SUPER_VOICE_BACKEND_DIR")
                    .map(|d| Path::new(&d).join("models/voxtral-mini-4b-realtime-2602"))
            })
        else {
            return;
        };
        let clip = std::env::var_os("SUPER_VOICE_STREAM_AUDIO")
            .map_or_else(|| PathBuf::from("tests/data/jfk.wav"), PathBuf::from);
        let samples = read_wav(&clip);
        let config = RealtimeConfig::from_json(
            &std::fs::read_to_string(dir.join("config.json")).expect("config.json"),
        )
        .expect("parsing config.json");
        let tekken = std::fs::read_to_string(dir.join("tekken.json")).expect("tekken.json");
        let streaming = Streaming::from_tekken_json(&tekken).expect("parsing tekken.json");
        let tokenizer = tekken::Tekkenizer::from_file(dir.join("tekken.json")).expect("tekken");
        let prompt = realtime_prompt(&tokenizer, &streaming).expect("the prompt");
        let (device, _) = select_device(None);
        let read = std::sync::Arc::default();
        // The GGUF files, where the directory has them, or the checkpoint.
        let mut weights: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("the model directory")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        weights.sort();
        if weights.is_empty() {
            weights.push(dir.join("model.safetensors"));
        }
        let model = VoxtralRealtime::load(
            &config,
            &weights,
            DType::F16,
            &device,
            &read,
            crate::voxtral::Precision::from_env().expect("VOXTRAL_WEIGHTS"),
            None,
        )
        .expect("loading the weights");
        let filters = mel_filters();

        let padded = pad(&samples, &streaming);
        let mel = log_mel_spectrogram(&padded, &filters);
        let audio = model
            .encode_audio(&mel, &mut Taps::off())
            .expect("encoding");
        let whole = model
            .generate(
                &prompt,
                &audio,
                streaming.delay_tokens,
                None,
                None,
                &mut Taps::off(),
            )
            .expect("decoding the whole clip");
        let text = |tokens: &[u32]| {
            tokenizer
                .decode(tokens, tekken::SpecialTokenPolicy::Ignore)
                .expect("decoding")
        };
        eprintln!("whole clip: {} tokens, {:?}", whole.len(), text(&whole));

        for piece in [1280, 333, 4000] {
            let started = std::time::Instant::now();
            let mut stream = model.stream_holding(
                &prompt,
                &streaming,
                64,
                crate::voxtral::decode::Scoring::Off,
            );
            let mut previews = 0;
            for samples in samples.chunks(piece) {
                stream.push(samples, &filters).expect("pushing");
                if !stream.tokens().expect("reading").is_empty() {
                    previews += 1;
                }
            }
            let streamed = stream.end(&filters).expect("ending");
            eprintln!(
                "in pieces of {piece}: {} tokens in {:.1?}, {previews} pushes with tokens, {:?}",
                streamed.len(),
                started.elapsed(),
                text(&streamed)
            );
            assert_eq!(streamed, whole, "pieces of {piece}");
        }
    }
}
