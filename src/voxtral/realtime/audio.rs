// SPDX-License-Identifier: GPL-3.0-only
//! 16 kHz samples to the log-mel spectrogram Voxtral Realtime reads.
//!
//! This is the Hugging Face `VoxtralRealtimeFeatureExtractor`, which differs
//! from the whisper.cpp algorithm [`crate::voxtral::audio`] keeps for Voxtral's
//! sake: frames are centred on their hop, the clip reflected at both ends to
//! make room; a bin's power is its own, not its mirror image's too; the last
//! frame is dropped; and the floor under the log is fixed by the checkpoint
//! rather than by the loudest frame. The clip is padded as mistral-common pads
//! it for an offline transcription: silence on the left, and enough on the
//! right for the text, which runs behind the audio, to catch up.

use std::f32::consts::PI;

use crate::voxtral::audio::{HOP_LENGTH, N_FFT, N_MELS, fft};
use crate::voxtral::realtime::config::Streaming;

/// The log-mel ceiling the checkpoint was trained with (`global_log_mel_max`
/// in its `processor_config.json`): the floor is eight below it.
pub const GLOBAL_LOG_MEL_MAX: f32 = 1.5;

/// `samples` with mistral-common's offline padding: `left_pad_tokens` of
/// silence before, and after, silence to a whole token plus
/// [`Streaming::right_pad_tokens`] more.
pub fn pad(samples: &[f32], streaming: &Streaming) -> Vec<f32> {
    let token = streaming.samples_per_token;
    let left = streaming.left_pad_tokens * token;
    let right = (token - samples.len() % token) % token + streaming.right_pad_tokens() * token;
    let mut padded = vec![0.0; left + samples.len() + right];
    padded[left..left + samples.len()].copy_from_slice(samples);
    padded
}

/// The log-mel spectrogram of `samples`: `(N_MELS, frames)`, row-major, one
/// frame per hop. `filters` is the mel filter bank, [`N_MELS`] rows of
/// `N_FFT / 2 + 1`.
pub fn log_mel_spectrogram(samples: &[f32], filters: &[f32]) -> Vec<f32> {
    let half = N_FFT / 2;
    assert!(
        samples.len() > half,
        "{} samples are too few to reflect",
        samples.len()
    );
    // `torch.stft(center=True)`: the clip reflected by half a window at both
    // ends, so frame `f` is centred on sample `f * hop`. Its last frame is
    // dropped, which leaves one frame a hop.
    let frames = samples.len() / HOP_LENGTH;
    let mut reflected = Vec::with_capacity(samples.len() + 2 * half);
    reflected.extend((1..=half).rev().map(|i| samples[i]));
    reflected.extend_from_slice(samples);
    reflected.extend((0..half).map(|i| samples[samples.len() - 2 - i]));

    // `torch.hann_window`, periodic.
    #[allow(clippy::cast_precision_loss)]
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - ((2.0 * PI * i as f32) / N_FFT as f32).cos()))
        .collect();

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(12);
    let per_thread = frames.div_ceil(threads).max(1);
    let runs: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..frames)
            .step_by(per_thread)
            .map(|start| {
                let (hann, reflected) = (&hann, &reflected);
                let end = (start + per_thread).min(frames);
                s.spawn(move || {
                    let mut out = Vec::with_capacity((end - start) * N_MELS);
                    for frame in start..end {
                        mel_frame(hann, reflected, filters, frame, &mut out);
                    }
                    (start, out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a mel thread panicked"))
            .collect()
    });

    let floor = GLOBAL_LOG_MEL_MAX - 8.0;
    let mut mel = vec![0.0f32; N_MELS * frames];
    for (start, run) in runs {
        for (offset, frame) in run.as_chunks::<N_MELS>().0.iter().enumerate() {
            for (m, &v) in frame.iter().enumerate() {
                mel[m * frames + start + offset] = (v.max(floor) + 4.0) / 4.0;
            }
        }
    }
    mel
}

/// The spectrogram of a stream, computed frame by frame as its samples
/// come: the frames [`log_mel_spectrogram`] makes of the stream padded as
/// [`pad`] pads a clip, each as soon as the samples it reads are in.
///
/// The stream starts with the left padding's silence, so the reflection at
/// its start reads zeros, as here; and [`Self::end`] adds the right
/// padding's, so the reflection at its end does too.
pub struct MelStream {
    samples: Vec<f32>,
    /// `(frames, N_MELS)`, row-major: a frame is appended as a row.
    frames: Vec<f32>,
    hann: Vec<f32>,
    ended: bool,
}

impl MelStream {
    /// A stream with nothing but its left padding yet.
    pub fn new(streaming: &Streaming) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let hann = (0..N_FFT)
            .map(|i| 0.5 * (1.0 - ((2.0 * PI * i as f32) / N_FFT as f32).cos()))
            .collect();
        Self {
            samples: vec![0.0; streaming.left_pad_tokens * streaming.samples_per_token],
            frames: Vec::new(),
            hann,
            ended: false,
        }
    }

    /// Appends `samples` and computes the frames they complete.
    pub fn push(&mut self, samples: &[f32], filters: &[f32]) {
        assert!(!self.ended, "samples pushed after the stream's end");
        self.samples.extend_from_slice(samples);
        self.compute(filters);
    }

    /// Ends the stream: the right padding, and every frame left.
    pub fn end(&mut self, streaming: &Streaming, filters: &[f32]) {
        if self.ended {
            return;
        }
        let token = streaming.samples_per_token;
        let right =
            (token - self.samples.len() % token) % token + streaming.right_pad_tokens() * token;
        self.samples.resize(self.samples.len() + right, 0.0);
        self.ended = true;
        self.compute(filters);
    }

    /// Whether [`Self::end`] has been called.
    pub fn ended(&self) -> bool {
        self.ended
    }

    /// The stream's samples so far, its padding included.
    pub fn samples(&self) -> usize {
        self.samples.len()
    }

    /// The frames computed so far.
    pub fn frames(&self) -> usize {
        self.frames.len() / N_MELS
    }

    /// Frames `start..start + len`, `(N_MELS, len)` row-major as the encoder
    /// reads them, zeros for those before the stream or not yet computed.
    pub fn window(&self, start: isize, len: usize) -> Vec<f32> {
        let frames = self.frames();
        let mut out = vec![0.0; N_MELS * len];
        for i in 0..len {
            let Some(f) = start
                .checked_add_unsigned(i)
                .and_then(|f| usize::try_from(f).ok())
                .filter(|&f| f < frames)
            else {
                continue;
            };
            for m in 0..N_MELS {
                out[m * len + i] = self.frames[f * N_MELS + m];
            }
        }
        out
    }

    fn compute(&mut self, filters: &[f32]) {
        let half = N_FFT / 2;
        let len = self.samples.len();
        // A frame reads the half window either side of its hop. The last
        // frame of an ended stream is dropped, as the whole clip's is.
        let total = if self.ended {
            len / HOP_LENGTH
        } else {
            (len + 1).saturating_sub(half).div_ceil(HOP_LENGTH)
        };
        let floor = GLOBAL_LOG_MEL_MAX - 8.0;
        let mut window = vec![0.0f32; N_FFT];
        let mut energies = Vec::with_capacity(N_MELS);
        for frame in self.frames()..total {
            for (i, x) in window.iter_mut().enumerate() {
                *x = (frame * HOP_LENGTH + i)
                    .checked_sub(half)
                    .and_then(|at| self.samples.get(at))
                    .copied()
                    .unwrap_or(0.0);
            }
            energies.clear();
            mel_frame(&self.hann, &window, filters, 0, &mut energies);
            self.frames
                .extend(energies.iter().map(|v| (v.max(floor) + 4.0) / 4.0));
        }
    }
}

/// Append the `N_MELS` log10 energies of frame `frame` of the reflected
/// clip to `out`.
fn mel_frame(hann: &[f32], reflected: &[f32], filters: &[f32], frame: usize, out: &mut Vec<f32>) {
    let bins = N_FFT / 2 + 1;
    let offset = frame * HOP_LENGTH;
    let windowed: Vec<f32> = hann
        .iter()
        .zip(&reflected[offset..offset + N_FFT])
        .map(|(w, x)| w * x)
        .collect();
    let spectrum = fft(&windowed);
    let power: Vec<f32> = (0..bins)
        .map(|k| spectrum[2 * k] * spectrum[2 * k] + spectrum[2 * k + 1] * spectrum[2 * k + 1])
        .collect();
    for m in 0..N_MELS {
        let row = &filters[m * bins..(m + 1) * bins];
        let energy: f32 = row.iter().zip(&power).map(|(w, p)| w * p).sum();
        out.push(energy.max(1e-10).log10());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxtral::audio::mel_filters;

    const STREAMING: Streaming = Streaming {
        samples_per_token: 1280,
        left_pad_tokens: 32,
        delay_tokens: 6,
    };

    /// Pushed in pieces of any size, a stream's spectrogram is the padded
    /// clip's, frame for frame: every frame is computed from the same
    /// samples, in the same order.
    #[allow(clippy::float_cmp)]
    #[test]
    fn a_streams_spectrogram_is_the_padded_clips() {
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..21_337)
            .map(|i| (i as f32 * 0.031).sin() * 0.5 + (i as f32 * 0.0007).cos() * 0.2)
            .collect();
        let filters = mel_filters();
        let whole = log_mel_spectrogram(&pad(&samples, &STREAMING), &filters);
        let frames = whole.len() / N_MELS;
        for piece in [1, 160, 1280, 4001] {
            let mut stream = MelStream::new(&STREAMING);
            let mut seen = 0;
            for samples in samples.chunks(piece) {
                stream.push(samples, &filters);
                // A frame, once computed, is final: none goes back.
                assert!(stream.frames() >= seen);
                seen = stream.frames();
            }
            stream.end(&STREAMING, &filters);
            assert_eq!(stream.frames(), frames, "pieces of {piece}");
            let ours = stream.window(0, frames);
            assert_eq!(ours, whole, "pieces of {piece}");
        }
    }

    /// Before the end, only the frames whose samples are all in are
    /// computed: those of the half window past the last sample wait.
    #[test]
    fn a_frame_waits_for_its_window() {
        let filters = mel_filters();
        let mut stream = MelStream::new(&STREAMING);
        let left = 32 * 1280;
        stream.push(&[], &filters);
        assert_eq!(stream.frames(), (left - 200) / HOP_LENGTH + 1);
        stream.push(&[0.0; 1280], &filters);
        // Frame f reads samples up to f * 160 + 199.
        assert_eq!(stream.frames(), (left + 1280 - 200) / HOP_LENGTH + 1);
    }

    // The samples are copied, not computed: they compare exactly.
    #[allow(clippy::float_cmp)]
    #[test]
    fn pads_to_whole_tokens_with_silence_on_both_sides() {
        let samples = vec![1.0; 1000];
        let padded = pad(&samples, &STREAMING);
        assert_eq!(padded.len(), (32 + 1 + 17) * 1280);
        assert!(padded[..32 * 1280].iter().all(|&s| s == 0.0));
        assert!(
            padded[32 * 1280..32 * 1280 + 1000]
                .iter()
                .all(|&s| s == 1.0)
        );
        assert!(padded[32 * 1280 + 1000..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_whole_token_is_not_padded_to_another() {
        let padded = pad(&[0.5; 2560], &STREAMING);
        assert_eq!(padded.len(), (32 + 2 + 17) * 1280);
    }

    #[test]
    fn one_frame_a_hop() {
        let samples = vec![0.0; 49 * 1280];
        let mel = log_mel_spectrogram(&samples, &mel_filters());
        assert_eq!(mel.len(), N_MELS * 49 * 8);
        // Silence sits on the floor: (1.5 - 8 + 4) / 4.
        assert!(mel.iter().all(|&v| (v - (-0.625)).abs() < 1e-6));
    }

    /// A pure tone puts its energy in the mel bands around its frequency,
    /// in every frame, edges included, since the ends are reflected.
    #[test]
    fn a_tone_lands_in_its_band() {
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / 16_000.0).sin())
            .collect();
        let mel = log_mel_spectrogram(&samples, &mel_filters());
        let frames = 100;
        assert_eq!(mel.len(), N_MELS * frames);
        for frame in [0, 50, 99] {
            let column: Vec<f32> = (0..N_MELS).map(|m| mel[m * frames + frame]).collect();
            let loudest = column
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            // 1 kHz is band 39 or so of Slaney's 128 up to 8 kHz.
            assert!((35..45).contains(&loudest), "frame {frame}: band {loudest}");
        }
    }
}
