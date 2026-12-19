// SPDX-License-Identifier: GPL-3.0-only
//! 16 kHz samples to the log-mel spectrogram the audio tower reads.
//!
//! Each frame is the whisper.cpp algorithm candle's Voxtral uses, ported
//! operation for operation — the same radix-2 FFT with a DFT under odd sizes,
//! the same order of accumulation — so that a frame is bit-for-bit candle's.
//! How it frames the audio differs from the Hugging Face feature extractor the
//! model was trained with; [`Framing`] picks either:
//!
//! - [`Framing::WhisperCpp`], the default: frames start at their hop rather
//!   than centred on it, and the power of every bin but the first and the
//!   Nyquist one counts its mirror image too, which doubles it;
//! - [`Framing::Centered`], `VOXTRAL_MEL=hf`: Hugging Face's, each frame
//!   centred on its hop over the clip reflected at both ends, and each bin's
//!   power its own.
//!
//! How the frames are cut into the encoder's 30-second chunks is the
//! [`Chunking`]:
//!
//! - [`Chunking::Fit`], `VOXTRAL_CHUNKING=fit`, the default, gives a clip of
//!   `n` whole chunks `n` chunks of [`CHUNK_FRAMES`] frames, as Hugging Face
//!   (whose encoder takes exactly 3000 frames), mistral-common, vLLM and
//!   llama.cpp do: one chunk, 375 audio tokens, for any clip up to 30
//!   seconds;
//! - [`Chunking::Padded`], `VOXTRAL_CHUNKING=padded`, keeps whisper.cpp's
//!   extra half chunk of silence, appended before framing: a clip of `n`
//!   whole chunks becomes `n + 1` chunks, the last half silence and half zero
//!   padding. These are the candle backend's features, bit for bit, which the
//!   layer-by-layer parity test needs, but every clip under 30 seconds costs
//!   the encoder and the prefill twice what it needs.
//!
//! The two give the same frames wherever both have one: the frames past the
//! clip's chunks only add silence, which the normalization's maximum never
//! comes from.
//!
//! Plain Rust on the host: a few milliseconds a clip, next to a model that
//! takes hundreds.

use std::f32::consts::PI;

pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
/// Samples in the 30-second chunks the model reads audio in.
pub const CHUNK_SAMPLES: usize = 480_000;
/// Mel frames per chunk.
pub const CHUNK_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;
/// The frames whisper.cpp pads the spectrogram with and rounds it up to:
/// half a chunk.
const PAD_FRAMES: usize = CHUNK_FRAMES / 2;

/// Where each frame of the spectrogram sits and what its power counts (see
/// the module notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// whisper.cpp's, as candle computes it.
    WhisperCpp,
    /// Hugging Face's `WhisperFeatureExtractor`'s.
    Centered,
}

impl Framing {
    /// What `VOXTRAL_MEL` says, `whisper.cpp` or `hf`; [`Self::WhisperCpp`]
    /// when it is unset or says neither. Read once.
    pub fn get() -> Self {
        static FRAMING: std::sync::OnceLock<Framing> = std::sync::OnceLock::new();
        *FRAMING.get_or_init(
            || match std::env::var("VOXTRAL_MEL").as_deref().map(str::trim) {
                Ok("hf") => Self::Centered,
                Ok("" | "whisper.cpp") | Err(_) => Self::WhisperCpp,
                Ok(other) => {
                    log::warn!("VOXTRAL_MEL={other:?} names no framing; using whisper.cpp");
                    Self::WhisperCpp
                }
            },
        )
    }
}

/// How the spectrogram is cut into the encoder's chunks (see the module
/// notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chunking {
    /// The whole 30-second chunks that fit the clip, as upstream gives them.
    Fit,
    /// whisper.cpp's extra half chunk: the old candle backend's features.
    Padded,
}

impl Chunking {
    /// What `VOXTRAL_CHUNKING` says, `fit` or `padded` (`candle` too, its
    /// old name); [`Self::Fit`] when it is unset or says none of these. Read
    /// once.
    pub fn get() -> Self {
        static CHUNKING: std::sync::OnceLock<Chunking> = std::sync::OnceLock::new();
        *CHUNKING.get_or_init(|| {
            match std::env::var("VOXTRAL_CHUNKING").as_deref().map(str::trim) {
                Ok("padded" | "candle") => Self::Padded,
                Ok("" | "fit") | Err(_) => Self::Fit,
                Ok(other) => {
                    log::warn!("VOXTRAL_CHUNKING={other:?} names no chunking; using fit");
                    Self::Fit
                }
            }
        })
    }

    /// The frames of `samples` samples: the whole chunks that hold them, at
    /// least one, or with [`Self::Padded`] the sample count over the hop,
    /// rounded up to a half chunk, plus one more half chunk.
    fn frames(self, samples: usize) -> usize {
        match self {
            Self::Fit => samples.div_ceil(HOP_LENGTH).div_ceil(CHUNK_FRAMES).max(1) * CHUNK_FRAMES,
            Self::Padded => (samples / HOP_LENGTH).div_ceil(PAD_FRAMES) * PAD_FRAMES + PAD_FRAMES,
        }
    }
}

/// The mel filter bank, `N_MELS` rows of `N_FFT / 2 + 1` weights, as
/// little-endian f32.
const MEL_FILTERS: &[u8] = include_bytes!("../data/melfilters128.bytes");

/// Decode the embedded mel filter bank.
pub fn mel_filters() -> Vec<f32> {
    MEL_FILTERS
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Pad `audio` up to a whole multiple of `chunk` samples, zero-filling the
/// tail. Input already aligned to `chunk` (including empty input) is returned
/// as-is.
pub fn pad_to_chunk(audio: &[f32], chunk: usize) -> Vec<f32> {
    let mut padded = audio.to_vec();
    padded.resize(audio.len().div_ceil(chunk) * chunk, 0.0);
    padded
}

/// The spectrogram of a clip, cut into the chunks the encoder reads:
/// `(chunks, N_MELS, CHUNK_FRAMES)`, row-major.
#[derive(Debug, Clone)]
pub struct Features {
    pub data: Vec<f32>,
    pub chunks: usize,
}

/// The features of `samples`, which should already be padded to whole chunks
/// (see [`pad_to_chunk`]), framed as `VOXTRAL_MEL` says ([`Framing::get`])
/// and cut as `VOXTRAL_CHUNKING` says ([`Chunking::get`]).
pub fn extract_features(samples: &[f32], filters: &[f32]) -> Features {
    extract_features_with(samples, filters, Chunking::get(), Framing::get())
}

/// [`extract_features`], framed as `framing` says and cut as `chunking` says.
pub fn extract_features_with(
    samples: &[f32],
    filters: &[f32],
    chunking: Chunking,
    framing: Framing,
) -> Features {
    let mel = log_mel_spectrogram(samples, filters, chunking, framing);
    let frames = mel.len() / N_MELS;
    let chunks = frames.div_ceil(CHUNK_FRAMES);
    // `(N_MELS, frames)` zero-padded to whole chunks, reshaped to
    // `(N_MELS, chunks, CHUNK_FRAMES)` and transposed to put the chunks first.
    let mut data = vec![0.0; chunks * N_MELS * CHUNK_FRAMES];
    for chunk in 0..chunks {
        let start = chunk * CHUNK_FRAMES;
        let len = CHUNK_FRAMES.min(frames - start);
        for m in 0..N_MELS {
            let from = &mel[m * frames + start..m * frames + start + len];
            let to = (chunk * N_MELS + m) * CHUNK_FRAMES;
            data[to..to + len].copy_from_slice(from);
        }
    }
    Features { data, chunks }
}

/// The log-mel spectrogram: `(N_MELS, frames)`, row-major, where `frames`
/// is as many as `chunking` gives the clip (see [`Chunking`]), each framed as
/// `framing` says. The samples are zero-padded to the frames' hops; a
/// whisper.cpp frame that runs past them reads zeros there, and a centred
/// one reads them reflected at both ends.
pub fn log_mel_spectrogram(
    samples: &[f32],
    filters: &[f32],
    chunking: Chunking,
    framing: Framing,
) -> Vec<f32> {
    let n_len = chunking.frames(samples.len());
    let mut padded = samples.to_vec();
    padded.resize(n_len * HOP_LENGTH, 0.0);
    let mirror = framing == Framing::WhisperCpp;
    if framing == Framing::Centered && !padded.is_empty() {
        // numpy's `reflect`, as `torch.stft(center=True)` pads: the edge
        // sample itself is not repeated. Frame `i` then starts at `i` hops
        // into the padded samples, centred on hop `i` of the clip.
        let half = N_FFT / 2;
        let len = padded.len();
        let mut centred = Vec::with_capacity(len + 2 * half);
        centred.extend((1..=half).rev().map(|i| padded[i.min(len - 1)]));
        centred.extend_from_slice(&padded);
        centred.extend(
            (len.saturating_sub(half + 1)..len - 1)
                .rev()
                .map(|i| padded[i]),
        );
        padded = centred;
    }

    #[allow(clippy::cast_precision_loss)]
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - ((2.0 * PI * i as f32) / N_FFT as f32).cos()))
        .collect();

    // Each frame is independent of the others, so they are split across
    // threads in contiguous runs and scattered into place afterwards. Which
    // thread computes a frame does not change a bit of it.
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(12);
    let per_thread = n_len.div_ceil(threads);
    let runs: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n_len)
            .step_by(per_thread)
            .map(|start| {
                let (hann, samples) = (&hann, &padded);
                let end = (start + per_thread).min(n_len);
                s.spawn(move || {
                    let mut out = Vec::with_capacity((end - start) * N_MELS);
                    for frame in start..end {
                        mel_frame(hann, samples, filters, frame, mirror, &mut out);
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

    let mut mel = vec![0.0f32; N_MELS * n_len];
    for (start, run) in runs {
        for (offset, frame) in run.as_chunks::<N_MELS>().0.iter().enumerate() {
            for (m, &v) in frame.iter().enumerate() {
                mel[m * n_len + start + offset] = v;
            }
        }
    }

    let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for m in &mut mel {
        *m = m.max(floor) / 4.0 + 1.0;
    }
    mel
}

/// Append the `N_MELS` log10 energies of frame `frame` to `out`, each bin's
/// power counting its mirror image too where `mirror` says (whisper.cpp).
fn mel_frame(
    hann: &[f32],
    samples: &[f32],
    filters: &[f32],
    frame: usize,
    mirror: bool,
    out: &mut Vec<f32>,
) {
    let n_fft = 1 + N_FFT / 2;
    let offset = frame * HOP_LENGTH;
    let available = samples.len() - offset;
    let mut windowed = vec![0.0f32; N_FFT];
    for j in 0..N_FFT.min(available) {
        windowed[j] = hann[j] * samples[offset + j];
    }

    let mut power = fft(&windowed);
    for j in 0..N_FFT {
        power[j] = power[2 * j] * power[2 * j] + power[2 * j + 1] * power[2 * j + 1];
    }
    if mirror {
        for j in 1..N_FFT / 2 {
            let image = power[N_FFT - j];
            power[j] += image;
        }
    }

    for m in 0..N_MELS {
        let row = &filters[m * n_fft..(m + 1) * n_fft];
        let mut sum = 0.0f32;
        let mut k = 0;
        // Unrolled by four, as whisper.cpp does: the grouping is part of the
        // result, since float addition does not reassociate.
        while k < n_fft.saturating_sub(3) {
            sum += power[k] * row[k]
                + power[k + 1] * row[k + 1]
                + power[k + 2] * row[k + 2]
                + power[k + 3] * row[k + 3];
            k += 4;
        }
        while k < n_fft {
            sum += power[k] * row[k];
            k += 1;
        }
        out.push(sum.max(1e-10).log10());
    }
}

/// Recursive radix-2 FFT, falling back to a DFT on odd sizes. Returns
/// interleaved `re, im` pairs.
pub(crate) fn fft(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    if n == 1 {
        return vec![input[0], 0.0];
    }
    if n % 2 == 1 {
        return dft(input);
    }
    let even: Vec<f32> = input.iter().step_by(2).copied().collect();
    let odd: Vec<f32> = input.iter().skip(1).step_by(2).copied().collect();
    let even = fft(&even);
    let odd = fft(&odd);

    let mut out = vec![0.0; n * 2];
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f32;
    for k in 0..n / 2 {
        #[allow(clippy::cast_precision_loss)]
        let theta = (PI + PI) * k as f32 / n_f;
        let re = theta.cos();
        let im = -theta.sin();
        let (re_odd, im_odd) = (odd[2 * k], odd[2 * k + 1]);
        out[2 * k] = even[2 * k] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even[2 * k + 1] + re * im_odd + im * re_odd;
        out[2 * (k + n / 2)] = even[2 * k] - re * re_odd + im * im_odd;
        out[2 * (k + n / 2) + 1] = even[2 * k + 1] - re * im_odd - im * re_odd;
    }
    out
}

/// The naive DFT. Returns interleaved `re, im` pairs.
fn dft(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f32;
    let mut out = Vec::with_capacity(2 * n);
    for k in 0..n {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (j, &x) in input.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let angle = (PI + PI) * k as f32 * j as f32 / n_f;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        out.push(re);
        out.push(im);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6)
    }

    /// The case candle's own tests pin, in f32.
    #[test]
    fn fft_of_an_impulse() {
        let out = fft(&[0.0, 1.0, 0.0, 0.0]);
        assert!(
            close(&out, &[1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0]),
            "{out:?}"
        );
    }

    #[test]
    fn fft_agrees_with_the_dft_it_falls_back_to() {
        #[allow(clippy::cast_precision_loss)]
        let input: Vec<f32> = (0..N_FFT).map(|i| (i as f32 * 0.37).sin()).collect();
        let (fast, slow) = (fft(&input), dft(&input));
        let worst = fast
            .iter()
            .zip(&slow)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-2, "fft and dft differ by up to {worst}");
    }

    #[test]
    fn mel_filters_decode_to_expected_count() {
        assert_eq!(
            MEL_FILTERS.len() % 4,
            0,
            "embedded mel blob must be f32-aligned"
        );
        let f = mel_filters();
        assert_eq!(f.len(), N_MELS * (N_FFT / 2 + 1));
        assert!(f.iter().all(|x| x.is_finite()));
    }

    /// A chunk of audio comes out as one chunk of features, `CHUNK_FRAMES`
    /// frames, as the upstream implementations give it.
    #[test]
    fn one_chunk_of_audio_is_one_chunk_of_features() {
        let samples = vec![0.0; CHUNK_SAMPLES];
        let mel = log_mel_spectrogram(&samples, &mel_filters(), Chunking::Fit, Framing::WhisperCpp);
        assert_eq!(mel.len(), N_MELS * CHUNK_FRAMES);
        let features =
            extract_features_with(&samples, &mel_filters(), Chunking::Fit, Framing::WhisperCpp);
        assert_eq!(features.chunks, 1);
        assert_eq!(features.data.len(), N_MELS * CHUNK_FRAMES);
    }

    /// Longer audio is cut into whole 30-second chunks, and the features of
    /// a clip a little past a chunk's length still take all of it.
    #[test]
    fn longer_audio_is_whole_chunks() {
        let filters = mel_filters();
        let two = extract_features_with(
            &vec![0.0; 2 * CHUNK_SAMPLES],
            &filters,
            Chunking::Fit,
            Framing::WhisperCpp,
        );
        assert_eq!(two.chunks, 2);
        let past = log_mel_spectrogram(
            &vec![0.0; CHUNK_SAMPLES + 1],
            &filters,
            Chunking::Fit,
            Framing::WhisperCpp,
        );
        assert_eq!(past.len(), N_MELS * 2 * CHUNK_FRAMES);
        let none = extract_features_with(&[], &filters, Chunking::Fit, Framing::WhisperCpp);
        assert_eq!(
            none.chunks, 1,
            "empty audio still makes a chunk the encoder can take"
        );
    }

    /// With `Chunking::Padded` a chunk of audio comes out as two chunks of
    /// features: whisper.cpp's extra half chunk tips the frame count past a
    /// single chunk.
    #[test]
    fn padded_chunking_makes_one_chunk_of_audio_two() {
        let samples = vec![0.0; CHUNK_SAMPLES];
        let mel = log_mel_spectrogram(
            &samples,
            &mel_filters(),
            Chunking::Padded,
            Framing::WhisperCpp,
        );
        assert_eq!(mel.len(), N_MELS * (CHUNK_FRAMES + PAD_FRAMES));
        let features = extract_features_with(
            &samples,
            &mel_filters(),
            Chunking::Padded,
            Framing::WhisperCpp,
        );
        assert_eq!(features.chunks, 2);
        assert_eq!(features.data.len(), 2 * N_MELS * CHUNK_FRAMES);
    }

    /// The two chunkings agree bit for bit on the first chunk: the frames
    /// past it are silence and zeros, which neither the frames in it nor
    /// the normalization's maximum read.
    #[test]
    fn fit_chunking_matches_the_padded_first_chunk() {
        #[allow(clippy::cast_precision_loss)]
        let clip: Vec<f32> = (0..CHUNK_SAMPLES / 3)
            .map(|i| (i as f32 * 0.013).sin() * 0.3)
            .collect();
        let samples = pad_to_chunk(&clip, CHUNK_SAMPLES);
        let filters = mel_filters();
        let fit = extract_features_with(&samples, &filters, Chunking::Fit, Framing::WhisperCpp);
        let padded =
            extract_features_with(&samples, &filters, Chunking::Padded, Framing::WhisperCpp);
        assert_eq!((fit.chunks, padded.chunks), (1, 2));
        let first = &padded.data[..N_MELS * CHUNK_FRAMES];
        assert!(
            fit.data
                .iter()
                .zip(first)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    /// With `Chunking::Padded`, past the spectrogram's frames the second
    /// chunk is zeros, not silence: the reshape pads with zeros, where
    /// silence normalizes to the floor.
    #[test]
    fn the_padded_chunk_padding_is_zeros() {
        let samples: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| if i % 50 < 25 { 0.1 } else { -0.1 })
            .collect();
        let features = extract_features_with(
            &samples,
            &mel_filters(),
            Chunking::Padded,
            Framing::WhisperCpp,
        );
        let second = &features.data[N_MELS * CHUNK_FRAMES..];
        for m in 0..N_MELS {
            let row = &second[m * CHUNK_FRAMES..(m + 1) * CHUNK_FRAMES];
            assert!(row[PAD_FRAMES..].iter().all(|&v| v == 0.0));
            assert!(row[..PAD_FRAMES].iter().all(|&v| v != 0.0));
        }
    }

    /// The layout is chunk-major: the first chunk's rows are the spectrogram's
    /// first `CHUNK_FRAMES` columns.
    #[test]
    fn features_are_the_spectrogram_cut_into_chunks() {
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..2 * CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let filters = mel_filters();
        for chunking in [Chunking::Fit, Chunking::Padded] {
            let mel = log_mel_spectrogram(&samples, &filters, chunking, Framing::WhisperCpp);
            let frames = mel.len() / N_MELS;
            let features = extract_features_with(&samples, &filters, chunking, Framing::WhisperCpp);
            for m in [0, 17, N_MELS - 1] {
                for t in [0, 1, CHUNK_FRAMES - 1] {
                    assert_eq!(
                        features.data[m * CHUNK_FRAMES + t].to_bits(),
                        mel[m * frames + t].to_bits()
                    );
                }
                let t = 5;
                assert_eq!(
                    features.data[(N_MELS + m) * CHUNK_FRAMES + t].to_bits(),
                    mel[m * frames + CHUNK_FRAMES + t].to_bits()
                );
            }
        }
    }

    /// Centred frames, as Hugging Face's extractor makes them: frame `i` is
    /// the window over samples `160 i − 200 .. 160 i + 200`, the clip
    /// reflected at the start, and each bin's power its own. Checked against
    /// a plain DFT of that window.
    #[test]
    fn centred_frames_are_hugging_faces() {
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.021).sin() * 0.2 + (i as f32 * 0.0007).cos() * 0.05)
            .collect();
        let filters = mel_filters();
        let mel = log_mel_spectrogram(&samples, &filters, Chunking::Fit, Framing::Centered);
        assert_eq!(mel.len(), N_MELS * CHUNK_FRAMES);
        let frames = CHUNK_FRAMES;
        // The un-normalized log10 mel energies of frame `i`, the slow way.
        let reference = |i: usize| -> Vec<f64> {
            let window: Vec<f64> = (0..N_FFT)
                .map(|j| {
                    #[allow(clippy::cast_possible_wrap)]
                    let t = (i * HOP_LENGTH + j) as isize - (N_FFT / 2) as isize;
                    // Reflected at both ends, the edge sample not repeated.
                    let t = t.unsigned_abs();
                    let t = if t < samples.len() {
                        t
                    } else {
                        2 * (samples.len() - 1) - t
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let hann =
                        0.5 * (1.0 - (2.0 * std::f64::consts::PI * j as f64 / N_FFT as f64).cos());
                    hann * f64::from(samples[t])
                })
                .collect();
            let power: Vec<f64> = (0..=N_FFT / 2)
                .map(|k| {
                    let (mut re, mut im) = (0.0f64, 0.0f64);
                    for (j, x) in window.iter().enumerate() {
                        #[allow(clippy::cast_precision_loss)]
                        let a = 2.0 * std::f64::consts::PI * (k * j) as f64 / N_FFT as f64;
                        re += x * a.cos();
                        im -= x * a.sin();
                    }
                    re * re + im * im
                })
                .collect();
            (0..N_MELS)
                .map(|m| {
                    let row = &filters[m * (N_FFT / 2 + 1)..(m + 1) * (N_FFT / 2 + 1)];
                    let e: f64 = row.iter().zip(&power).map(|(w, p)| f64::from(*w) * p).sum();
                    e.max(1e-10).log10()
                })
                .collect()
        };
        // The largest energy, un-normalized: bins within five decades of it
        // are compared, far above the floor and the f32 FFT's noise.
        let max = f64::from(mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 1.0) * 4.0;
        let mut compared = 0;
        for i in [0, 1, 2, 1500, CHUNK_FRAMES - 1] {
            let want = reference(i);
            for (m, &want) in want.iter().enumerate() {
                if want < max - 5.0 {
                    continue;
                }
                let got = f64::from(mel[m * frames + i] - 1.0) * 4.0;
                assert!(
                    (got - want).abs() < 2e-3,
                    "frame {i} mel {m}: {got} vs {want}"
                );
                compared += 1;
            }
        }
        assert!(compared > 50, "only {compared} bins compared");
    }

    #[test]
    fn pad_to_chunk_leaves_exact_multiples_unchanged() {
        let a = vec![0.5f32; 8];
        assert_eq!(pad_to_chunk(&a, 4), a);
    }

    #[test]
    fn pad_to_chunk_rounds_up_and_zero_fills() {
        let p = pad_to_chunk(&[1.0f32; 5], 4);
        assert_eq!(p.len(), 8);
        assert_eq!(&p[..5], &[1.0; 5]);
        assert_eq!(&p[5..], &[0.0; 3]);
    }

    #[test]
    fn pad_to_chunk_pads_sub_chunk_input_to_one_chunk() {
        assert_eq!(pad_to_chunk(&[1.0f32], 4).len(), 4);
    }

    #[test]
    fn pad_to_chunk_empty_stays_empty() {
        // 0 is a multiple of any chunk, so empty input yields ZERO chunks. The
        // transcribe handler rejects empty audio (400 invalid_audio) before it
        // can reach here; this pins the helper's own behavior at the boundary.
        assert_eq!(pad_to_chunk(&[], 4), Vec::<f32>::new());
    }
}
