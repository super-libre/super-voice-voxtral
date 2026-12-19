// SPDX-License-Identifier: GPL-3.0-only
//! Layer-by-layer comparison with the Hugging Face Voxtral Realtime, the
//! reference this port is held to.
//!
//! `parity/voxtral_realtime_reference.py` dumps every layer of `transformers`'
//! model over one clip; this runs the port over the same inputs and compares
//! each against it. Gated, since it needs the weights and the dump:
//!
//! ```sh
//! just parity-realtime              # dumps with transformers, then runs this
//! SUPER_VOICE_PARITY_REALTIME_REF=<dump.safetensors> SUPER_VOICE_BACKEND_DIR=<dir> \
//!   cargo test --release realtime::parity -- --nocapture
//! ```
//!
//! `SUPER_VOICE_PARITY_DTYPE` picks the port's dtype, `f16` by default, the
//! one the backend runs in. What is held is that the padding, the prompt and
//! the spectrogram match the reference's, that the greedy tokens and the
//! transcript do, and in f16 and f32 that no tap drifts past 5% relative
//! error, five times the worst measured.
//!
//! The spectrogram is compared on its own first; the model is then fed the
//! reference's, so the comparison starts from identical input. Each layer
//! reads the port's own output of the layer before. The decoding steps are
//! teacher-forced with the reference's tokens, so every step's logits are
//! compared even past a near-tie. A second run decodes as a transcription
//! does, through the captured step, and its tokens are held to the
//! reference's too.

use std::path::{Path, PathBuf};

use burn::tensor::DType;
use safetensors::SafeTensors;

use crate::inference::select_device;
use crate::voxtral::audio::mel_filters;
use crate::voxtral::model::Taps;
use crate::voxtral::parity::{diff, f32s, u32s};
use crate::voxtral::realtime::config::{RealtimeConfig, Streaming};
use crate::voxtral::realtime::{VoxtralRealtime, audio};

fn model_dir() -> Option<PathBuf> {
    std::env::var_os("SUPER_VOICE_PARITY_MODEL_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("SUPER_VOICE_BACKEND_DIR")
                .map(|d| Path::new(&d).join("models/voxtral-mini-4b-realtime-2602"))
        })
}

#[test]
#[allow(clippy::too_many_lines)]
fn layers_match_transformers() {
    let Some(reference) = std::env::var_os("SUPER_VOICE_PARITY_REALTIME_REF") else {
        return; // no reference dump provisioned
    };
    let model_dir = model_dir().expect("SUPER_VOICE_BACKEND_DIR or SUPER_VOICE_PARITY_MODEL_DIR");
    let dtype = match std::env::var("SUPER_VOICE_PARITY_DTYPE").as_deref() {
        Ok("bf16") => DType::BF16,
        Ok("f16") | Err(_) => DType::F16,
        Ok("f32") => DType::F32,
        Ok(other) => panic!("SUPER_VOICE_PARITY_DTYPE takes f32, bf16 or f16, not {other}"),
    };
    let bytes = std::fs::read(&reference).expect("reading the reference dump");
    let st = SafeTensors::deserialize(&bytes).expect("parsing the reference dump");

    let config = RealtimeConfig::from_json(
        &std::fs::read_to_string(model_dir.join("config.json")).expect("config.json"),
    )
    .expect("parsing config.json");
    let streaming = Streaming::from_tekken_json(
        &std::fs::read_to_string(model_dir.join("tekken.json")).expect("tekken.json"),
    )
    .expect("parsing tekken.json");
    let tokenizer =
        tekken::Tekkenizer::from_file(model_dir.join("tekken.json")).expect("tekken.json");

    // The prompt and the delay, from the tokenizer as the backend builds them.
    let input_ids = u32s(&st, "input_ids");
    let prompt =
        crate::inference::realtime_prompt(&tokenizer, &streaming).expect("building the prompt");
    assert_eq!(prompt, input_ids, "the prompt");
    assert_eq!(
        u32s(&st, "num_delay_tokens"),
        [u32::try_from(streaming.delay_tokens).unwrap()],
        "the delay"
    );

    // The padding: the reference's padded samples hold the clip after the
    // left padding, so padding what is between the pads again must give
    // them back.
    let (_, padded) = f32s(&st, "audio");
    let left = streaming.left_pad_tokens * streaming.samples_per_token;
    let right = streaming.right_pad_tokens() * streaming.samples_per_token;
    let last = padded[..padded.len() - right]
        .iter()
        .rposition(|&s| s != 0.0)
        .map_or(left, |i| i + 1);
    assert_eq!(
        audio::pad(&padded[left..last], &streaming),
        padded,
        "the padding"
    );

    // The spectrogram, from the same padded samples.
    let ours = audio::log_mel_spectrogram(&padded, &mel_filters());
    let (mel_shape, mel) = f32s(&st, "mel");
    assert_eq!(ours.len(), mel.len(), "spectrogram {mel_shape:?}");
    let features = diff(&ours, &mel);
    eprintln!(
        "spectrogram {mel_shape:?}: max |Δ| {:.3e} of {:.3e}, rel L2 {:.3e}",
        features.max_abs, features.scale, features.rel_l2
    );
    assert!(
        features.max_abs < 1e-3,
        "the spectrogram differs from the reference's by up to {}",
        features.max_abs
    );

    let shard = model_dir.join("model.safetensors");
    let (device, device_name) = select_device(None);
    let started = std::time::Instant::now();
    let read = std::sync::Arc::default();
    let model = VoxtralRealtime::load(
        &config,
        &[shard],
        dtype,
        &device,
        &read,
        crate::voxtral::Precision::from_env().expect("VOXTRAL_WEIGHTS"),
        None,
    )
    .expect("loading the weights");
    eprintln!(
        "loaded on {device_name} in {dtype:?} in {:.1?}",
        started.elapsed()
    );

    let tokens = u32s(&st, "tokens");
    let mut taps = Taps::on();
    let started = std::time::Instant::now();
    let audio = model.encode_audio(&mel, &mut taps).expect("encoding");
    let ours = model
        .generate(
            &input_ids,
            &audio,
            streaming.delay_tokens,
            Some(&tokens),
            None,
            &mut taps,
        )
        .expect("generating");
    eprintln!("ran in {:.1?}", started.elapsed());

    eprintln!(
        "\n{:<14} {:>14} {:>11} {:>11} {:>11} {:>13}",
        "tap", "shape", "max |Δ|", "max |ref|", "rel L2", "1 − cos"
    );
    let mut worst_rel = 0f64;
    let mut compared = 0;
    for (name, values) in taps.into_records() {
        let (shape, theirs) = f32s(&st, &name);
        assert_eq!(values.len(), theirs.len(), "{name}: {shape:?}");
        let d = diff(&values, &theirs);
        eprintln!(
            "{:<14} {:>14} {:>11.3e} {:>11.3e} {:>11.3e} {:>13.3e}",
            name,
            format!("{shape:?}"),
            d.max_abs,
            d.scale,
            d.rel_l2,
            1.0 - d.cosine
        );
        worst_rel = worst_rel.max(d.rel_l2);
        compared += 1;
    }
    let agree = ours.iter().zip(&tokens).filter(|(a, b)| a == b).count();
    eprintln!(
        "\n{compared} taps; worst rel L2 {worst_rel:.3e}; greedy tokens agree at {agree} of {} steps",
        tokens.len()
    );
    // The convolutions, the encoder layers and norm, the projector, the time
    // embedding, the prompt's embeddings, the decoder layers and norm, and
    // the logits of every step.
    let expected = 1
        + config.audio_config.num_hidden_layers
        + 1
        + 1
        + 1
        + 1
        + config.text_config.num_hidden_layers
        + 1
        + tokens.len();
    assert_eq!(compared, expected, "a tap is missing from one side");
    assert_eq!(
        ours, tokens,
        "greedy decoding diverged from the reference's"
    );
    // In f16 on an RTX 3090 the worst tap, a step's logits, sat at 1.0e-2,
    // and every layer under 4e-3 (see `docs/port-notes.md`).
    if dtype != DType::BF16 {
        assert!(
            worst_rel < 5e-2,
            "a tap drifted {worst_rel:.3e} from the reference"
        );
    }
    // A transcription's steps replay a captured graph, which the taps cannot
    // see into; its tokens are what it can be checked by.
    let captured = model
        .generate(
            &input_ids,
            &audio,
            streaming.delay_tokens,
            None,
            None,
            &mut Taps::off(),
        )
        .expect("generating through the captured step");
    assert_eq!(
        captured, tokens,
        "the captured step diverged from the reference's tokens"
    );
    let (_, metadata) = SafeTensors::read_metadata(&bytes).expect("the dump's metadata");
    if let Some(text) = metadata.metadata().as_ref().and_then(|m| m.get("text")) {
        let decoded = tokenizer
            .decode(&ours, tekken::SpecialTokenPolicy::Ignore)
            .expect("decoding");
        eprintln!("transcript: {decoded:?}");
        assert_eq!(decoded.trim(), text.trim(), "the transcript");
    }
}
