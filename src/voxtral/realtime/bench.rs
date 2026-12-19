// SPDX-License-Identifier: GPL-3.0-only
//! Times a decoding step on a full-size model with every weight zero, which
//! costs what the real one does: no kernel skips zeros. The numbers, and what
//! they led to, are in `docs/port-notes.md`.
//!
//! `SUPER_VOICE_BENCH_CONFIG` names a Voxtral Realtime `config.json`; without
//! it the tests return at once. `SUPER_VOICE_BENCH_ROUNDS` sets how many
//! rounds `decoding_step` runs its variants in, in turn, so that a card shared
//! with other work slows them alike. `SUPER_VOICE_BENCH_CACHE` points
//! `captured_generate` at a kernel cache, the backend's say, to time the
//! kernels tuned into it; it takes effect only when that test runs alone, as
//! CubeCL's configuration is set once per process.

use std::time::Instant;

use burn::prelude::*;

use super::{AudioTokens, VoxtralRealtime};
use crate::voxtral::model::Taps;
use crate::voxtral::realtime::config::RealtimeConfig;
use crate::voxtral::transformer::TransformerState;

const STEPS: u32 = 100;

fn config() -> Option<RealtimeConfig> {
    let path = std::env::var("SUPER_VOICE_BENCH_CONFIG").ok()?;
    let json = std::fs::read_to_string(path).expect("reading the config");
    Some(RealtimeConfig::from_json(&json).expect("a Voxtral Realtime config"))
}

/// The parts of a step run as plain operations, and the time the host takes
/// to queue them: a step whose queueing takes as long as the step is bound by
/// the host, not the GPU.
#[test]
fn decoding_step() {
    let Some(config) = config() else { return };
    let rounds = std::env::var("SUPER_VOICE_BENCH_ROUNDS")
        .map_or(3, |r| r.parse().expect("a number of rounds"));
    let (device, name) = crate::inference::select_device(None);
    let dtype = crate::inference::model_dtype(&device);
    let model = VoxtralRealtime::zeroed(
        &config,
        dtype,
        crate::voxtral::Precision::from_env().unwrap(),
        &device,
    );
    let lm = &model.model.language_model;
    let text = &config.text_config;
    let hidden = Tensor::<3>::zeros([1, 1, text.hidden_size], (&device, dtype));
    let pos = Tensor::<1, Int>::from_data([100i64], &device);
    let state = TransformerState::new(text, 512, dtype, &device);

    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        device.sync().unwrap();
        let started = Instant::now();
        for _ in 0..STEPS {
            f();
        }
        let queued = started.elapsed() / STEPS;
        device.sync().unwrap();
        let done = started.elapsed() / STEPS;
        eprintln!("{label:<34} {done:>10.2?}, queued in {queued:>10.2?}");
    };

    eprintln!("{name}, {dtype:?}, {} layers", text.num_hidden_layers);
    for round in 0..rounds {
        eprintln!("round {round}");
        time("step, its token read back", &mut || {
            let h = lm
                .model
                .transformer
                .forward_at(hidden.clone(), &pos, &state, 512)
                .0;
            std::hint::black_box(lm.logits(h).argmax(0).into_scalar::<i64>());
        });
        time("step, its token kept on the device", &mut || {
            let h = lm
                .model
                .transformer
                .forward_at(hidden.clone(), &pos, &state, 512)
                .0;
            let token = lm.logits(h).argmax(0);
            std::hint::black_box(lm.model.embed_tokens.forward(token.reshape([1, 1])));
        });
        time("decoder layers", &mut || {
            let h = lm
                .model
                .transformer
                .forward_at(hidden.clone(), &pos, &state, 512)
                .0;
            std::hint::black_box(h);
        });
        time("logits and argmax", &mut || {
            std::hint::black_box(lm.logits(hidden.clone()).argmax(0));
        });
    }
}

/// A transcription's decoding, its steps captured and replayed, over 148
/// positions: the 11 s clip's.
#[test]
fn captured_generate() {
    let Some(config) = config() else { return };
    if let Ok(dir) = std::env::var("SUPER_VOICE_BENCH_CACHE") {
        crate::inference::configure_cubecl(Some(std::path::Path::new(&dir)));
    }
    let (device, _) = crate::inference::select_device(None);
    let dtype = crate::inference::model_dtype(&device);
    let model = VoxtralRealtime::zeroed(
        &config,
        dtype,
        crate::voxtral::Precision::from_env().unwrap(),
        &device,
    );
    let positions = 148;
    let audio = AudioTokens {
        audio: Tensor::zeros(
            [positions, config.text_config.hidden_size],
            (&device, dtype),
        ),
        tokens: positions,
    };
    let mut prompt = vec![1u32];
    prompt.extend(std::iter::repeat_n(32u32, 38));
    for _ in 0..3 {
        let started = Instant::now();
        let tokens = model
            .generate(&prompt, &audio, 6, None, None, &mut Taps::off())
            .expect("generating");
        eprintln!(
            "{} tokens in {:.1?}, the first run compiling and tuning",
            tokens.len(),
            started.elapsed()
        );
    }
}
