// SPDX-License-Identifier: GPL-3.0-only
//! Gated real-model E2E (GPU). Provision `models/<model>` under
//! SUPER_VOICE_BACKEND_DIR, then run with a GPU build:
//!   SUPER_VOICE_TEST_VOXTRAL=1 SUPER_VOICE_BACKEND_DIR=<dir> \
//!   [SUPER_VOICE_BACKEND_CACHE_DIR=<kernels>] SUPER_VOICE_TEST_AUDIO=<wav> \
//!   cargo test --release --no-default-features --features cuda \
//!     --test transcribe_e2e -- --nocapture
//! `SUPER_VOICE_TEST_MODEL` names the model, `voxtral-mini-3b-2507` by default.
//! The backend keeps the kernels it compiles in SUPER_VOICE_BACKEND_CACHE_DIR,
//! as the daemon has it do, so only the first run with a folder compiles them;
//! with none, every run does.

#![allow(clippy::doc_markdown)] // env var names in shell-command doc comment

mod common;
use common::{Backend, Daemon};
use std::path::PathBuf;
use std::time::Duration;

fn read_wav_mono_f32(path: &str) -> (Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("sample")) / f32::from(i16::MAX))
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
    };
    (samples, spec.sample_rate)
}

#[tokio::test]
async fn transcribe_real_model() {
    if std::env::var("SUPER_VOICE_TEST_VOXTRAL").is_err() {
        return; // self-skip unless explicitly enabled
    }
    let model =
        std::env::var("SUPER_VOICE_TEST_MODEL").unwrap_or_else(|_| "voxtral-mini-3b-2507".into());
    let backend_dir = PathBuf::from(
        std::env::var("SUPER_VOICE_BACKEND_DIR")
            .expect("SUPER_VOICE_BACKEND_DIR (must contain models/<model>)"),
    );
    assert!(
        backend_dir.join("models").join(&model).exists(),
        "provision models/{model} under SUPER_VOICE_BACKEND_DIR first"
    );
    let cache_dir = std::env::var_os("SUPER_VOICE_BACKEND_CACHE_DIR").map(PathBuf::from);
    let audio_path = std::env::var("SUPER_VOICE_TEST_AUDIO").expect("SUPER_VOICE_TEST_AUDIO");

    let backend = Backend::spawn_with(Daemon::SuperVoice, &backend_dir, cache_dir.as_deref()).await;
    assert_eq!(backend.load(&model, "").await, 202);
    // Long enough for a load that compiles every kernel, as one with no cache
    // folder does, or the first into an empty one.
    backend
        .wait_for_state(&["ready"], Duration::from_mins(20))
        .await;

    let (samples, sr) = read_wav_mono_f32(&audio_path);
    let (code, body) = backend.transcribe(&samples, sr).await;
    assert_eq!(code, 200, "transcribe failed: {body}");
    let text = body["transcription"].as_str().unwrap_or("");
    println!("=== VOXTRAL TRANSCRIPTION ===\n{text}\n=============================");
    assert!(!text.trim().is_empty(), "expected non-empty transcription");
    if let Ok(expect) = std::env::var("SUPER_VOICE_TEST_EXPECT") {
        assert!(
            text.to_lowercase().contains(&expect.to_lowercase()),
            "transcription {text:?} did not contain {expect:?}"
        );
    }
}
