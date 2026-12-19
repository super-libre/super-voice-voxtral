// SPDX-License-Identifier: GPL-3.0-only
//! Gated real-model E2E of realtime sessions (contract v5, GPU). Drives
//! `GET /v1/transcribe/realtime` as the daemon does, streaming a clip at the
//! pace it would be recorded, and checks the session against the one-shot
//! `POST /v1/transcribe` of the same clip. Provision
//! `models/voxtral-mini-4b-realtime-2602` under SUPER_VOICE_BACKEND_DIR,
//! then run with a GPU build:
//!   SUPER_VOICE_TEST_REALTIME=1 SUPER_VOICE_BACKEND_DIR=<dir> \
//!   [SUPER_VOICE_BACKEND_CACHE_DIR=<kernels>] [SUPER_VOICE_TEST_AUDIO=<wav>] \
//!   cargo test --release --no-default-features --features cuda \
//!     --test realtime_e2e -- --nocapture
//! The clip is `tests/data/jfk.wav` by default: 16 kHz mono 16-bit.

#![allow(clippy::doc_markdown)] // env var names in shell-command doc comment

mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{Backend, Daemon};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::UnixStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

const MODEL: &str = "voxtral-mini-4b-realtime-2602";
/// What the daemon sends at a time: 80 ms.
const PIECE: usize = 1280;

type Socket = WebSocketStream<UnixStream>;

fn read_wav(path: &Path) -> Vec<i16> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(
        (spec.sample_rate, spec.channels, spec.bits_per_sample),
        (16_000, 1, 16),
        "the clip must be 16 kHz mono 16-bit"
    );
    reader
        .samples::<i16>()
        .map(|s| s.expect("sample"))
        .collect()
}

async fn connect(backend: &Backend) -> Socket {
    let stream = UnixStream::connect(backend.socket())
        .await
        .expect("connect");
    let mut request = "ws://backend.local/v1/transcribe/realtime"
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("x-voice-model", MODEL.parse().unwrap());
    let (socket, _) = tokio_tungstenite::client_async(request, stream)
        .await
        .expect("WebSocket handshake");
    socket
}

async fn send_json(socket: &mut Socket, frame: &Value) {
    socket
        .send(Message::Text(frame.to_string().into()))
        .await
        .expect("send");
}

fn pcm(samples: &[i16]) -> Message {
    Message::Binary(
        samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>()
            .into(),
    )
}

/// The next frame the backend sends, as JSON, or `None` at its Close.
async fn next(socket: &mut Socket) -> Option<Value> {
    loop {
        match tokio::time::timeout(Duration::from_secs(60), socket.next())
            .await
            .expect("a frame within a minute")
        {
            Some(Ok(Message::Text(text))) => return Some(serde_json::from_str(&text).unwrap()),
            // A refusal may close the socket under a send in flight.
            Some(Ok(Message::Close(_)) | Err(_)) | None => return None,
            Some(Ok(_)) => {}
        }
    }
}

/// What a session made of a clip.
struct Session {
    /// Each preview, and when it came, from the first audio sent.
    previews: Vec<(Duration, String)>,
    /// When the last audio went.
    audio_end: Duration,
    stop_to_done: Duration,
    done: String,
}

/// Streams `samples` at the pace they would be recorded, then `stop`s.
/// `while_open` runs once the session has started.
async fn stream(backend: &Backend, samples: &[i16], while_open: impl AsyncFnOnce()) -> Session {
    let socket = connect(backend).await;
    let (mut tx, mut rx) = socket.split();
    tx.send(Message::Text(
        json!({ "type": "start", "sample_rate": 16000, "language": "en" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let started = Instant::now();
    let pieces: Vec<Vec<i16>> = samples.chunks(PIECE).map(<[i16]>::to_vec).collect();
    let sender = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(80));
        for piece in pieces {
            ticker.tick().await;
            tx.send(pcm(&piece)).await.unwrap();
        }
        let audio_end = started.elapsed();
        tx.send(Message::Text(json!({ "type": "stop" }).to_string().into()))
            .await
            .unwrap();
        (tx, audio_end, Instant::now())
    });
    while_open().await;
    let mut previews = Vec::new();
    let done = loop {
        let frame = match rx.next().await {
            Some(Ok(Message::Text(text))) => serde_json::from_str::<Value>(&text).unwrap(),
            Some(Ok(Message::Close(_))) | None => panic!("closed before `done`"),
            Some(Ok(_)) => continue,
            Some(Err(err)) => panic!("socket failed: {err}"),
        };
        match frame["type"].as_str() {
            Some("preview") => previews.push((
                started.elapsed(),
                frame["text"].as_str().unwrap().to_string(),
            )),
            Some("done") => break frame["transcription"].as_str().unwrap().to_string(),
            _ => panic!("unexpected frame {frame}"),
        }
    };
    let done_at = Instant::now();
    let (_tx, audio_end, stopped) = sender.await.unwrap();
    // A Close follows `done`.
    let closed = tokio::time::timeout(Duration::from_secs(10), async {
        if let Some(Ok(frame)) = rx.next().await
            && !matches!(frame, Message::Close(_))
        {
            panic!("a frame after `done`: {frame:?}");
        }
    })
    .await;
    assert!(closed.is_ok(), "no Close after `done`");
    Session {
        previews,
        audio_end,
        stop_to_done: done_at - stopped,
        done,
    }
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn realtime_sessions() {
    if std::env::var("SUPER_VOICE_TEST_REALTIME").is_err() {
        return; // self-skip unless explicitly enabled
    }
    let backend_dir =
        PathBuf::from(std::env::var("SUPER_VOICE_BACKEND_DIR").expect("SUPER_VOICE_BACKEND_DIR"));
    let cache_dir = std::env::var_os("SUPER_VOICE_BACKEND_CACHE_DIR").map(PathBuf::from);
    let clip = std::env::var_os("SUPER_VOICE_TEST_AUDIO")
        .map_or_else(|| PathBuf::from("tests/data/jfk.wav"), PathBuf::from);
    let samples = read_wav(&clip);
    #[allow(clippy::cast_precision_loss)]
    let seconds = samples.len() as f64 / 16_000.0;

    let backend = Backend::spawn_with(Daemon::SuperVoice, &backend_dir, cache_dir.as_deref()).await;
    assert_eq!(backend.load(MODEL, "").await, 202);
    backend
        .wait_for_state(&["ready"], Duration::from_mins(15))
        .await;

    // The one-shot transcription the daemon falls back to.
    let audio: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
    let started = Instant::now();
    let (code, body) = backend.transcribe(&audio, 16_000).await;
    let one_shot_time = started.elapsed();
    assert_eq!(code, 200, "one-shot transcribe failed: {body}");
    let one_shot = body["transcription"].as_str().unwrap().to_string();
    println!("one-shot ({seconds:.1}s of audio) in {one_shot_time:.2?}: {one_shot:?}");

    // A session, with a second one refused while it is open.
    let mut refused = None;
    let first = stream(&backend, &samples, async || {
        let mut other = connect(&backend).await;
        // The backend may refuse it before `start`, and close.
        let start = json!({ "type": "start", "sample_rate": 16000 });
        let _ = other.send(Message::Text(start.to_string().into())).await;
        refused = next(&mut other).await;
        assert!(
            next(&mut other).await.is_none(),
            "no Close after the refusal"
        );
    })
    .await;
    let refused = refused.expect("an `error` frame for the second session");
    println!("second session: {refused}");
    assert_eq!(refused["type"], "error");

    for (at, text) in &first.previews {
        println!("  {:>6.2}s  {text}", at.as_secs_f64());
    }
    println!(
        "audio ended at {:.2}s; stop to done {:.0?}; done: {:?}",
        first.audio_end.as_secs_f64(),
        first.stop_to_done,
        first.done
    );
    let during: Vec<_> = first
        .previews
        .iter()
        .filter(|(at, _)| *at < first.audio_end)
        .collect();
    assert!(
        during.len() >= 3,
        "{} previews while the audio played",
        during.len()
    );
    for pair in first.previews.windows(2) {
        let (before, after) = (words(&pair[0].1), words(&pair[1].1));
        // A word the last preview ended on may still be growing.
        let settled = &before[..before.len().saturating_sub(1)];
        assert!(
            after.starts_with(settled),
            "preview {:?} does not continue {:?}",
            pair[1].1,
            pair[0].1
        );
    }
    assert_eq!(
        words(&first.done),
        words(&one_shot),
        "the session's transcript differs from the one-shot's"
    );
    assert!(
        first.stop_to_done < one_shot_time,
        "done took {:?} after stop; the one-shot takes {one_shot_time:?}",
        first.stop_to_done
    );

    // A session closed halfway: the backend lets it go.
    {
        let mut socket = connect(&backend).await;
        send_json(
            &mut socket,
            &json!({ "type": "start", "sample_rate": 16000 }),
        )
        .await;
        for piece in samples[..samples.len() / 2].chunks(PIECE) {
            socket.send(pcm(piece)).await.unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
        socket.close(None).await.unwrap();
    }
    // Its thread finishes what it was given, then lets the engine go.
    let deadline = Instant::now() + Duration::from_secs(30);
    let after = loop {
        let mut probe = connect(&backend).await;
        let start = json!({ "type": "start", "sample_rate": 16000 });
        let _ = probe.send(Message::Text(start.to_string().into())).await;
        if tokio::time::timeout(Duration::from_millis(500), probe.next())
            .await
            .is_err()
        {
            // No refusal: the session is ours. Let it go and stream.
            probe.close(None).await.ok();
            drop(probe);
            tokio::time::sleep(Duration::from_millis(500)).await;
            break stream(&backend, &samples, async || {}).await;
        }
        assert!(
            Instant::now() < deadline,
            "the closed session was never let go"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    println!(
        "after a closed session: stop to done {:.0?}; done: {:?}",
        after.stop_to_done, after.done
    );
    assert_eq!(
        after.done, first.done,
        "a session after others transcribes as the first did"
    );

    // The one-shot route still serves the model after sessions.
    let (code, body) = backend.transcribe(&audio, 16_000).await;
    assert_eq!(
        code, 200,
        "one-shot transcribe after sessions failed: {body}"
    );
    assert_eq!(body["transcription"].as_str().unwrap(), one_shot);
}
