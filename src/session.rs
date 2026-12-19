// SPDX-License-Identifier: GPL-3.0-only
//! `GET /v1/transcribe/realtime`: a realtime session, contract v5.
//!
//! The daemon upgrades the request to a WebSocket and streams a take to it
//! as it records: a `start` frame, 16 kHz 16-bit PCM in binary frames, and a
//! `stop`. The backend answers with a `preview` holding the whole transcript
//! so far whenever it grows, then one `done` after `stop`, or one `error`,
//! each followed by a Close. A Close from the daemon cancels the session.
//!
//! The model runs on a blocking thread that holds the engine for the whole
//! session. One session is open at a time; another is refused with an
//! `error`. Once a session is over for the daemon, at `done`, `error` or its
//! Close, the next may open, and its thread waits for the last to let the
//! engine go. The socket's task relays the audio to that thread and its
//! transcripts back. While the thread works on what came, more audio queues,
//! and it takes everything queued at once next time: a slow pass takes
//! bigger steps rather than falling behind.

use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::{Arc, PoisonError};

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::IntoResponse;
use serde_json::{Value, json};

use crate::inference::Transcript;
use crate::vocabulary::Vocabulary;
use crate::words::WordsMode;
use crate::{AppState, LoadState};

/// The only rate a session's audio comes at.
const SAMPLE_RATE: u64 = 16_000;

/// What the socket's task hands the model's thread.
enum Input {
    Audio(Vec<f32>),
    Stop,
}

/// What the model's thread hands back.
enum Output {
    Preview(String),
    /// The final transcript, traced to its tokens' scores when the session
    /// asked for words, and the engine's `scorer` id.
    Done(Transcript, String),
    Error(String),
}

/// Upgrades to a WebSocket and serves one session on it. The headers are
/// read once, here: the model the daemon means, and the dictation context.
pub(crate) async fn realtime(
    State(s): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    let model = headers
        .get("x-voice-model")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let vocabulary = Vocabulary::from_headers(&headers);
    ws.on_upgrade(move |socket| serve(socket, s, model, vocabulary))
}

/// Holds the backend's one session for as long as it lives.
struct Claim(Arc<AppState>);

impl Claim {
    fn take(s: &Arc<AppState>) -> Option<Self> {
        s.session
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self(Arc::clone(s)))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.0.session.store(false, Ordering::SeqCst);
    }
}

async fn serve(
    mut socket: WebSocket,
    s: Arc<AppState>,
    model: Option<String>,
    vocabulary: Vocabulary,
) {
    let Some(claim) = Claim::take(&s) else {
        send_error(&mut socket, "another realtime session is open").await;
        return;
    };
    if let Err(reason) = check_model(&s, model.as_deref()) {
        send_error(&mut socket, &reason).await;
        return;
    }

    let words = match started(&mut socket).await {
        Ok(words) => words,
        Err(Some(reason)) => {
            send_error(&mut socket, &reason).await;
            return;
        }
        Err(None) => return,
    };

    let (input, inputs) = mpsc::channel();
    let (outputs, mut output) = tokio::sync::mpsc::unbounded_channel();
    let worker = {
        let s = Arc::clone(&s);
        tokio::task::spawn_blocking(move || transcribe(&s, &inputs, &outputs, words))
    };
    let mut input = Some(input);
    let mut last = String::new();
    loop {
        tokio::select! {
            message = socket.recv(), if input.is_some() => match message {
                Some(Ok(Message::Binary(bytes))) => {
                    let samples = bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&s| f32::from(i16::from_le_bytes(s)) / 32768.0)
                        .collect();
                    if let Some(tx) = &input {
                        let _ = tx.send(Input::Audio(samples));
                    }
                }
                Some(Ok(Message::Text(text))) => {
                    let frame: Value = serde_json::from_str(text.as_str()).unwrap_or_default();
                    if frame.get("type").and_then(Value::as_str) == Some("stop")
                        && let Some(tx) = input.take()
                    {
                        let _ = tx.send(Input::Stop);
                    }
                }
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                // A Close, or the socket gone: the take was cancelled. The
                // model's thread sees its input end and stops.
                Some(Ok(Message::Close(_)) | Err(_)) | None => {
                    input = None;
                    break;
                }
            },
            out = output.recv() => match out {
                Some(Output::Preview(text)) => {
                    let text = vocabulary.spell(&text);
                    if text != last {
                        let frame = json!({ "type": "preview", "text": text });
                        last = text;
                        if socket.send(Message::Text(frame.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                }
                Some(Output::Done(transcript, scorer)) => {
                    let (text, edits) = vocabulary.spell_tracked(&transcript.text);
                    let mut frame = json!({ "type": "done", "transcription": text });
                    // Words follow the spelling, the last edit of the text.
                    let scored_words = transcript
                        .scored
                        .map(|traced| traced.after_replacements(&text, &edits))
                        .and_then(|traced| traced.words(words == WordsMode::Alternatives));
                    if let Some(scored_words) = scored_words {
                        frame["scorer"] = json!(scorer);
                        frame["words"] = json!(scored_words);
                    }
                    let _ = socket.send(Message::Text(frame.to_string().into())).await;
                    let _ = socket.send(Message::Close(None)).await;
                    break;
                }
                Some(Output::Error(message)) => {
                    send_error(&mut socket, &message).await;
                    break;
                }
                // The thread ended without a word, which only a panic does.
                None => {
                    send_error(&mut socket, "the transcription ended without a transcript").await;
                    break;
                }
            },
        }
    }
    drop(input);
    // The session is over for the daemon, which may open the next one now.
    // The model's thread may still be finishing what it was given, and
    // holds the engine until it has: the next session's thread waits for it.
    drop(claim);
    if let Err(err) = worker.await {
        log::warn!("the realtime session's thread panicked: {err}");
    }
}

/// Waits for the session's first frame, `start`, and returns the words it
/// asks for. An error is the reason to refuse the session with, or none when
/// the socket closed first.
async fn started(socket: &mut WebSocket) -> Result<WordsMode, Option<String>> {
    loop {
        match socket.recv().await {
            Some(Ok(Message::Text(text))) => {
                let frame: Value = serde_json::from_str(text.as_str()).unwrap_or_default();
                if frame.get("type").and_then(Value::as_str) != Some("start") {
                    return Err(Some("the first frame must be `start`".to_string()));
                }
                let words = WordsMode::parse(frame.get("words").and_then(Value::as_str));
                return match frame.get("sample_rate").and_then(Value::as_u64) {
                    Some(rate) if rate != SAMPLE_RATE => Err(Some(format!(
                        "the audio must be at {SAMPLE_RATE} Hz, not {rate}"
                    ))),
                    _ => Ok(words),
                };
            }
            Some(Ok(Message::Binary(_))) => {
                return Err(Some("audio came before `start`".to_string()));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            Some(Ok(Message::Close(_)) | Err(_)) | None => return Err(None),
        }
    }
}

/// A session needs the model loaded, and the one the daemon means.
fn check_model(s: &AppState, model: Option<&str>) -> Result<(), String> {
    let st = s.status.lock().unwrap_or_else(PoisonError::into_inner);
    if !matches!(st.state, LoadState::Ready) {
        return Err("not_ready".to_string());
    }
    match (model, st.model.as_deref()) {
        (Some(asked), Some(loaded)) if asked != loaded => {
            Err(format!("the loaded model is {loaded}, not {asked}"))
        }
        _ => Ok(()),
    }
}

/// The model's side of a session, on a blocking thread: takes the audio
/// queued, transcribes it, and hands back the transcript when it grew, until
/// `stop`, when it hands back the final one, or until its input ends.
fn transcribe(
    s: &AppState,
    inputs: &mpsc::Receiver<Input>,
    outputs: &tokio::sync::mpsc::UnboundedSender<Output>,
    words: WordsMode,
) {
    let guard = s.engine.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(engine) = guard.as_ref() else {
        let _ = outputs.send(Output::Error("not_ready".to_string()));
        return;
    };
    let result = (|| -> anyhow::Result<()> {
        let mut stream = engine.stream_with(words)?;
        let mut last = String::new();
        loop {
            // Everything queued, the first of it waited for.
            let Ok(first) = inputs.recv() else {
                return Ok(());
            };
            let mut samples = Vec::new();
            let mut next = Some(first);
            let stop = loop {
                match next.take() {
                    Some(Input::Audio(audio)) => samples.extend_from_slice(&audio),
                    Some(Input::Stop) => break true,
                    None => {}
                }
                match inputs.try_recv() {
                    Ok(input) => next = Some(input),
                    Err(mpsc::TryRecvError::Empty) => break false,
                    Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
                }
            };
            if !samples.is_empty() {
                let text = stream.push(&samples)?;
                if text != last {
                    last.clone_from(&text);
                    let _ = outputs.send(Output::Preview(text));
                }
            }
            if stop {
                let scorer = engine.scorer().to_string();
                let _ = outputs.send(Output::Done(stream.finish_with()?, scorer));
                return Ok(());
            }
        }
    })();
    if let Err(err) = result {
        let _ = outputs.send(Output::Error(format!("{err:#}")));
    }
    engine.release_memory();
}

/// Sends an `error` frame, then a Close.
async fn send_error(socket: &mut WebSocket, message: &str) {
    let frame = json!({ "type": "error", "message": message });
    let _ = socket.send(Message::Text(frame.to_string().into())).await;
    let _ = socket.send(Message::Close(None)).await;
}
