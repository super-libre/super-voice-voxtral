# Super Voice — Voxtral backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-voxtral/coverage.json)](https://super-libre.github.io/super-voice-voxtral/)

Mistral's [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
speech recognition models, Voxtral Mini 3B and Voxtral Small 24B, and
[Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602),
as a subprocess backend for [Super Voice](https://github.com/jorge-menjivar/super-voice).
On Linux with any GPU that CUDA, ROCm or Vulkan can drive, and on Apple
Silicon through Metal. It applies your dictation vocabulary: a term it writes
differently, or misspells in its vowels, comes out the way you spell it.

| Model | Languages | Language setting |
|---|---|---|
| Voxtral Mini 3B, Voxtral Small 24B | 8: English, Spanish, French, Portuguese, Hindi, German, Dutch, Italian | Used |
| Voxtral Mini 4B Realtime | 13: those eight, plus Arabic, Russian, Chinese, Japanese, Korean | Ignored: it writes in the language it hears |

Voxtral Mini 4B Realtime is a streaming model, and Super Voice 0.4.0 and
later stream what you say to it as you say it: the words appear about half a
second after you speak them, and the transcript is ready as soon as you
stop. Older daemons send it the whole clip, as they do the others.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends on disk and drives each one over a `/v1` HTTP contract on a Unix
socket. This is one such backend: a single Rust binary that runs the models
through [Burn](https://github.com/tracel-ai/burn) and answers
`POST /v1/transcribe`, and, for Voxtral Mini 4B Realtime, realtime sessions
on `GET /v1/transcribe/realtime`.

## License

GPL-3.0-only. See `LICENSE`. The Voxtral weights the daemon fetches at runtime
are Mistral's, under Apache-2.0.
