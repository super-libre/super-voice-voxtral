# Notes on the Burn port

The measurements and findings behind choices in the code. The code's comments
say what it does and why; the numbers, and how they were found, are here.

## Precision

The backend runs in f16 on every accelerator (`inference::model_dtype`).

- **f16 against bf16.** On CUDA, the parity test puts f16 at candle's own f16
  drift through every layer, or under it: 0.398 relative error at the last
  decoder layer, where candle's f16 is at 0.399. bf16, the dtype the
  checkpoints ship in, sits 1.2–3x above candle's f16 on the same rows: the
  three mantissa bits it gives up. Its extra range buys nothing here, since
  Voxtral's largest activations are in the hundreds.
- **bf16 in CubeCL.**
  - For AMD, CubeCL compiles through LLVM, and its LLVM backend has no bf16
    type (`cubecl-llvm`, `to_llvm/ty.rs`). Every kernel that uses one fails to
    compile, on any AMD card.
  - SPIR-V allows bf16 only in conversions, dot products and cooperative
    matrices, yet CubeCL compiles bf16 arithmetic for Vulkan. NVIDIA's 610.57
    driver segfaults on it.
  - CubeCL's Metal backend registers no bf16 at all.
  - `supports_dtype` reports bf16 as supported on the first two all the same.
- **A failed warm-up fails the load** because of the AMD case. A bf16 kernel
  failed to compile during the warm-up, the backend swallowed the error,
  reported `ready`, and then failed every transcription.
- **f32** weights alone are 19 GB; a 24 GB card only runs through by retrying
  allocations that ran out of memory.
- **f32 on a GPU is not exact.** The first convolution sits 2e-4 from candle's,
  about where TF32 tensor cores would put it, which is why the parity test
  holds f32 to candle's f16 drift. The CPU build the port was first checked
  on, since dropped, had bit-identical features and sat within 7e-4 of candle
  at every layer.

## Loading

- burn-store's `FloatCastAdapter` converts one element at a time on one thread.
  For Voxtral Mini's 4.7 billion weights that added 8 s to every f16 load.
  `HalfCast` does the same arithmetic on every core; its test checks all 65,536
  bf16 bit patterns against burn's conversion.
- On the AMD BC-250, reading the weights takes about 5 minutes of every load.

## Memory

- **One stream.** CubeCL gives each thread its own stream and each stream its
  own memory pools. tokio's blocking pool retires idle threads after ten
  seconds, so requests further apart than that each landed on a new thread and
  new pools: 2.3 GB more per request until the card ran out. Hence
  `StreamPolicy::Single`.
- **Releasing working memory.** An idle backend held its largest request's
  working memory, over 2 GB on top of the weights. Handing it back takes about
  70 ms, and the next request about 50 ms more to allocate it again, which is
  why the release runs after the reply.

## Decoder

- Linear weights are kept column-major. The Burn port of Qwen3-TTS measured
  the one-row matmul of a decoding step at about 55 µs with a row-major weight
  and about 12 µs, the memory-bandwidth limit, with a column-major one, on an
  RTX 3090.

## 4-bit decoder

The text decoder's projections are kept as llama.cpp Q4_K and Q6_K blocks by
default (`VOXTRAL_WEIGHTS`, see `voxtral::Precision`). The audio encoder and
the projector stay dense, and so do the embedding, the norms and every
weight on a device burn-kquant has no kernels for.

- **Placement:** Q4_K_M, as llama.cpp places it. Q6_K goes to the value and
  down projections of the first and last eighth of the layers and of every
  third layer between. The head is Q6_K and the rest Q4_K. `VOXTRAL_WEIGHTS`
  also takes `dense`, a mix name for the decoder (`q4km+` puts Q6_K on every
  attention and down projection), or `decoder=…,head=…`.
- **Made at load:** the blocks are quantized from the checkpoint's bf16 on
  every core with burn-kquant's `loader` feature, then kept in a cache file
  beside the kernel cache (`<model>-<hash>.blocks`), so only the first load
  quantizes. The store skips the tensors that became blocks.
- **The step:** a decoding step is a few launches a layer:
  - one `rms_norm`;
  - one matvec over the fused query, key and value blocks when they are of
    one kind, or else over query and key fused and value apart;
  - one `rotary_encoding` over the query and key heads;
  - attention over the cache with the step's own key and value appended;
  - the output matvec;
  - a fused gate and up matvec, and a gated down matvec.

  Mistral has no query and key norm, so Qwen3's fused `norm_rope` does not
  apply.
- **Prefill** multiplies its rows by the blocks with `burn_kquant::matmul`,
  cubek's product by k-quant blocks, which decodes them a stage at a time
  beside the activations. `VOXTRAL_PREFILL=unpack` dequantizes each block
  matrix and multiplies densely instead, as before.
- **Captured, pipelined decode** (`src/voxtral/decode.rs`), shared with
  Voxtral Realtime:
  - The cache is sized up front (`RESERVED_POSITIONS`).
  - There is one graph per depth, the depths being powers of two from 256.
  - Each step is queued before the host has read the step before it, which
    feeds the next step its token on the device.
  - The cache lives on in the engine between requests. The graphs are made
    per request, because they are not `Send`.

Measurements against the dense build: `voxtral-port-results/results.md` in
the stack patches.

## GGUF weights

Voxtral Mini 3B and Mini 4B Realtime download published llama.cpp GGUF
files (`backend.toml`), and `src/voxtral/gguf.rs` loads them with
burn-kquant's `gguf` reader. A model directory holding any `.gguf` file is
read as GGUF; one with only safetensors still loads as before, with the
blocks made at load.

- **Files:** the text model as a `Q4_K_M` file and the audio tower with its
  projector as the `mmproj` beside it, in bf16. Mini 3B's are bartowski's
  (made with an importance matrix), Realtime's mradermacher's text file and
  ggml-org's `mmproj`. The config and the tokenizer are still Mistral's.
- **Blocks as the file has them:** every `Q4_K`/`Q6_K` matrix the decoder
  asks for goes to the GPU repacked, not requantized, and there is no block
  cache. llama.cpp's `Q4_K_M` mix is the one `q4km` makes, so the kernels
  and the fused projections are the same; the load logs any matrix placed
  otherwise. `VOXTRAL_WEIGHTS` names no other mix here: `dense` dequantizes
  the blocks, anything else is the file's placement.
- **Query and key rows:** llama.cpp's converter interleaves each head's two
  halves of the decoder's query and key rows, and of Realtime's encoder's
  query and key weights and query bias, for its own RoPE. The load puts them
  back in rotate-half order on the file's bytes: whole rows move, and a
  k-quant row is whole blocks. Mini 3B's Whisper encoder has no rotary
  positions and is read as stored.
- **Dense tensors:** the rest is dequantized into the compute type as it is
  applied, under the checkpoint's names: the token embedding (`Q4_K` in Mini
  3B's file, `Q6_K` in Realtime's, tied to its head), Realtime's
  `ada_rms_norm` (`Q4_K` and `Q5_0`), the norms, and the whole `mmproj`.
  Convolution biases come as `[n, 1]` and are flattened.
- **Word confidence:** the model's own number. The blocks are the file's
  quantizer's, with an importance matrix for Mini 3B, so they give their own
  numbers, which Super Voice measures as it does every model's.
- **CPU check:** the `flex` feature builds Burn's CPU backend, every weight
  dense, to check a file's weights where no GPU is free. It is not shipped.

## Word confidence

`options.words: true` on `POST /v1/transcribe`, or `words: true` on a
realtime session's `start` frame, adds `words` to the response or the `done`
frame, as the contract lays it out: each word's `text`, `confidence` and,
when there are any, up to three `alternatives`. The manifest declares
`reports_word_confidence = true` on every model.

- **Confidence:** the probability of the word's least likely token,
  punctuation-only tokens left out, sent as the shortest decimal its f32
  prints as.
- **Voxtral Realtime's streaming tokens kept, tried and dropped:**
  `[STREAMING_PAD]` (wait a frame) and `[STREAMING_WORD]` (a word comes
  next) say when the model writes, not what, so leaving them out of each
  probability, as `p / (1 − p_pad − p_word)` from the step's top 4, was
  tried. Measured on CPU over 37 LibriSpeech test-clean clips, clean and
  under white noise from 10 to −7 dB SNR (614 words, 122 wrong), the same
  decode scored both ways: AUROC 0.9167 with them against 0.9183 without
  them, the bootstrap's 95% interval of the gain [−0.008, +0.011]. Mean
  confidence for right / wrong words is 0.9707 / 0.6927 with them against
  0.9749 / 0.7210 without. Below 0.8 fall 72 of the wrong words and 26 of
  the right with them, 65 and 22 without; below 0.5, 38 and 5 against 33
  and 5. Transcripts and alternatives were the same either way. The gain is
  within noise, and in heavy noise the timing doubt partly tracks real
  errors, inserted words among them, so the plain probability stays.
- **Computed on the device:** each step computes its choice's probability
  from the logits it already has, as `1 / Σ exp(logit − max)`, in f32, and
  takes `topk(4)` and their probabilities. The step writes these into small
  buffers by position, read once at the end. The vocabulary's logits are
  never read back.
- **Off by default:** a request that asks for no words captures the plain
  step and pays nothing.
- **The model's own number on every build:** the backend converts nothing.
  Super Voice measures each model once, when it first loads it, against
  reference speech of its own, and puts its numbers on one scale shared by
  every model. A 4-bit softmax is not the dense one, and a GGUF's blocks are
  its quantizer's, so the CPU check's numbers differ from a GPU build's.
- **Tracing words through the text's edits:** each character of the decoded
  text is traced to the tokens that wrote it, through the clean-up (which
  only deletes) and the vocabulary's respelling (`Vocabulary::spell_tracked`
  reports its replacements). A respelled run takes the minimum of the words
  it merged, and has no alternatives.
- **Alternatives, whole words only:** the likeliest other tokens where the
  word's first word token was chosen, kept only when the decoder shows the
  guess is a whole word. After the decode, each guess worth showing (at least
  0.02 likely, beginning a word as the chosen token does, with a letter or a
  digit) is fed in place of its choice, at the position after the one that
  chose it, for one more step. The guess is whole when the model's next
  choice starts a new word, ends the text, is a special token, or only closes
  the word with punctuation. The checks run from the last position back, so
  each sees the decode's own context. Voxtral Realtime runs them on the
  audio of their own positions, as its steps do.
- **Cost of alternatives:** Burn's `topk` sorts the whole 131,072-entry
  vocabulary every step. The overhead measured on wukong is in `results.md`.
  A cubek top-k routine would make it cheap. The checks add one step for each
  guess worth showing, which a sure word seldom has.

## Kernel cache and load progress

The warm-up's progress is measured in kernel-cache entries, against a
per-accelerator estimate (`WARM_UP_CACHE_ENTRIES`). Each count is from a first
load into an empty cache with Voxtral Mini, excluding the throughput probes.

| Accelerator | Burn `1e9de733` / CubeCL `46f7861b` | Burn `059c75e2` / CubeCL `8f4b1b36` |
|---|---|---|
| CUDA, RTX 3090 | 714: 42 tuning results, 672 kernel entries | 1166: 44 tuning results and 359 kernels, which CUDA writes twice, each with a record, plus one session record |
| Vulkan, RTX 3090 | 286: 42 and 244 | 553: 44 tuning results and 232 kernels, each with a record, plus one session record |
| ROCm, AMD BC-250 | about 186 | about 351 |
| Metal | not measured; uses Vulkan's count | same |

The ROCm counts are read off the last progress sample before `ready`, through
the estimate's inverse, since the cache also holds what the transcriptions
after it wrote. The same reading reproduces the CUDA and Vulkan counts within a
few percent. Before they were measured, ROCm was assumed to write what CUDA
does, and its bar ended at 26%.

The daemon fails a load whose step and progress stand still for 120 s. The
longest stretch without a change on a first load:

| Accelerator | Old pins | New pins |
|---|---|---|
| CUDA, RTX 3090 | 2.6 s | 2.3–2.6 s |
| Vulkan, RTX 3090 | 1.6 s | 1.8–2.5 s |
| ROCm, AMD BC-250 | 62.6 s | 105.8 s |

On ROCm the long stretch falls during `building_kernels`, about a quarter of the
way in. CubeCL compiles through LLVM there, on a slow CPU, and writes no cache
entry for that long; its environment API exposes nothing finer to measure.
super-stt-qwen saw 107 s on the same board and pins.

The warm-up covers clips up to 30 s. The first longer clip after a first load
compiles and tunes its own shapes: 70–80 s for a 34 s clip on CUDA, about
23 s on Vulkan, and 15–18 s more than later runs on the BC-250.

## Fitting the first load in the card

A first load warms up clips of 1, 2, 3 and 5 chunks. Each new shape is
tuned: CubeCL benchmarks every candidate kernel at the shape's bucket, and
the pools keep the pages of all of them until the next cleanup. On an RTX
3090 with a desktop, Voxtral Small's first CUDA load did not fit: its weights
take about 17.1 GiB, and in the clip of 3 chunks, whose prompt is the first in
the 2048 bucket, the process was at 20.1 GiB and rising when the test's
low-memory guard stopped it.

So the warm-up measures as it goes and stops where the card ends:

- Before each clip it hands the pools back and reads the free memory
  (`memory::free`: the driver's figure on CUDA and on Vulkan with
  `VK_EXT_memory_budget`; otherwise the device's size less what the pools
  hold).
- The first clip, of one chunk, is measured: what its pages took.
- A longer clip is estimated from it (`clip_bytes`): times its prompt
  bucket's growth, and half again. The warm-up stops before the first clip
  whose estimate and 1.5 GiB (`HEADROOM_BYTES`) do not fit. The decoding
  steps past the cache's reserved depth are skipped the same way.
- The measure is kept in the warm marker, so a later load, which compiles
  nothing, still knows it.

A request then transcribes its audio in pieces of the most chunks that fit
the same estimate, the cache's growth for them included, and joins the
pieces' transcripts. On a card with room, that is one piece.

Measured 2026-12-19 on the RTX 3090, CUDA, one empty kernel cache per first
load, the desktop holding about 1.4 GB:

| Voxtral Small | before | after |
|---|---|---|
| first load | stopped by the guard at 755 s, in the clip of 3 chunks | ready in 756 s; clips of 1 and 2 chunks |
| its peak | 20.1 GiB and rising, with 3.3 GiB held by other programs; 21.5 GiB when the guard stopped an earlier run | 19.03 GiB, while the weights load; 18.8 in the warm-up |
| first request | 4.3 s | 4.6 s |
| later load | 191–196 s, finishing the tuning; peak 18.9–21.2 GiB | 20 s; peak 17.4 GiB |
| 125 s clip | | 3 pieces of up to 60 s, 7 errors in 291 words |

- The pages grow with the bucket, about linearly: Small's first clip took
  0.49 GiB and its second 0.96. The estimate for 3 chunks, 2.9 GiB, is half
  again over that line, which keeps a request's pieces to the clips the
  warm-up ran. It is high for a later load, which tunes nothing, so a long
  request there may still be split where it would have fitted.
- Small's 19.03 GiB peak comes while the weights load, before the warm-up.
  The warm-up's own peak was 18.8 GiB.

Voxtral Mini and Realtime, against the same runs of the build before:

| | Mini before | Mini after | Realtime before | Realtime after |
|---|---|---|---|---|
| first load | 756 s | 713 s, every clip | 641 s | 732 s |
| its peak | 8.18 GiB | 7.30 GiB | 7.52 GiB | 7.53 GiB |
| first request (first preview) | 0.77 s | 0.87 s | 10.9 s | 6.8 s |
| later load | 6.4 s | 5.8 s | 9.0 s | 10.0 s |
| its peak | 5.14 GiB | 5.12 GiB, 6.34 with the 125 s clip | 5.67 GiB | 5.67 GiB |

- Mini's peak drops because each clip's pages go back before the next clip.
  Its clips took 0.49, 0.96, 1.44 and 0.19 GiB, for 1, 2, 3 and 5 chunks:
  the 5-chunk clip shares the 3-chunk clip's tower bucket.
- Realtime's warm-up is unchanged. Both of its first loads tuned the same 96
  keys; the later one compiled 599 kernels where the earlier compiled 552,
  and took 91 s longer.
- Nothing was tuned after `ready` but one fused matmul at Small's first
  request, which the build before tuned there as well.

## Building the kernels before the weights arrive

`POST /v1/prepare` (contract v4) builds the kernels from the two files the
manifest lists as the model's `prepare_files`, `config.json` and
`tekken.json`. The daemon can then run it while the weights download. It runs
the load's warm-up on a model with two encoder layers, two decoder layers and
every weight zero. A load sent while it runs waits for it, then maps the
weights. Both models list `prepare_files`. Voxtral Small's prepare has not
been run, nor has its real load, which needs about 52 GB.

Measured 2026-10-16 on the RTX 3090 with Voxtral Mini. Each run started from an
empty kernel cache in one backend process, driven the way the daemon drives
it: either a load once the status read `prepared` ("after"), or a load sent
20 s into the prepare ("during").

| | CUDA | Vulkan |
|---|---|---|
| prepare | 253 s | 82 s |
| load after it | 9.8 s, phase `loading` | 11.0 s, phase `loading` |
| load sent during it, ready at | 240 s | 91 s |
| plain first load, for comparison | 241–247 s | 84–97 s |
| peak during the prepare | 5.4–5.5 GiB | 5.1 GiB |
| left when the prepare hands over | 0.4–0.7 GiB | 0.1–0.3 GiB |
| peak of the process, transcriptions included | 10.2 GiB | 9.6 GiB |
| peak of a plain first load | 11.8–12.0 GiB | 11.4 GiB |
| longest stretch without progress | 3.2 s (14.2 s with a build on the CPU) | 2.9–3.2 s |

- **Kernels left to the load.** The load after a prepare compiled one more
  kernel, an element-wise fusion, and its warm-up took 0.6–0.9 s.
- **Total time.** Preparing does not shorten a first load done in one go. The
  gain is that the build no longer waits for the 9 GB of weights. The peak
  also drops by 1.6–1.8 GiB, because the zeroed model's memory goes back to
  the driver before the weights map. On CUDA the process's peak came after
  the load, with the first 34 s clip.
- **Progress during an overlap.** A load sent during the prepare keeps its
  progress and reports one `initial_setup`: `building_kernels`, then
  `loading_weights` and `warming_up`.
- **Kernel-cache entries.** A prepare in its own process, an earlier version
  of the same build, wrote 1183 entries on CUDA and 553 on Vulkan. That is
  what a first load writes, so `WARM_UP_CACHE_ENTRIES` measures it as well.
- **After a restart.** A second process over the same cache answers `prepared`
  at once, from the warm marker.
- **Clips over 30 s.** The first such clip still compiles and tunes its own
  shapes, as after a plain first load.

## Moving to Burn and CubeCL main

From Burn `1e9de733` (`qwen3-tts`) and CubeCL `46f7861b`
(`compilation-cache-default`) to Burn `059c75e2` (`qwen3-tts-main`) and CubeCL
`8f4b1b36` (`compilation-cache-main`). Measured 2026-10-14 and 15.

- **On the RTX 3090:** the two sides were alternated, each on two fresh kernel
  caches, because one tuning run can lock in a slower kernel for a whole cache.
  The card was also driving a desktop, so timings vary by up to about 20%
  between runs.
- **On the BC-250:** one cache each, run one after the other.
- **Memory** is the process's GPU memory from `nvidia-smi`. On the BC-250 it is
  the GTT in use by every process, of which about 80 MiB was not the backend.

| | CUDA | Vulkan | ROCm (BC-250) |
|---|---|---|---|
| first load | 220–228 → 241–247 s | 83–84 → 84–97 s | 638 → 736 s |
| later load | 7.9–8.2 → 8.0–8.2 s | 8.9–9.3 → 9.3–9.5 s | 336 → 334 s |
| peak of a first load | 16.2 → 11.8–12.0 GiB | 16.1 → 11.4 GiB | 11.7 → 11.7 GiB |
| peak of a later load | 11.2 → 9.6 GiB | 11.1 → 9.1 GiB | 10.0 → 9.8 GiB |
| peak during a transcription | 11.4 → 9.9 GiB | 11.2 → 9.3 GiB | |
| idle | 9.0–9.15 → 9.2 GiB | 8.8 → 8.8 GiB | 9.4–9.5 → 9.4 GiB |
| 11 s clip | 0.84–1.00 → 0.85–0.89 s | 0.94–0.99 → 0.92–1.00 s | 26.8–27.2 → 26.9–27.2 s |
| 34 s clip | 1.9–2.3 → 1.9–2.0 s | 2.1–3.4 → 2.1–2.3 s | 46.6–46.9 → 46.5–47.2 s |

- **Transcripts** were word for word the same on every run.
- **CUDA parity** on the new pins: 0.3981 at the last decoder layer, against
  candle's f16 at 0.3988, with the greedy tokens matching at all 27 steps.
- **Autotune on the 3090** picks the new pins' im2col convolution
  (`conv_im2col`) for all four of Whisper's convolution shapes on Vulkan, where
  the old pins ran `simple_sync_cmma`. CUDA keeps its tensor-core kernels,
  `simple_sync_mma`, `simple_sync_cmma` and `simple_async_*mma`, on both. The
  convolutions are too small a share of a transcription for the change to
  show in its time.
- **The CUDA build uses CubeCL's C++ backend.** With LLVM, CubeCL's new
  default, super-stt-qwen measured its transcriptions at half speed on the
  same card. Voxtral was measured with the C++ backend only.
- **ROCm keeps LLVM.** super-stt-qwen found that CubeCL's C++ backend for HIP
  left a first load on the BC-250 without progress for over four minutes.
- **The new pins compile no CPU backend into the GPU builds.** The old ones
  always carried `burn-flex`.

## ROCm on the AMD BC-250

- **Patched driver.** The board needs its patched amdgpu module, which turns
  off `flush_pasid_uses_kiq` (ROCm issue 6313). With the stock module, which a
  kernel update brought back on 2026-10-05, a Voxtral load hung the GPU: the
  driver logged `timeout waiting for kiq fence`, then a gfx ring timeout. With
  `gpu_recovery=0`, only a reboot brought the GPU back. Both pin sets hung that
  way, and both ran clean once the module was rebuilt for the new kernel.
- **Compiler logging.** CubeCL's ROCm compiler, pliron, logs its whole IR after
  every pass at `info`. One warm-up wrote a 10 GB `backend.log`, which is why
  `main` starts pliron at `warn`.

## Provenance of details kept from the candle backend

- `MAX_NEW_TOKENS`, 1000, is the cap the candle backend decoded to.
- `post_process_transcription` is the candle backend's, verbatim.
- `lang:en` encodes to `[9909, 1058, 1262]`, the ids the candle backend
  hard-coded. The whole prompt matches the one it built, id for id.
- Each log-mel frame is bit-for-bit what the candle backend computed,
  including its framing and mirrored power, which differ from the Hugging
  Face feature extractor (see `voxtral::audio`). The chunks are not: candle
  appends whisper.cpp's extra half chunk of silence, which makes a clip under
  30 seconds two chunks, 750 audio tokens. The port cuts whole 30-second
  chunks, one for such a clip, as Hugging Face, mistral-common, vLLM and
  llama.cpp do: `VOXTRAL_CHUNKING=fit`, the default. `VOXTRAL_CHUNKING=padded`
  brings candle's two back (`candle` is still read as an alias); the
  layer-by-layer parity test always uses them.
- **One chunk, measured** (Mini 3B GGUF, AMD BC-250, 200 LibriSpeech
  test-clean clips): time to first text 4.51 s → 1.70 s, the request 4.82 s
  → 2.01 s (medians), and WER 2.45% → 2.50%, no significant difference
  (McNemar p = 1.0). The model writes more transcripts all lower case and
  without punctuation, though: 42 of the 200 clips, against 26 with two
  chunks (no clip the other way). The normalized WER does not see it.
- `VOXTRAL_MEL=hf` frames as Hugging Face's `WhisperFeatureExtractor` does
  (centred, reflected, each bin's own power; checked against `transformers`
  to 4e-5). whisper.cpp's frames sit 0.075 above them on average. With one
  chunk it measured WER 2.28% on the same clips, not a significant
  difference from either (p ≥ 0.29), and 47 plain transcripts. It is not the
  default.
- The candle port read `tie_word_embeddings` out of the `attention_bias` key;
  this port reads each from its own.

## Voxtral Mini 4B Realtime

Measured 2026-12-10 on the RTX 3090, CUDA, f16.

### Parity

`just parity-realtime` against `transformers` 5.15.1 in f32 on the CPU, over
`tests/data/jfk.wav`:

| | worst rel L2 |
|---|---|
| spectrogram | 4.6e-6 (max \|Δ\| 1.3e-4) |
| audio tower layers | 3.7e-3 |
| projected audio | 1.1e-3 |
| decoder layers over the prompt | 2.7e-3 |
| logits, 148 steps | 1.0e-2 |

The greedy tokens agree at all 148 steps, and the transcript is the
reference's word for word.

### Load and transcription

Measured on an otherwise idle card, with the decoding step captured as a
graph (see below):

| | |
|---|---|
| prepare from an empty kernel cache | 145 s, peak 4.7 GiB |
| load after it | 9.4 s, peak 9.7 GiB |
| kernel-cache entries a prepare writes | 1344, and 6 more at the load after it |
| idle after a load | 8.9 GiB |
| 11 s clip | 1.7 s |
| 33 s clip | 4.5–4.7 s |

Before the capture, with each step run as plain operations and its token
read back, the same clips took 3.3–3.6 s and 8.6–9.8 s.

- **Why it is slower than Voxtral Mini.** It writes a token for every 80 ms
  of audio, plus the 39 of the prompt's padding and 17 more of right padding:
  148 decoding steps for the 11 s clip, where Voxtral Mini writes 27.
- **A prepare that ran out of memory.** With other processes holding most of
  the card, a prepare logged out-of-memory warnings and still reported
  `prepared`, and the load after it failed its warm-up with the device out of
  memory. The same run on a quieter card went through.

### The decoding step

`src/voxtral/realtime/bench.rs` times a step on a full-size model with every
weight zero, which costs what the real one does. Set
`SUPER_VOICE_BENCH_CONFIG` to the checkpoint's `config.json`; without it the
tests there return at once. On the idle RTX 3090:

| | per step |
|---|---|
| the 26 decoder layers, as plain operations | 12.9 ms, all of it spent queueing them |
| the logits and their argmax | 1.0 ms |
| a step, its token read back | 15.4 ms |
| a step, its token kept on the device | 12.9 ms |
| a step replayed from a captured graph | 9.3–9.7 ms |

- **The host was the bottleneck.** Run as plain operations, a step is about
  1,800 tensor operations, and each goes through Burn's fusion thread, which
  plans it and hands its launches to the CUDA thread: a matmul costs 20–30 µs
  of host time, a reduction about 16 µs. Sampled with gdb, the fusion thread
  was busy in every sample and the main thread waited on it; the GPU, which
  needs about 8 ms for a step's 6 GB of weights, waited on both.
- **Captured.** The step is captured once per depth with
  `burn::tensor::capture` and replayed, one driver call a step
  (`src/voxtral/decode.rs`, shared with Voxtral Mini). On the synced stack
  Burn writes nothing in place while it captures, so a captured step only
  reads the cache: it attends over the cache plus its own key and value
  (`AttentionCache` with appended keys) and returns them with its argmax.
  The host stores them after the replay with an in-place `select_assign`,
  together with the token, in a buffer of every token by position that it
  reads once, after the last step. The model writes the end-of-sequence
  token, if at all, at the end of the audio, so nothing is lost by not
  stopping there; what follows it is dropped. Depths are powers of two from
  256, so a capture covers every position up to its depth, and a stream
  that outgrows one captures the next. `just parity-realtime` holds the
  captured tokens to the reference's as well.
- **Reading each token back** cost 2.5 ms a step: the read drains the queue
  and the GPU idles until the next step is queued. An earlier measurement put
  the device-side feedback slower, 5.8 s against 3.5 s for the 11 s clip, but
  it was taken while another process kept the card busy, and does not hold.
- **Autotuning on a busy card.** The tuned kernels are cached. A cache filled
  while another process kept the card at 100% made the captured step take
  18.5 ms, against 9.3 ms with a cache tuned on the idle card: the tuning had
  timed its candidates under contention and kept slow ones. The cache keeps
  them until it is cleared.
- **Vulkan** has no graphs, so a replay runs the step as plain operations; it
  still keeps the token on the device. 109 steps took 1.2 s there, about
  11 ms a step.

### Realtime sessions

`GET /v1/transcribe/realtime` (contract v5) streams a take to the model as
the daemon records it; `src/session.rs` serves it, and
`src/voxtral/realtime/stream.rs` transcribes it. The stream is padded as an
offline clip is, silence on the left from the start and on the right at
`stop`, and it writes the tokens the whole clip does: the gated test there
holds a stream pushed in pieces of 333, 1280 and 4000 samples, with a decoder
that grows twice on the way, to the whole clip's tokens, all 148 of them for
`tests/data/jfk.wav`.

- **The spectrogram** grows a frame at a time, each as soon as the 400
  samples it reads are in. The reflection the whole clip's frames read at
  either end is silence, the padding's, which is what a stream reads past its
  samples, so the frames are the same to the bit.
- **The audio tower** runs a chunk of 32 frames, eight tokens, at a time,
  against a cache of each layer's keys and values for the 750 frames before
  it: its attention is causal over a 750-frame window, and its convolutions
  read only frames before theirs, so a frame depends on nothing after it. A
  chunk still coming in is encoded again each time more of it is, the same
  shape each time, and goes into the cache once it is whole.
- **The decoder** runs the prompt once its 39 positions of audio are in, then
  one captured step for each token the tower finishes. It starts at 1024
  positions, about 80 s, and doubles when a stream outgrows it, capturing
  its step again over the moved buffers.
- **The session** runs the model on a blocking thread holding the engine. The
  audio that queues while it works is taken all at once next time, so a slow
  pass takes a bigger step rather than falling behind.

`tests/realtime_e2e.rs` drives a session as the daemon does, sending 80 ms
of audio every 80 ms. Measured with another process using the card, which
also slowed the one-shot transcriptions it is compared with:

| clip | first preview | `stop` to `done` | one-shot |
|---|---|---|---|
| 11 s | 1.2 s in | 380–460 ms | 2.4–3.0 s |
| 33 s | 1.2 s in | 370–400 ms | 7.4 s |

Each word showed up 0.5–1 s after it was spoken, and every transcript
matched the one-shot's word for word.
