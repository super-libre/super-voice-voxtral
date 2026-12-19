# SPDX-License-Identifier: GPL-3.0-only
"""Dump every layer of the Hugging Face Voxtral Realtime over one clip, for the
Burn port to be compared against.

    python voxtral_realtime_reference.py <model-dir> <clip.wav> <out.safetensors> [--dtype f32|bf16|f16] [--device cpu|cuda]

Needs `transformers` with `voxtral_realtime` (5.2 or later), `mistral-common`,
`torch`, `soundfile` and `safetensors`. The model directory needs the
checkpoint's `processor_config.json` beside `config.json`, `tekken.json` and
`model.safetensors`.

The inputs are built by the model's own processor, offline mode: the clip
padded with silence on both sides, the spectrogram, the prompt. The dump
carries what the comparison needs to replay the run, the padded samples
(`audio`) and the prompt (`input_ids`); what each stage made of them, the
spectrogram (`mel`), the audio tower's layers (`enc.*`), the projected audio
(`proj`) and the decoder's layers over the prompt (`dec.*`); and the greedy
tokens (`tokens`), with the logits of every step that produced one
(`logits.{n}`).

The audio tower is run over the whole clip at once here, while `generate`
runs it a few frames at a time against a cache. The two are the same
computation, and the tokens `generate` produces are checked against a
teacher-forced pass that uses the whole-clip tower before anything is
written.
"""

import argparse
import sys

import numpy as np
import soundfile
import torch
from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import Audio
from safetensors.numpy import save_file
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("clip")
    parser.add_argument("out")
    parser.add_argument("--dtype", choices=DTYPES, default="f32")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    dtype = DTYPES[args.dtype]

    samples, rate = soundfile.read(args.clip, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != 16_000:
        sys.exit(f"{args.clip} is {rate} Hz; the model reads 16 kHz")

    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=dtype
    ).to(args.device)
    model.eval()

    inputs = processor(samples, return_tensors="pt", sampling_rate=16_000)
    input_ids = inputs["input_ids"].to(args.device)
    features = inputs["input_features"].to(args.device, dtype)
    num_delay_tokens = int(inputs["num_delay_tokens"])

    # The samples the spectrogram was made of: the processor pads the clip,
    # and the comparison starts from the same padded samples.
    request = TranscriptionRequest(
        audio=Audio(audio_array=samples, sampling_rate=16_000, format="wav").to_base64("wav"),
        streaming=StreamingMode.OFFLINE,
        language=None,
    )
    tokenized = processor.tokenizer.tokenizer.encode_transcription(request)
    padded = np.asarray(tokenized.audios[0].audio_array, dtype=np.float32)

    out: dict[str, np.ndarray] = {
        "audio": padded,
        "input_ids": input_ids[0].cpu().numpy().astype(np.uint32),
        "num_delay_tokens": np.array([num_delay_tokens], dtype=np.uint32),
        "mel": np.ascontiguousarray(features[0].float().cpu().numpy()),
    }

    def record(name: str, tensor: torch.Tensor) -> None:
        # `save_file` writes an array's buffer as it lies, so a transposed
        # view, as the audio tower's outputs are, is made contiguous first.
        out[name] = np.ascontiguousarray(tensor[0].detach().float().cpu().numpy())

    hooks = []
    tower = model.model.audio_tower
    hooks.append(tower.embedder.register_forward_hook(lambda m, i, o: record("enc.embed", o)))
    for n, layer in enumerate(tower.layers):
        hooks.append(
            layer.register_forward_hook(
                lambda m, i, o, n=n: record(f"enc.layer.{n}", o[0] if isinstance(o, tuple) else o)
            )
        )
    hooks.append(tower.norm.register_forward_hook(lambda m, i, o: record("enc.norm", o)))

    with torch.no_grad():
        audio = model.model.get_audio_features(input_features=features).pooler_output
    record("proj", audio)
    for hook in hooks:
        hook.remove()
    hooks = []

    # The decoder over the prompt, the audio added to its embeddings.
    lm = model.model.language_model
    prompt_len = input_ids.shape[1]
    for n, layer in enumerate(lm.layers):
        hooks.append(
            layer.register_forward_hook(
                lambda m, i, o, n=n: record(f"dec.layer.{n}", o[0] if isinstance(o, tuple) else o)
            )
        )
    hooks.append(lm.norm.register_forward_hook(lambda m, i, o: record("dec.norm", o)))
    with torch.no_grad():
        embeds = lm.embed_tokens(input_ids) + audio[:, :prompt_len]
        record("dec.embeds", embeds)
        time = torch.full((1,), num_delay_tokens, dtype=embeds.dtype, device=embeds.device)
        t_cond = model.model.time_embedding(time)[None, ...]
        record("t_cond", t_cond)
        lm(inputs_embeds=embeds, t_cond=t_cond)
    for hook in hooks:
        hook.remove()

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            input_features=features,
            num_delay_tokens=num_delay_tokens,
            do_sample=False,
            output_logits=True,
            return_dict_in_generate=True,
        )
    tokens = generated.sequences[0, prompt_len:].cpu().numpy().astype(np.uint32)
    out["tokens"] = tokens
    for n, logits in enumerate(generated.logits):
        out[f"logits.{n}"] = logits[0].float().cpu().numpy()

    # The same tokens, teacher-forced in one pass over the whole-clip tower.
    with torch.no_grad():
        ids = torch.cat([input_ids, generated.sequences[:, prompt_len:]], dim=1)[:, :-1]
        embeds = lm.embed_tokens(ids) + audio[:, : ids.shape[1]]
        hidden = lm(inputs_embeds=embeds, t_cond=t_cond).last_hidden_state
        forced = model.lm_head(hidden[:, prompt_len - 1 :]).argmax(-1)[0].cpu().numpy()
    if not np.array_equal(forced[: len(tokens)], tokens):
        first = int(np.argmax(forced[: len(tokens)] != tokens))
        sys.exit(f"the whole-clip pass departs from generate at step {first}")

    text = processor.batch_decode(generated.sequences[:, prompt_len:], skip_special_tokens=True)[0]
    print(f"{len(tokens)} tokens: {text!r}")
    save_file(out, args.out, metadata={"text": text, "dtype": args.dtype})


if __name__ == "__main__":
    main()
