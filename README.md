# Qwen3-ASR wgpu

**Qwen3-ASR speech recognition in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/qwen3-asr-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/qwen3-asr-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/qwen3-asr-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/qwen3-asr-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/qwen3-asr-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/qwen3-asr-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/qwen3-asr-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run Qwen3-ASR **locally and natively** without Python or vendor-specific GPU runtimes.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu
* 🌍 Cross-platform GPU support
* 🖥️ Windows / macOS / Linux
* ⚡ CPU fallback
* 📦 Offline local inference
* 🎙️ Qwen3-ASR 0.6B / 1.7B
* 🔢 W8A8 support
* 📡 Streaming inference
* 🧩 CLI + Rust library

### Install

As a Cargo dependency:

```toml
[dependencies]
qwen3-asr-wgpu = { git = "https://github.com/eclipse005/qwen3-asr-wgpu.git" }
```

Or build the CLI from source:

```bash
git clone https://github.com/eclipse005/qwen3-asr-wgpu.git
cd qwen3-asr-wgpu
cargo build --release        # target/release/transcribe
```

| Feature | Description |
|---------|-------------|
| `hub` | Lets the program download models from Hugging Face itself (`AsrInference::from_pretrained`). Off by default |

### Model download

Weights are **not** included in this repository. Download the `-hf` checkpoints from Hugging Face (rights remain with the original authors) and pass the downloaded directory to `--model` unchanged:

- [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)
- [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)

W8A8 packs only decoder linear weights and quantizes their activations at runtime. The acoustic tower and tied token table stay floating point. The same checkpoint is auto-detected on CPU and WGPU. Old row-wise INT8 checkpoints are incompatible.

Download only the `Quant/` folder from ModelScope: [0.6B](https://modelscope.cn/models/eclipse005/Qwen3-ASR-0.6B/resolve/master/Quant/README.md) · [1.7B](https://modelscope.cn/models/eclipse005/Qwen3-ASR-1.7B/resolve/master/Quant/README.md).

```bash
modelscope download --model eclipse005/Qwen3-ASR-0.6B --include "Quant/*" --local_dir ./qwen06
transcribe --model ./qwen06/Quant --wav ./audio.wav --device cpu
```

To repack an original Qwen Hugging Face BF16 snapshot offline, keep its config and all weight shards. If it has no `tokenizer.json`, the packer builds it from the original `vocab.json`, `merges.txt`, and `tokenizer_config.json` (the same builder used by the optional HF loader).

```bash
cargo run --release --bin pack_w8a8 -- ./Qwen3-ASR-0.6B-bf16 ./Qwen3-ASR-0.6B-W8A8
```

### Quick Start

```bash
transcribe --model ./Qwen3-ASR-0.6B-hf --wav ./audio.wav
```

The run prints the device in use (GPU or CPU), timings and the recognized language, followed by the transcript.

| Option | Description |
|--------|-------------|
| `--model <dir>` | Model directory (or the `QASR_MODEL` environment variable) |
| `--wav <file>` | Audio to transcribe; any sample rate, resampled to 16 kHz internally |
| `--lang <name>` | Language such as `zh` or `English`; omit for automatic detection |
| `--prompt <text>` | Context / hot words (domain terms, names) that bias transcription through the system message |
| `--max-new <n>` | Generation cap in tokens, default 2048 |
| `--device <name>` | `auto` (default: native tier first — discrete GPU, then integrated — falling through to `dx12` on Windows / `gl` only if no device above opens, else CPU), `cpu`, `gpu` (same tier walk, error if none opens), or `vulkan[:i]` / `dx12` / a name substring |
| `--list-devices` | List the devices usable on this machine |

### One file, a list, or a manifest

`transcribe` takes all three; `--batch` is just one of its flags:

```bash
transcribe --model ./Qwen3-ASR-1.7B-hf --wav speech.wav                    # single file
transcribe --model ./Qwen3-ASR-1.7B-hf --batch 16            --wav segs/part000.wav segs/part001.wav ... --out texts.txt     # list
transcribe --model ./Qwen3-ASR-1.7B-hf --manifest items.jsonl --batch 16 \
           --out texts.jsonl --out-format jsonl                            # manifest
```

`--batch N` decodes N segments at once: the default `1` is the per-segment path, and `N>1`
reads each weight once per step for all N slots. VRAM grows linearly with N (one KV cache
per slot), so pick it against your card.

| Flag | Meaning |
|------|---------|
| `--wav <file...>` | the audio list (repeatable); its order is the output order |
| `--manifest <jsonl>` | one audio per line, with optional per-item settings |
| `--batch <n>` | segments decoded at once, default `1` |
| `--max-new <n>` | token cap per segment, default 2048 (same as the library); `stop=max-tokens` means it truncated |
| `--out <file>` | one transcript per line, in input order |
| `--out-format <text\|jsonl>` | `jsonl` writes `{"audio","language","stop","text"}` per line |
| `--compare` | re-run the same list at `--batch 1` and diff it, non-zero exit on any difference |
| `--timings` | print the `mel / encoder / prefill / decode` breakdown |

#### Manifest format

```jsonl
{"audio":"segs/p000.wav"}
{"audio":"segs/p001.wav","language":"English"}
{"audio":"segs/p002.wav","prompt":"Vocabulary: swing points.","max_new":768}
```

| Field | Required | Meaning |
|------|------|---------|
| `audio` | ✓ | path, resolved against the manifest's directory when relative |
| `language` / `lang` | | forced language for this item, overrides `--lang` |
| `prompt` / `context` | | hotwords / context for this item, overrides `--prompt` |
| `max_new` | | generation cap for this item, overrides `--max-new`; the batch's KV is sized by the largest |

Unknown fields, a missing `audio`, and a missing file are all **line-numbered errors** rather
than silently ignored settings. The command line's `--lang` / `--prompt` / `--max-new` still
apply to every item; manifest fields only override per item.

**The output is byte-identical to `--batch 1`**, by construction: every slot reads its own
buffers (`binding_array` indexed by `wgpu.z`), so batching changes only how many segments one
dispatch covers, never the order a segment accumulates in. `--compare` is that guarantee's
self-check.

**One bad item costs one item.** A file that will not decode, an unsupported `language`, a
prompt that cannot be built and a decode that errors are all recorded against that entry; the
rest of the list still runs, `--out` still gets what succeeded (in input order, failures left
out), and the failures are printed to stderr with the process exiting non-zero. A failure that
belongs to the slots themselves (no VRAM for them, a lost device) is retried at half the width,
then one segment at a time, before it is charged to the items it blocks — so `--batch 32` on a
card that cannot hold 32 slots degrades instead of failing the run.

| Limit | Value |
|---|---|
| Slots per batch | 32 (`binding_array` width); more is not faster, it only costs VRAM |
| Segment length on the batched path | `prompt + max_new <= 4096` (KV memory); longer segments fall back to the per-segment path instead of failing. At `--max-new 2048` that is about 163 s of audio per segment |
| VRAM | roughly `model + 0.5 GiB × N` for 60 s segments at `--max-new 2048` (the per-slot KV is sized by `prompt + max_new`, so a smaller `--max-new` is the knob that shrinks it) |

Diagnostic modes (`--stream`, `--session`, `--mel`, `--embeds`, ...) need a single file and say
so when given a list. The old `transcribe_batch` still runs: it prints one deprecation line and
forwards to the same implementation.

Library entry points: `AsrInference::transcribe_wavs_batch(wavs, opts, batch)` and
`transcribe_specs(&[AudioSpec], opts, batch)` when items need their own settings (both have
`_timed` variants). All of them return one `ItemOutcome` per input, in input order, each with
its own `Result` — a failed item never hides the others. For progress and cancellation, use
`transcribe_specs_with(specs, opts, batch, &mut events)`: `BatchEvents::on_item` fires as each
transcript becomes final (so a pipeline can commit per segment instead of per call), and
`BatchEvents::should_stop` abandons what has not finished, which comes back as
`AsrError::Cancelled`.

### Library

```rust
use qwen3_asr_wgpu::{AsrInference, Backend, TranscribeOptions};

let asr = AsrInference::load("Qwen3-ASR-0.6B-hf".as_ref(), Backend::best())?;
let out = asr.transcribe("audio.wav", TranscribeOptions::default())?;
println!("[{}] {}", out.language, out.text);
```

A model is loaded once and reused across calls; one instance can be shared by several threads (calls are queued internally). Also available:

* Streaming — `transcribe_streaming(path, opts, cb)` for per-token callbacks; `create_buffered_session()` encodes as audio arrives and returns the exact offline transcript at `flush`; `create_stream_session()` (CLI `--stream`) commits text while listening, with bounded memory on arbitrarily long audio
* Context / hot words — `TranscribeOptions::default().with_language("English").with_context("Vocabulary: Quilter, apostle, gospel.")`
* Device introspection — `AsrInference::devices()`, `device_description()`, `supported_languages()`
* The official three-step flow — `apply_transcription_request` → `generate` → `decode`, with `ReturnFormat::Raw | Parsed | TranscriptionOnly`

See `cargo doc` for the full API.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction.

This makes it possible to build a single Rust-based ASR runtime for different platforms and GPU vendors.

### Project Status

🚧 **Active development**

Performance and hardware compatibility are still being actively optimized and tested across different GPUs.

### Related

* [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) — the official model project
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — word-level timestamps (forced alignment)

### License

Apache-2.0, matching the upstream project.

This repository is an **independent Rust inference implementation** for loading and running the officially released Qwen3-ASR weights — not an official Alibaba / Qwen release, and not affiliated with the original authors. Model weights remain under the terms of their respective owners.
