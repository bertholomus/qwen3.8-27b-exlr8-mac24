# Qwen3.8-27B EXLR8 (`bit235`) on a Stock 24 GB Apple Silicon Mac

Run the full dense **27B** [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) model natively on a **24 GB Apple M4 Mac mini** (or any 24 GB+ Apple Silicon Mac) with [Tessera](https://github.com/kindlingai/tessera) Metal:

- **Full `262,144`-token context window** and **`4` concurrent request slots** (`12 GB` live resident with vision, `10 GB` text-only)
- **`14.21 GB` download with vision** (`13.27 GB` text + MTP; `bit235` EXLR8 trellis quant across all 400 dense linears, `2.350` avg bpw; **`KLD 0.1216`**, **`PPL 5.7219`**, **`83.51%` top-1 agreement** vs BF16)
- **Lossless headless 1-layer MTP speculative decoding** (`--mtp 7 --spec-adaptive`) with adaptive `DraftVocab` — up to **`18.62 tok/s`** solo JSON, **`15.27–18.74 tok/s`** solo code, **`16.53 tok/s`** solo math, and **`24.34 tok/s`** 4-stream aggregate decode
- **Native BF16 Vision on by default (`VisionKind::Qwen35`)** via an `896 MiB` sidecar (`dense/exlr8-extra-vision.safetensors`) with 3D interleaved partial M-RoPE (`mrope_section = [11, 11, 10]`), sharing the same `tesserax` server alongside MTP

---

## Weights & Upstream Links

| Artifact | Link | Pin / Status |
|---|---|---|
| Personal Hugging Face repo | [bertholomus/Qwen3.8-27B-exlr8-bit235](https://huggingface.co/bertholomus/Qwen3.8-27B-exlr8-bit235) | `213f947a61f7406cfea1c11027239fa823d326bf` |
| KindlingAI Hugging Face repo | [kindlingai/qwen3.8-27b-exlr8-bit235](https://huggingface.co/kindlingai/qwen3.8-27b-exlr8-bit235) | `1ec7bc566c458e88695bd7f11e5b3463c5b67d06` |
| Tessera engine (text + MTP) | [kindlingai/tessera](https://github.com/kindlingai/tessera) `v0.4.15` | `f185ccbb5bd083338d9e7685a0a4f25df7001ee1` (`#1340`, `#1341` merged) |
| Tessera engine (+ native vision) | [kindlingai/tessera#1377](https://github.com/kindlingai/tessera/pull/1377) (`main` / `v0.4.16+`) | `7a989a7d87b159d9df0066b5136c9011e2e5302e` (merged) |
| Tessera model catalog | [kindlingai/tessera-models#1](https://github.com/kindlingai/tessera-models/pull/1) | `qwen3.8-27b/exlr8-bit235.toml` |
| KindlingAI recipes | [kindlingai/recipes#53](https://github.com/kindlingai/recipes/pull/53) | `qwen3.8-27b/mac-mini-m4/1x/exlr8-tessera` |

---

## Quickstart

### 1. Install or build Tessera (`tesserax`)

- **`v0.4.16` or newer (vision is on by default):** install `tesserax` from [kindlingai/tessera releases](https://github.com/kindlingai/tessera/releases), or build from source on Apple Silicon:
  ```bash
  git clone https://github.com/kindlingai/tessera.git
  cd tessera
  cargo build --release --features metal --bin tesserax
  ```
- Native vision (`VisionKind::Qwen35`, PR `#1377`) ships in `v0.4.16`. `v0.4.15` runs text + MTP only.

### 2. Download weights

**Default, with vision (`14.21 GB`):**

```bash
hf download bertholomus/Qwen3.8-27B-exlr8-bit235 \
  --revision 213f947a61f7406cfea1c11027239fa823d326bf \
  --local-dir ./models/qwen3.8-27b-exlr8-bit235
```

**Text + MTP only (`13.27 GB`):** add `--exclude "dense/exlr8-extra-vision.safetensors"`.

> Both repos are byte-for-byte identical. You can substitute `kindlingai/qwen3.8-27b-exlr8-bit235` at revision `1ec7bc566c458e88695bd7f11e5b3463c5b67d06`.

### 3. Serve

Using the included launcher script (OpenAI-compatible API on `http://127.0.0.1:8100`):

```bash
./serve.sh --model-dir ./models/qwen3.8-27b-exlr8-bit235
```

Or directly via `tesserax --recipe` (text only, see the note below):

```bash
tesserax --recipe ./recipe.toml
```

Or with explicit CLI flags:

```bash
tesserax --model ./models/qwen3.8-27b-exlr8-bit235 serve \
  --host 127.0.0.1 --port 8100 \
  --served-model-name qwen3.8-27b \
  --manifest bit235 \
  --head-dtype int4_g32 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --mtp 7 --spec-adaptive
```

With the default download, `dense/exlr8-extra-vision.safetensors` is in the model directory and `tesserax` (`v0.4.16+`) loads the native BF16 `VisionTower` automatically, so `/v1/chat/completions` accepts multimodal `image_url` inputs. `--vision-path <file>` points at a sidecar stored elsewhere. Note: `tesserax --recipe` / `--model hf:...` (the built-in Hub fetch) skips tower files in `v0.4.16`, so it serves text only; use `hf download` as shown to get vision.

### 4. Chat with it in a Mac app

Use a light chat app that talks to an OpenAI-compatible server. We tested [OpenClient](https://github.com/artcc/openclient-llm) `1.7.60`, a free, open-source, native macOS app, on the same Mac mini.

1. Start the server (step 3).
2. In OpenClient, set the server URL to `http://127.0.0.1:8100/v1`. Leave the API key empty unless you started `tesserax` with `--api-key`. Click **Test Connection**. The app lists `qwen3.8-27b`.
3. **Turn on vision for the model.** OpenClient guesses capabilities from the model name and marks `qwen3.8-27b` as text only. In that mode the app keeps an attached photo in the chat but does not send it, and the model replies that it cannot see an image. To fix it: open **Models**, click the info button on `qwen3.8-27b`, turn off automatic capabilities, switch on **Vision** (and **Thinking**), then click **Done**.
4. Start a new chat. Attach a photo with **+ → Image File…**.

What one real session on this setup looked like (recorded Nov 30, 2026: `tesserax` `v0.4.16`, the flags in step 3, thinking on). Video: [`media/openclient-session-4x3.mp4`](media/openclient-session-4x3.mp4).

| Request | First words after send | Done after send |
|---|---:|---:|
| Coding question (palindrome function) | `19 s` | `25 s` |
| Photo + "What objects are on this desk?" (`1,141`-token prompt with the image; all 5 objects named correctly) | `65 s` (image read `31.5 s`, then thinking) | `76 s` |

Prompt reading runs at about `50 tok/s` on this Mac. Apps and agent harnesses that send a long system prompt with every turn are slow here: one that sent about `17,000` tokens per turn took `5 min 43 s` to answer a one-line message. A light chat app with a short prompt starts answering in seconds.

---

## Verified Results (Stock 24 GB Apple M4 Mac mini)

All decode numbers below are **streaming pure-decode tok/s** (`(completion_tokens - 1) / (t_last - t_first)`, excluding TTFT), measured on upstream `kindlingai/tessera` (`#1340` + `#1341` + `#1377`) with the published `bit235` slim pack. Raw receipts live in [`receipts/`](receipts/).

### Single-Stream Decode (Warm, `max_tokens=160`)

| Workload | Decode (tok/s) | Cold Decode (tok/s) | Warm TTFT (s) |
|---|---:|---:|---:|
| JSON (`structured`) | **18.62** | 16.46 | 1.17 |
| Math | **16.53** | 13.77 | 1.15 |
| Code (`code`) | **15.27** | 13.41 | 1.16 |
| Prose (medium) | **12.17** | 10.54 | 1.23 |
| CJK | **11.91** | 9.79 | 1.11 |
| Prose (gothic) | **11.51** | 9.76 | 1.16 |
| Prose (Venice) | **10.37** | 8.65 | 1.11 |
| Prose (`prose`) | **10.36** | 9.18 | 1.27 |

### Concurrent Batched Decode (`max_tokens=128`, `--slots 4`)

| Streams (`N`) | Prose Aggregate (per-stream) | Mixed (Prose+Code+Math+JSON) Aggregate (per-stream) |
|---:|---:|---:|
| 1 | **10.73 tok/s** (10.73/s) | — |
| 2 | **16.23 tok/s** (8.12/s) | **18.24 tok/s** (9.12/s) |
| 3 | **20.46 tok/s** (6.82/s) | **23.67 tok/s** (7.89/s) |
| 4 | **21.63 tok/s** (5.41/s) | **24.34 tok/s** (6.08/s, peak 7.62/s) |
| 6-on-4 queue | **6/6 OK** in 21.63 s | — |

### Context Prefill & Needle Recall

| Prompt Tokens | Cold Prefill (tok/s) | Decode (tok/s) | Needle Recall |
|---:|---:|---:|---|
| 648 | **46.44** | 12.20 | 100% PASS |
| 2,550 | **53.65** | 13.70 | 100% PASS |

### Quality & Multimodal Verification

| Check | Result |
|---|---|
| Held-out vs BF16 (exlr8 `bit235`) | **`KLD 0.1216`**, **`PPL 5.7219`**, **`83.51%` top-1 agreement** |
| Thinking QA (10-item suite) | **`10/10 PASS`** (median **`12.69 tok/s`**, range `10.74–15.15`) |
| Direct QA (10-item suite) | `8/10` strict regex (`9/10` semantic, median `10.71 tok/s`, peak `18.74 tok/s` on Python code) |
| Native Vision E2E (`#1377`, local NVMe) | **100% PASS** — `21.8 s` total boot, `12 GB` footprint, `100%` fast path (`rows=1/32/512`, 0 fallbacks), 3/3 spatial localization, dense PNG chart OCR (`4,990` tokens), 2-image color ID, and exact text follow-up alongside `--mtp 7 --spec-adaptive` |

### Memory Budget (`tesserax size`)

- **Model weights (`bit235`, 400 dense linears + `int4_g32` head + MTP):** `13.27 GB` on disk
- **BF16 vision sidecar (default):** `+896 MiB` (`939,393,024` bytes, SHA-256 `d188e2064964e2bd333c9ebc7f4a15fc9fbf18ce67ab6dbcd150b830272dae6a`)
- **`tesserax size` budget (262K ctx, FP8 KV, 4 slots; text + MTP, the vision tower is not counted):** **`18.92 GB <= 19.07 GB` (`fits: true`)**
- **Measured live Metal footprint:** **`12 GB`** with the vision tower (default), **`10 GB`** text-only

---

## Architecture Highlights

1. **Hybrid GDN + Full-Attention Backbone:** 64 layers (48 Gated DeltaNet recurrent layers + 16 GQA full-attention layers), keeping KV-cache growth tiny even at `262,144` context with `--kv-dtype fp8`.
2. **EXLR8 `bit235` Trellis Quantization:** Mixed-rate trellis packing averaging `2.350` bpw across all 400 dense projections, decoded directly in fused Metal `trellis_metal` kernels (`#1340`).
3. **Headless 1-Layer MTP + Adaptive `DraftVocab` (`#1341`):** Reuses the `int4_g32` target LM head for the MTP drafter (zero extra lm_head memory) and prunes draft vocabulary dynamically to save bandwidth on Apple Silicon.
4. **Native `VisionKind::Qwen35` (`#1377`):** 27-layer ViT with `2x2` spatial merger, 2D Bilinear pos-embed interpolation, and 3D interleaved partial M-RoPE (`mrope_section = [11, 11, 10]`) running directly on Metal.

---

## License

Recipe scripts and documentation are licensed under [Apache-2.0](LICENSE). Model weights remain subject to their upstream Qwen license.
