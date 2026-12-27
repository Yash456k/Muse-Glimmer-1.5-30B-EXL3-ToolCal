# Muse-Glimmer-1.5-30B EXL3-SC Releases

Sub-12 GB OpenEvals [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `1.7.6` quantizations of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) built for **long-context agentic coding and Harmony tool calling on consumer GPUs**.

- **Recommended (`SC-QAD 1.93 bpw`, `6.75 GB` GPU / `11.85 GB` OpenEvals 262K):** https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw
- **Ultra-compact (`SC-ToolCal 1.88 bpw`, `6.59 GB` GPU / `11.69 GB` OpenEvals 262K):** https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw
- **OpenEvals Leaderboard Request (#94):** https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions/94

> Note: This repository is a lightweight public showcase with serving configs and verified benchmark numbers. Quantization weights live on Hugging Face.

## Release Comparison

| Release | Avg bpw | GPU Weights | Disk Size | OpenEvals 262K Est. | Wiki2 PPL | Wiki2 KL (med / mean) | Wiki2 Top-1 | Agent-24 (`2K` / `4K` / TabbyAPI `xhigh`) | DFlash-2 Agentic Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SC-QAD 1.93 bpw (Recommended)** | 1.93 | **6.75 GB** | 10.41 GB | **11.85 GB** | **8.15** | **0.143 / 0.361** | **77.50%** | 18/24 / 21/24 / **23/24** | **248.2 tok/s (2.36x)** |
| SC-ToolCal 1.88 bpw (Ultra-compact) | 1.88 | 6.59 GB | 10.25 GB | 11.69 GB | 8.58 | 0.209 / 0.459 | 74.42% | 19/24 / n/a / n/a | 222.2 tok/s (2.11x) |

*Agent-24 is an internal benchmark (12 terminal + 12 DeepSWE tasks). `2K`/`4K` runs use greedy `temp=0`, 32K ctx, `reasoning_effort=low`, ExLlamaV3 + DFlash-2. The TabbyAPI `xhigh` run matches OpenEvals's profile (`TabbyAPI 6c24cb59`, `ExLlamaV3 1.7.6`, 4 slots, 262K FP16 KV, `temp=1.0`, `top_k=20`, `32K` output cap, no drafter). Not official OpenEvals scores. BF16 teacher WikiText-2 PPL is `6.04`.*

## Recommended Release: SC-QAD 1.93 bpw

Built in two stages while staying 100% compatible with stock ExLlamaV3 `>= 1.7.6` and TabbyAPI:

1. **Blended EXL3-SC PTQ (`6.75 GB` GPU):** `40/60` general + multi-turn Harmony tool-calling sensitivity blend, `lm_head` pinned to `4 bpw` (`H4`), all 13 Global NoPE attention layers (65 projections) pinned to `>= 3.0 bpw`, `mul1` codebook, and a 4-bit vision tower.
2. **Zero-Byte Trellis-Native Scale & Norm QAD (`+0 B`):** Logit KL + JSD distillation against the BF16 teacher over `2.10M` decontaminated tokens (coding, Harmony tool use, prose, and math reasoning). Updates only the existing EXL3 Hadamard scales (`suh`/`svh`) and RMSNorm weights (`0` extra bytes; all 720 trellis tensors, `lm_head`, `embed_tokens`, and 1,718 vision tensors stay bit-identical to Stage A PTQ).

### SC-QAD 1.93 bpw vs Stage A PTQ (`6.75 GB` GPU)

- **WikiText-2 (`model_diff.py -r 10 -l 2048`):** KL mean `0.419 -> 0.361` (**-14.0%**), KL median `0.187 -> 0.143` (**-23.5%**), PPL `8.48 -> 8.15`, Top-1 `75.46% -> 77.50%` (**+2.04 pts**).
- **4-Domain Held-Out OOD Val (`131K` tokens):** All-token KL `0.2934 -> 0.2219` (**-24.4%**), Assistant KL `0.0955 -> 0.0667` (**-30.1%**), High-entropy Top-1 `57.30% -> 66.00%` (**+8.70 pts**; code `+10.85 pts`), Harmony special-token Top-1 `90.46% -> 95.57%` (**+5.11 pts**).
- **Internal Agent-24 (`2,048` max tok/turn):** `16/24` (`12/12` TB, `4/12` SWE, `125.3 tok/s`, 3 `length` cutoffs) -> **`18/24`** (`12/12` TB, `6/12` SWE, `137.9 tok/s`, 1 `length` cutoff, 0 tool errors).
- **Internal Agent-24 (`4,096` max tok/turn):** `20/24` (`12/12` TB, `8/12` SWE, `140.3 tok/s`, 1 tool error) -> **`21/24` (`87.5%`)** (`12/12` TB, `9/12` SWE, `142.9 tok/s`, 5.62 avg turns, 0 tool errors, 0 parse errors, 0 cutoffs).
- **OpenEvals-Style TabbyAPI Validation (`TabbyAPI@6c24cb59` + `ExLlamaV3 1.7.6`, 4 x 262K FP16 KV slots, `xhigh`, `temp=1.0`, `top_k=20`, `32K` output cap, no drafter):** **`23/24` (`95.8%`: `12/12` TB, `11/12` SWE)**, **`0` unknown tool calls**, `1` bad tool arg, mean `12,229` output tokens (`8,615` reasoning), `2.40 min/task`; **4/4** concurrent two-turn needle retrieval across `65,745` to `131,596` prompt tokens; `20.54 GiB` startup / **`21.05 GiB`** peak 4-slot VRAM on RTX PRO 6000 Blackwell; native tool probes passed at both `top_k=20` and `top_k=64`.
- **VRAM (`embed_tokens` in RAM, no draft):**
  - `16,384` ctx FP16 KV: `6.74 GiB` allocated, `7.35 GiB` peak allocated, `7.51 GiB` reserved (fits 8 GB GPUs).
  - `131,072` ctx Q4 KV filled (`130,560` prompt + `256` output tokens, needle `65,252` tokens back): needle **PASS**, `0` CPU decoder offloads, `6.99 GiB` decode peak alloc, `7.24 GiB` prefill peak alloc, `7.31 GiB` PyTorch reserved, `8.05 GiB` total device process VRAM (NVML). Fits 8 GB GPUs comfortably up to ~98K to 100K Q4 KV; fits 12 GB+ GPUs at full 262K context.

### DFlash-2 Speculative Decoding (`SC-QAD 1.93 bpw`)

Measured with `exllamav3 eval/spec_decode.py -cs 65536 -tokens 512` (greedy) using [`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw) on RTX PRO 6000 Blackwell:

| Category | Baseline | DFlash-2 (greedy) | Speedup | Accepted / Draft |
|---|---:|---:|---:|---:|
| Agentic, code | 105.19 tok/s | **248.24 tok/s** | **2.36x** | 7.03 / 15.00 |
| Agentic, curl | 103.70 tok/s | **136.54 tok/s** | **1.32x** | 3.34 / 15.00 |
| Translation | 106.22 tok/s | **190.84 tok/s** | **1.80x** | 5.21 / 15.00 |
| Translation (reasoning) | 106.31 tok/s | **195.42 tok/s** | **1.84x** | 5.17 / 15.00 |
| Trivial repetition | 109.91 tok/s | **340.06 tok/s** | **3.09x** | 10.64 / 15.00 |
| Coding | 110.33 tok/s | 97.15 tok/s | 0.88x | 2.22 / 15.00 |
| Creative | 109.26 tok/s | 85.10 tok/s | 0.78x | 1.80 / 15.00 |
| Creative (reasoning) | 108.50 tok/s | 87.10 tok/s | 0.80x | 1.87 / 15.00 |

## Ultra-Compact Release: SC-ToolCal 1.88 bpw

Designed for strict 8 GB VRAM cards at full **262,144 context** (`7.26 GiB` allocated / `7.88 GiB` peak allocated with Q4 KV, `embed_tokens` in RAM).

- **Footprint:** `5.92 GB` text decoder (`1.88 bpw`) + `0.67 GB` `lm_head` (`4 bpw`, H4) = **`6.59 GB` GPU weights** (`10.25 GB` on disk with `2.69 GB` BF16 `embed_tokens` and `0.97 GB` 4-bit vision tower).
- **Calibration:** `224 x 2048` interleaved self-sampled general + multi-turn Harmony tool-calling trajectories (`0` fallbacks).
- **Internal Agent-24 (`2,048` max tok/turn):** `19/24` (`11/12` TB, `8/12` DeepSWE, `0` tool errors, `0` bad args, `135.2 tok/s`), up from `13/24` on the `1.85 bpw` general-only ablation.
- **WikiText-2 (`10 x 2048`):** PPL `8.58`, Top-1 `74.42%`, KL median `0.209` / mean `0.459` / p90 `1.041`.
- **DFlash-2:** Agentic code `105.49 -> 222.17 tok/s` (`2.11x`), Agentic curl `104.06 -> 165.94 tok/s` (`1.59x`).

## Quick Start

Requires **ExLlamaV3 >= 1.7.6** and **TabbyAPI >= `6c24cb59`** (the Dec 19 commit adding Muse Glimmer `to=commentary` recipient handling in `GlimmerStreamParser`; older `9c601088` routes `to=commentary` into the tool channel).

```bash
# Recommended: SC-QAD 1.93 bpw (6.75 GB GPU, 11.85 GB OpenEvals 262K)
hf download yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw \
  --local-dir ./models/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw

# Optional ultra-compact: SC-ToolCal 1.88 bpw (6.59 GB GPU, fits 8 GB @ 262K Q4)
hf download yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw \
  --local-dir ./models/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw

# Optional DFlash-2 draft model (up to 2.36x speedup on agentic code)
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw \
  --local-dir ./models/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw
```

Ready-to-use TabbyAPI configs are in [`configs/`](configs/):
- [`configs/tabbyapi_8gb_qad_193bpw.yml`](configs/tabbyapi_8gb_qad_193bpw.yml): `SC-QAD 1.93 bpw` on 8 GB GPUs (`96K` ctx, `cache_mode: Q4`)
- [`configs/tabbyapi_12gb_qad_193bpw_dflash2.yml`](configs/tabbyapi_12gb_qad_193bpw_dflash2.yml): `SC-QAD 1.93 bpw` on >= 12 GB GPUs (`262K` ctx, `cache_mode: FP16`, DFlash-2 drafting)
- [`configs/tabbyapi_8gb_262k.yml`](configs/tabbyapi_8gb_262k.yml): `SC-ToolCal 1.88 bpw` on 8 GB GPUs at full `262K` context (`cache_mode: Q4`)
- [`configs/tabbyapi_12gb_dflash2.yml`](configs/tabbyapi_12gb_dflash2.yml): `SC-ToolCal 1.88 bpw` on >= 12 GB GPUs (`262K` ctx, `cache_mode: FP16`, DFlash-2 drafting)

## Credits & License

Apache 2.0 (see [`LICENSE`](LICENSE)). Credits:
- Base model: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- Runtime & quantization engine: [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)
- DFlash-2 draft model: [`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw)
