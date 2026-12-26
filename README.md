# Muse-Glimmer-1.5-30B EXL3-SC ToolCal 1.88 bpw

Sub-12 GB self-calibrated [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 1.7.6 (`EXL3-SC`) quantization of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) designed for **long-context (262K) agentic coding on consumer GPUs**, including **8 GB VRAM cards** with Q4 KV cache.

- **Weights (Hugging Face):** https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw
- **OpenEvals Leaderboard Request (#94):** https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions/94

> Note: This repository is a lightweight public showcase with serving configs and verified benchmark numbers. Quantization weights live on Hugging Face.

## Overview

Low-bit quantization calibrated only on general prose/chat tends to degrade Harmony multi-turn tool-calling boundaries (`to=commentary` -> `<|eom|>` -> `<atem:function_calls>...</atem:function_calls>` -> `<|eot|>`), causing premature turn-1 stops below 2.0 bpw.

This release addresses that with:
- **Tool-augmented self-calibration (`224 x 2048`):** Interleaves `128` self-sampled general trajectories with `96` self-sampled multi-turn Harmony tool-calling trajectories (`48` domain tool calls + `48` file/bash coding sessions, `0` fallbacks), including `388` `<|eom|>` and `680` `<|eot|>` tokens.
- **Protected head and global attention:** Pins `lm_head` to 4 bits (`H4`) and keeps a `>= 3.0 bpw` floor on all 13 global NoPE attention layers (`65` projections), with `mul1` codebook, `--out_scales auto`, and a 4-bit vision tower.

## Footprint & VRAM

| Component | Size (GB) | Size (GiB) | Placement |
|---|---:|---:|---|
| Text decoder (`1.88 bpw` avg) | 5.92 GB | 5.51 GiB | GPU |
| `lm_head` (`4 bpw`, H4) | 0.67 GB | 0.63 GiB | GPU |
| **Total GPU weights** | **6.59 GB** | **6.14 GiB** | **GPU** |
| `embed_tokens` (BF16) | 2.69 GB | 2.50 GiB | System RAM |
| Vision tower (`4 bpw`) | 0.97 GB | 0.90 GiB | Optional / vision |
| **Total checkpoint on disk** | **10.25 GB** | **9.55 GiB** | 2 safetensors shards |

Estimated discrete-GPU VRAM at 262,144 context (`GPU weights + 5.1 GB`): **11.69 GB**.

Measured single-request CUDA VRAM (ExLlamaV3, no draft model, `embed_tokens` in RAM):

| Context | KV Cache | Allocated (GiB) | Peak Allocated (GiB) | Fits 8 GB GPU |
|---:|---|---:|---:|---|
| 4,096 | Q4 | 6.36 | 6.98 | Yes |
| 32,768 | Q4 | 6.46 | 7.08 | Yes |
| 131,072 | Q4 | 6.81 | 7.42 | Yes |
| **262,144** | **Q4** | **7.26** | **7.88** | **Yes** |
| 4,096 | FP16 | 6.40 | 7.01 | Yes |
| 262,144 | FP16 | 9.60 | 10.21 | No |

## Verified Benchmarks

### Internal 24-Task Multi-Turn Harmony Agent Suite

*Internal benchmark (12 terminal + 12 SWE tasks, greedy `temp=0`, 32K ctx/slot, `reasoning_effort=low`, `seed=0`, ExLlamaV3 + DFlash-2 draft model). Not official OpenEvals scores.*

| Build | GPU Weights | Solved | Terminal | DeepSWE | Tool Calls | Tool Errors | Bad Args | Agent Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ablation (`1.85 bpw`, `H3.5`, general-only trace) | 6.41 GB | 13/24 (54.2%) | 10/12 (83.3%) | 3/12 (25.0%) | 125 | 0 | 1 | 124.9 tok/s |
| **This release (`1.88 bpw`, `H4`, tool-calibrated)** | **6.59 GB** | **19/24 (79.2%)** | **11/12 (91.7%)** | **8/12 (66.7%)** | **169** | **0** | **0** | **135.2 tok/s** |

### WikiText-2 vs BF16 (`exllamav3 eval/model_diff.py`, `10 x 2048`)

- **BF16 PPL:** `6.04`
- **Quantized PPL:** `8.58`
- **Top-1 Agreement:** `74.42%`
- **KL Divergence (median / mean / p90):** `0.209 / 0.459 / 1.041`

### Speculative Decoding Speed (DFlash-2)

Measured with `exllamav3 eval/spec_decode.py -cs 65536 -tokens 512` (greedy) using [`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw) on RTX PRO 6000 Blackwell:

| Category | Baseline | DFlash-2 (greedy) | Speedup | Accepted / Draft |
|---|---:|---:|---:|---:|
| Agentic, code | 105.49 tok/s | **222.17 tok/s** | **2.11x** | 6.52 / 15.00 |
| Agentic, curl | 104.06 tok/s | **165.94 tok/s** | **1.59x** | 4.61 / 15.00 |
| Translation | 106.68 tok/s | **175.99 tok/s** | **1.65x** | 4.89 / 15.00 |
| Translation (reasoning) | 106.66 tok/s | **173.85 tok/s** | **1.63x** | 4.89 / 15.00 |
| Trivial repetition | 110.62 tok/s | **175.25 tok/s** | **1.58x** | 5.10 / 15.00 |
| Coding | 110.68 tok/s | 94.28 tok/s | 0.85x | 2.15 / 15.00 |
| Creative | 109.79 tok/s | 82.39 tok/s | 0.75x | 1.76 / 15.00 |
| Creative (reasoning) | 109.03 tok/s | 85.40 tok/s | 0.78x | 1.89 / 15.00 |

## Quick Start

Requires **ExLlamaV3 >= 1.7.6** (or TabbyAPI built on ExLlamaV3 >= 1.7.6).

```bash
# Download model weights
hf download yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw \
  --local-dir ./models/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw

# Optional DFlash-2 draft model (~1.6x-2.1x speedup on agentic workloads)
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw \
  --local-dir ./models/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw
```

Ready-to-use TabbyAPI configs are in [`configs/`](configs/):
- [`configs/tabbyapi_8gb_262k.yml`](configs/tabbyapi_8gb_262k.yml): 8 GB discrete GPU at 262K context (`cache_mode: Q4`)
- [`configs/tabbyapi_12gb_dflash2.yml`](configs/tabbyapi_12gb_dflash2.yml): >= 12 GB discrete GPU with FP16 KV and DFlash-2 drafting

## Credits & License

Apache 2.0 (see [`LICENSE`](LICENSE)). Credits:
- Base model: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- Runtime & quantization engine: [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)
- DFlash-2 draft model: [`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw)
