# Muse-Glimmer-1.5-30B EXL3-SC Releases

Sub-12 GB OpenEvals [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `1.7.6` quantizations of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) built for **long-context agentic coding and Harmony tool calling on consumer GPUs**.

- **Recommended (`SC-QAD 1.93 bpw`, `6.75 GB` GPU / `11.85 GB` OpenEvals 262K):** https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw
- **Ultra-compact (`SC-ToolCal 1.88 bpw`, `6.59 GB` GPU / `11.69 GB` OpenEvals 262K):** https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw
- **OpenEvals Leaderboard Request (#94):** https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions/94

> Note: This repository is a lightweight public showcase with serving configs, reproduction steps ([`REPRO.md`](REPRO.md)), and raw benchmark receipts ([`results/`](results/)). Quantization weights live on Hugging Face.

## Windows 11 RTX 4060 Laptop 8 GB Turbo Stack (Head Swap + 439 MiB 5-Layer DFlash-2 + Zero-VRAM SAM Turbo)

The [SC-QAD 1.93 bpw target](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw) ran in two configurations on the same laptop. **16K** paired the [five-layer DFlash-2 assistant](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB) with live suffix lookup. **96K** used [SAM Turbo](sam_turbo/) on the CPU with the neural assistant unloaded. Both used [Head Swap](exl3_8gb_turbo/).

### All 164 coding tasks at 16K

One greedy completion per problem, low reasoning effort and a 4,096-token cap. Strict HumanEval+ requires passing both the base and additional tests. EvalPlus used the HumanEvalPlus v0.1.10 dataset.

| Answers | HumanEval base | Strict HumanEval+ | Truncated |
|---|---:|---:|---:|
| **RTX 4060 Laptop, gated hybrid** | **162/164 (98.78%)** | **151/164 (92.07%)** | 1 |
| Server stock head, regraded alongside the laptop answers | 162/164 | 151/164 | 0 |
| Server stock head, original archive | 162/164 | 152/164 | 0 |

HumanEval/39 timed out on the server regrade. The laptop gained four strict passes and lost four against that regrade. Only 74 extracted solutions were identical. The hardware, serving software and reasoning limits differed. There was no full 164-task native laptop baseline. [Scoring, timing and memory summary](results/rtx4060_8gb_turbo/full164_humanevalplus_laptop.json)

| Laptop measurement | Tokens | Seconds | Weighted tok/s |
|---|---:|---:|---:|
| Decode after first emission | 57,436 | 1,876.963 | **30.60** |
| Complete requests including prefill and first batches | 58,579 | 2,295.188 | **25.52** |

The target accepted **39,685 of 89,265 proposals** over 5,951 drafted rounds (**6.67/15**) across lookup and DFlash-2. Sampled whole-device usage peaked at **7,897 of 8,188 MiB** and temperature reached 94 °C. CUDA reported zero free MiB on 71 tasks. All 164 finished in one process. The GPU also served desktop clients.

### Five short workloads at 16K

Each row measures 128 generated tokens for one prompt. Decode excludes prefill and the first emitting batch. The last column shows how many consecutive tokens matched native decoding in the two gated runs. The tool transcript was synthetic.

| Workload | Native tok/s | Ungated tok/s | Gated tok/s | Gated repeat tok/s | Matching prefix /128 |
|---|---:|---:|---:|---:|---:|
| Cold Python LRU | 17.59 | 35.94 | **32.69** | 31.46 | 123 / 123 |
| Tool transcript | 16.93 | 38.85 | **31.55** | 29.78 | 128 / 128 |
| Python file edit | 15.92 | 79.47 | **80.16** | 79.99 | 128 / 128 |
| JSONL rewrite | 16.53 | 100.01 | **96.76** | 92.86 | 128 / 128 |
| Creative prose | 16.28 | 10.81 | **15.14** | 14.53 | 113 / 49 |

Pooled gated decode reached 32.51 tok/s against 16.63 native. Prose remained slower than native. The gate tried suffix lookup first and DFlash-2 on misses. After three drafted rounds averaging fewer than 1.8 accepted tokens, the target took 16 single steps before a neural probe. [Five-workload summary](results/rtx4060_8gb_turbo/headswap_dflash2_5task.json)

### 96K Q4 with CPU lookup

The target allocated 98,304 positions. It retrieved **8/8 values** at four depths in a 92,639-token prompt. The cold first batch took **379.31 seconds**. Two rewrites then reused the same cached prefix. Both passed their output checks.

| Request | Prompt tokens | Cached | First batch s | Decode tok/s | Whole request tok/s | Check |
|---|---:|---:|---:|---:|---:|---|
| Retrieval | 92,639 | 0 | 379.314 | 29.402 | 0.269 | 8/8 values |
| Python edit | 92,845 | 92,416 | 3.697 | **58.28** | 29.245 | Passed |
| JSONL rewrite | 93,143 | 92,416 | 4.981 | **99.49** | 50.267 | 12/12 records |

The SAM and ranking tables used 171.609 MiB of host RAM. Zero VRAM refers to the proposer’s weights and cache. The GPU still verifies proposals. Peak device use was 7,200.62 MiB including setup and 7,102.62 MiB during requests. The 99.49 tok/s result covers one cached rewrite. [96K summary](results/rtx4060_8gb_turbo/96k_sam_turbo_laptop.json)

### Memory placement and package checks

- Windows 11 WDDM, RTX 4060 Laptop GPU, ExLlamaV3 1.7.6, PyTorch 2.9.0+cu128, batch one, Q4 global keys and values, 256-token prefill chunks and `EXL3_AUTOSPLIT_MARGIN_MB=32`. Timings include reasoning, formatting and sampled stops.
- Head Swap uses a 1-bit GPU screen to pick 256 tokens per position. The GPU rescores the union of the selected rows from 2,565.06 MiB of pinned FP16 host data. A shortlist can miss the native winner. Deduplication reduced verifier row requests by 47.61% at q=16 across the 164-task run.
- At 16K, the assistant used **439.14 MiB of resident weights plus 50 MiB of sliding-window rings**. The loader pinned `fc`, mapped additional trellises, set `EXL3_DFLASH2_HOST_CB=1` and mapped target input embeddings read-only. Decoder prefetch was off.
- The [0.1.0 wheel smoke test](results/rtx4060_8gb_turbo/wheel_gpu_smoke.json) matched stock top choices at q=1, 8 and 16 on nested prefixes of 16 activations. Four-layer prefetch completed 24 reads and reproduced four stock tokens. Head Swap reduced live PyTorch allocations by 480.82 MiB while driver-reported free memory fell by 2 MiB.
- The measured stack used a separate tuned tiled screen, finite exclusion mask and benchmark wrapper. The [reversible adapter](exl3_8gb_turbo/) and [standalone SAM runner](sam_turbo/) expose the components. Their defaults do not reproduce the combined 16K or 96K runs.

## Apples-to-Apples Sub-8 GB Rival Shootout

All models evaluated with identical GPU weight accounting (embeddings on CPU RAM, vision/metadata excluded), identical `20,470`-prediction WikiText-2 test chunks against the exact same BF16 teacher logits (`meta-models/Muse-Glimmer-1.5-30B`), and identical greedy `temp=0` `96K` `Q4` KV serving (`TabbyAPI@6c24cb59` + `ExLlamaV3 1.7.6` vs `llama.cpp` `fd36a77c`, `q4_0` KV, identical `muse.jinja` template). Raw receipts in [`results/shootout_8gb/`](results/shootout_8gb/).

| Model | GPU Weights (emb CPU) | Wiki2 KL ↓ | Wiki2 Top-1 vs BF16 ↑ | Wiki2 PPL ↓ | `HumanEval` Base (164) ↑ | `HumanEval+` Strict (164) ↑ | 90K Q4 Needle ↑ | Q4 KV Agent-24 (`low`) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Ours (`1.93 bpw SC-QAD` EXL3, `Q4` KV)** | **`6.285 GiB`** | **`0.3605`** | **`77.59%`** | `8.15` | **`162/164` (`98.8%`)** | **`152/164` (`92.7%`)** | **`8/8` (`20.7s`)** | **`17/24`** (`12/12` TB, `5/12` SWE, `153s`, `0` tool err) |
| Ours (`1.93 bpw SC-QAD` EXL3, `FP16` KV ctrl) | `6.285 GiB` | `0.3605` | `77.59%` | `8.15` | `159/164` (`97.0%`) | `149/164` (`90.9%`) | n/a | n/a |
| `verycoololiver` True-8GB GGUF (`7.50 GiB` disk) | `6.946 GiB` (`+709 MB`) | `0.3785` | `77.26%` | **`7.88`** | `155/164` (`94.5%`) | `146/164` (`89.0%`) | `8/8` (`28.3s`) | `16/24` (`9/12` TB, `7/12` SWE, `938s`, `5` tool err) |
| AtomicChat `7950` GSQ-RCO GGUF (`7.95 GB` disk) | `6.981 GiB` (`+747 MB`) | `0.4003` | `75.88%` | `8.42` | `154/164` (`93.9%`) | `145/164` (`88.4%`) | n/a | n/a |
| AtomicChat `7460` GSQ-RCO GGUF (`7.46 GB` disk) | `6.613 GiB` (`+352 MB`) | `0.5796` | `71.29%` | `9.54` | `149/164` (`90.9%`) | `138/164` (`84.1%`) | `8/8` (`27.3s`) | `14/24` (`9/12` TB, `5/12` SWE, `971s`, `7` tool err) |
| `Qwen3.5-9B` `Q4_K_M` GGUF (4-bit 9B rival) | `4.747 GiB` | n/a | n/a | n/a | `152/164` (`92.7%`) | `144/164` (`87.8%`) | `0/8` (`22.5s`) | `3/24` (`3/12` TB, `0/12` SWE, `364s`, `2` tool err) |

*Notes: `HumanEval+` uses pinned EvalPlus `v0.1.10`, greedy `temp=0`, `4,096` output cap, `reasoning_effort=low` (Qwen3.5 uses native thinking without effort levels; `1,045` mean tokens vs `346` for ours). `EXL3 Q4` KV had zero degradation vs `FP16` KV (`+1.83 pts` on both base and strict). Serving ran on 96 GB GPU for throughput across all 6 profiles; see real 8 GB hardware verification below.*

## Real Physical 8 GB GPU Verification (Windows 11 RTX 4060 Laptop)

Measured directly on an **NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB`)** running Windows 11 WDDM (no draft model, `embed_tokens` in CPU RAM, `52/52` decoder layers + `lm_head` on CUDA, `EXL3_AUTOSPLIT_MARGIN_MB=32`). Raw NVML logs in [`results/rtx4060_8gb/`](results/rtx4060_8gb/).

| Session (`1.93 bpw SC-QAD`, RTX 4060 Laptop 8 GB) | Prompt Tokens | KV Cache | NVML Peak VRAM | PyTorch Peak Alloc / Res | Prefill | Decode | Checks |
|---|---:|---|---:|---:|---:|---:|---|
| `16K` short session (`chunk=512`) | `2,048` | `Q4` | **`7,594 / 8,188 MiB`** | `6,929 / 7,040 MiB` | **`516.9 tok/s`** | **`17.4 tok/s`** | `52/52` CUDA layers |
| `32K` short session (`chunk=512`) | `2,048` | `Q4` | **`7,632 / 8,188 MiB`** | `6,989 / 7,078 MiB` | `52.8 tok/s` | **`17.9 tok/s`** | `52/52` CUDA layers |
| **Filled `32K` long session (`chunk=256`)** | **`31,744`** | **`Q4`** | **`7,958.7 / 8,188 MiB`** | **`6,958.5 / 7,004.0 MiB`** | **`335.0 tok/s`** | **`14.9 tok/s`** | **Needle @ 15.9K PASS, Coding PASS, 0 OOM** |

*Windows 11 WDDM vs Linux 8 GB note: Windows 11 desktop + WDDM reserves ~`1.06 GiB`, leaving `7,106 MiB` (`6.939 GiB`) free to PyTorch (`torch.cuda.mem_get_info`). Set `EXL3_AUTOSPLIT_MARGIN_MB=32` on Windows 8 GB cards so ExLlamaV3's default 256 MiB margin does not reject loads prematurely. On Windows 11 desktop 8 GB, **`32K` Q4 KV** is the verified all-VRAM ceiling (while `6.95+ GiB` GGUFs exceed `7,106 MiB` before KV cache); on headless Linux 8 GB without WDDM overhead, `~96K` Q4 KV fits.*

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
