# Muse Glimmer 1.5 30B · EXL3 for a single GPU

On a Windows 11 RTX 4060 Laptop GPU with 8 GB, the [SC-QAD 1.93 bpw target](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw) ran in two configurations. At **16K**, the [Python runner](exl3_8gb_turbo/) combines an approximate output head, suffix lookup and the [Win8GB DFlash-2 assistant](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB). At **96K**, the runner uses CPU suffix proposals with the assistant unloaded. TabbyAPI integration for the pair is unverified on both Windows and Linux.

## Quick start on Windows

Use the [Windows setup](exl3_8gb_turbo/README.md) for the matching CPython 3.12 x64, CUDA 12.8, Torch 2.9.0, ExLlamaV3 1.7.6 wheel and dependencies. From the [source repository](https://github.com/Yash456k/Muse-Glimmer-1.5-30B-EXL3-ToolCal) root, install the package in its subdirectory and download the pinned inputs.

```powershell
python -m pip install --no-deps .\exl3_8gb_turbo
hf download yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw --revision 0bc142747684febb100fe0488ad5bbdb05c5d866 --local-dir models/target --exclude "results/*"
hf download yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB --revision 91ea6e3cd13b46b3e341a379e0127ff8f66db5e9 --local-dir models/draft
python -m exl3_8gb_turbo.cli --mode stock --output stock.json
python -m exl3_8gb_turbo.cli --mode dflash2 --output short.json
python -m exl3_8gb_turbo.cli --mode long96k --output long.json
```

Run each mode in its own process. For one chat request add `--prompt "Write a Python function that adds two integers."` to the DFlash-2 command. The [reproduction guide](REPRO.md) separates laptop evaluation, a frozen [SAM Turbo](sam_turbo/) option and the Linux server experiments.

### Public package smoke

The [public package run](results/rtx4060_8gb_turbo/public_repro_smoke.json) used the installed wheel's package files and the existing model weights. On an edit prompt, the screened head passed the stock generator's first-step finite check and matched the first 16 native greedy IDs. This is a sample of agreement. A K=256 shortlist can miss the native winner.

| New 128-ID prefix | Decode tok/s | Request tok/s |
|---|---:|---:|
| Cold Python LRU | 35.80 | 5.42 |
| Synthetic tool transcript | 35.44 | 11.49 |
| Python file edit | 93.71 | 51.36 |
| JSONL rewrite | 119.74 | 9.70 |
| Creative prose | 16.68 | 15.95 |

The 16K run peaked at 7,445.33 MiB whole-device NVML. The LRU first batch took 20.16 s. First batches, including any compilation and prefill, can dominate short requests. Four of the five prefixes matched the earlier gated run exactly. Prose diverged. The gate completed fallback and neural recovery on prose. The separate chat check rendered the pinned template and stopped on ID 200008.

With **96K Q4 and live CPU suffixes only**, retrieval scored **8/8** at 92,639 prompt tokens after a 396.07 s cold first batch. The edit and JSONL each reused 92,416 IDs. They reached 58.24 and 92.46 tok/s decode, or 29.91 and 48.29 for the whole requests. All three decoded texts matched the earlier frozen-bank outputs. Peak sampled use was **7,200.62 MiB** including setup.

These are new smoke tests. The 164-task scores below come from the earlier benchmark. Two initial loads stopped at the host-memory guard. The successful smoke used process-local reserves of 512 MiB for stock and 96K, 256 MiB for DFlash-2. These settings left little host headroom and are not general recommendations.

## Earlier laptop measurements

### All 164 coding tasks at 16K

One greedy completion per problem, low reasoning effort and a 4,096-token cap. Strict HumanEval+ requires passing both the base and additional tests. EvalPlus used the HumanEvalPlus v0.1.10 dataset.

| Answers | HumanEval base | Strict HumanEval+ | Truncated |
|---|---:|---:|---:|
| **RTX 4060 Laptop, gated hybrid** | **162/164 (98.78%)** | **151/164 (92.07%)** | 1 |
| Server stock head, regraded alongside the laptop answers | 162/164 | 151/164 | 0 |
| Server stock head, original archive | 162/164 | 152/164 | 0 |

The laptop's 16K is cache capacity. Grading ran on a separate Linux host. The server requested a 1,024-token reasoning budget with four concurrent slots. The direct laptop job had no separate reasoning cap. User messages and reported token counts matched. Complete rendered server IDs were unavailable. Laptop task 145 alone truncated. The server regrade recorded an additional-test failure on task 39. A separate diagnostic reproduced a four-second input timeout on `prime_fib(12)`. Only task 163 carried a suite-level timeout in all three sets. The laptop gained four strict passes and lost four against the regrade. Just 74 extracted programs were identical. [Scoring summary](results/rtx4060_8gb_turbo/full164_humanevalplus_laptop.json) · [Task ledger](results/rtx4060_8gb_turbo/tasks.csv)

| Laptop measurement | Tokens | Seconds | Weighted tok/s |
|---|---:|---:|---:|
| Decode after first emission | 57,436 | 1,876.963 | **30.60** |
| Complete requests including prefill and first batches | 58,579 | 2,295.188 | **25.52** |

The target accepted **39,685 of 89,265 proposals** over 5,951 drafted rounds (**6.67/15**) across lookup and DFlash-2. Sampled whole-device usage peaked at **7,897 of 8,188 MiB** and temperature reached 94 °C. CUDA reported zero free MiB on 71 tasks. All 164 finished in one process. The GPU also served desktop clients.

The generation loop took 38m25s including checkpoints and peaked at **94°C**. The complete invocation took 39m25s. Weighted request throughput excludes setup, checkpoints and grading. Timing counts reasoning, formatting and sampled stops. The native laptop control covered only ten paired tasks at **15.32 tok/s** decode. There is no measured full-suite speedup. [Temperature and clock samples](results/rtx4060_8gb_turbo/device_samples.csv)

### Five short workloads at 16K

Each row measures 128 generated tokens for one prompt. Decode excludes prefill and the first emitting batch. The last column shows how many consecutive tokens matched native decoding in the two gated runs. The synthetic transcript made no live tool calls. No early stop was used. The passes ran in fixed order with changing clocks and a shared desktop. Both gated passes ran in one process.

| Workload | Native tok/s | Ungated tok/s | Gated tok/s | Gated repeat tok/s | Matching prefix /128 |
|---|---:|---:|---:|---:|---:|
| Cold Python LRU | 17.59 | 35.94 | **32.69** | 31.46 | 123 / 123 |
| Tool transcript | 16.93 | 38.85 | **31.55** | 29.78 | 128 / 128 |
| Python file edit | 15.92 | 79.47 | **80.16** | 79.99 | 128 / 128 |
| JSONL rewrite | 16.53 | 100.01 | **96.76** | 92.86 | 128 / 128 |
| Creative prose | 16.28 | 10.81 | **15.14** | 14.53 | 113 / 49 |

Ungated was faster on LRU and the transcript. Pooled gated decode reached 32.51 tok/s against 16.63 native. Prose remained slower than native. The gate tried suffix lookup first and DFlash-2 on misses. After three drafted rounds averaging fewer than 1.8 accepted tokens, the target took 16 single steps before a neural probe. [Five-workload summary](results/rtx4060_8gb_turbo/headswap_dflash2_5task.json)

### 96K Q4 with CPU lookup

The original frozen SAM Turbo 150 run allocated 98,304 positions. It retrieved **8/8 values** at four depths in a 92,639-token prompt. The cold first batch took **379.31 seconds**. Two rewrites then reused the same cached prefix. Both passed their output checks.

| Request | Prompt tokens | Cached | First batch s | Decode tok/s | Whole request tok/s | Check |
|---|---:|---:|---:|---:|---:|---|
| Retrieval | 92,639 | 0 | 379.314 | 29.402 | 0.269 | 8/8 values |
| Python edit | 92,845 | 92,416 | 3.697 | **58.28** | 29.245 | Passed |
| JSONL rewrite | 93,143 | 92,416 | 4.981 | **99.49** | 50.267 | 12/12 records |

The SAM and ranking tables used 171.609 MiB of host RAM. Zero VRAM refers to the proposer’s weights and cache. The GPU still verifies proposals. Peak device use was 7,200.62 MiB including setup and 7,102.62 MiB during requests. The 99.49 tok/s result covers one cached rewrite. [96K summary](results/rtx4060_8gb_turbo/96k_sam_turbo_laptop.json)

The short and cached rewrite rows use the same 12-record input in two contexts. Short JSONL timed 113 IDs over 1.168 s (96.76 decode, 34.82 whole request). Cached JSONL timed 504 IDs over 5.066 s (99.49 decode, 50.27 whole request). The edit suffix was also reused. Only the long requests received full-output checks. These are individual examples.

### Memory placement and package checks

- Windows 11 WDDM, RTX 4060 Laptop GPU, ExLlamaV3 1.7.6, PyTorch 2.9.0+cu128, batch one, Q4 global keys and values, 256-token prefill chunks and `EXL3_AUTOSPLIT_MARGIN_MB=32`. Timings include reasoning, formatting and sampled stops.
- Head Swap uses a 1-bit GPU screen to pick 256 tokens per position. The GPU rescores the union of the selected rows from 2,565.06 MiB of pinned FP16 host data. A shortlist can miss the native winner. Deduplication reduced verifier row requests by 47.61% at q=16 across the 164-task run.
- At 16K, the assistant used **439.14 MiB of resident weights plus 50 MiB of sliding-window rings**. The loader pinned `fc`, mapped additional trellises, set `EXL3_DFLASH2_HOST_CB=1` and mapped target input embeddings read-only. Decoder prefetch was off.
- The [0.1.0 wheel smoke test](results/rtx4060_8gb_turbo/wheel_gpu_smoke.json) matched stock top choices at q=1, 8 and 16 on nested prefixes of 16 activations. Four-layer prefetch completed 24 reads and reproduced four stock tokens. Head Swap reduced live PyTorch allocations by 480.82 MiB while driver-reported free memory fell by 2 MiB.
- Reversible 0.1.0 checked activations only for the screen. The current CLI releases the packed head, masks excluded logits with −65,504 and uses a tiled sign projection. [Screen timings](results/rtx4060_8gb_turbo/screen_profile.json)

## Server comparison under a weights-only budget

**RTX PRO 6000 Blackwell 96 GB, four 98,304-token slots.** All rival timing and scores come from this server experiment. No rival was timed on the laptop. GPU weights exclude host embeddings, vision, metadata and padding. Even the EXL3 Q4 server started at 9,115 MiB whole-device. These results cannot establish one-slot runtime fit on 8 GB.

| Profile | GPU weights GiB | Wiki KL | Top-1 | PPL | Base /164 | Strict /164 | 90K strict fields | Retrieved values | Agent /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SC-QAD EXL3 Q4 KV | 6.285 | 0.3605 | 77.59% | 8.15 | 162 | 152 | 8/8 | 8/8 | 17 |
| SC-QAD EXL3 FP16 KV | 6.285 | 0.3605 | 77.59% | 8.15 | 159 | 149 | — | — | — |
| Oliver True-8GB GGUF | 6.946 | 0.3785 | 77.26% | 7.88 | 155 | 146 | 8/8 | 8/8 | 16 |
| AtomicChat 7950 GGUF | 6.981 | 0.4003 | 75.88% | 8.42 | 154 | 145 | — | — | — |
| AtomicChat 7460 GGUF | 6.613 | 0.5796 | 71.29% | 9.54 | 149 | 138 | 8/8 | 8/8 | 14 |
| Qwen3.5-9B Q4_K_M | 4.747 | — | — | — | 152 | 144 | 0/8 | 8/8 | 3 |

**Qwen3.5-9B retrieved 8/8 values and scored 0/8 under strict JSON keys.** It returned `S25`, `S50`, `S75` and `S90` where the scorer expected `25`, `50`, `75` and `90`. The retrieved-values column is a post hoc check stripping only the station prefix. [Parsed response and expected pairs](results/shootout_8gb/needle-qwen.json)

The Muse WikiText-2 runs share 20,470 prediction positions and ten BF16 reference hashes. GGUF used F16 KV and EXL3 used independent prefills without persistent KV. Both EXL3 rows reuse the same Wiki measurement. The separate engine `model_diff` pipeline measured 77.50% top-1. Qwen used its native template, tokenizer and thinking mode. Prompts were calibrated per profile. Needle times include calibration, tokenization and generation. Serving used TabbyAPI and llama.cpp with different Q4 formats plus an EXL3 FP16 control.

With HumanEvalPlus v0.1.10 and EvalPlus `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e`, Q4 gained three net passes over FP16 on each suite (+1.83 points). Strict gained 76, 95, 116 and 118 and lost 97. One greedy run cannot establish equivalence. Oliver had lower Wiki PPL and passed 7/12 SWE tasks versus 5/12 for EXL3. Average generated tokens per agent task differed (1,769 EXL3, 6,772 Oliver). Agent time includes those behavioral differences. [Protocol, budgets and timing summaries](results/shootout_8gb/SHOOTOUT_SUMMARY.md)

## Stock head on Windows 11

With all 52 decoder layers and the head on CUDA, host embeddings and no draft, 32K was the largest successful Q4 cache in this [Windows sweep](results/rtx4060_8gb/rtx4060_8gb_sweep.json). The same sweep flagged 48K, 64K and 96K Q4 and 16K FP16 as insufficient. The 7,106 MiB initially free describes one desktop state. The separate Linux 131K Q4 test reached 8.0547 GiB process use and failed its 8 GiB gate. A 96K stock Linux fit on 8 GB is an estimate.

| Q4 capacity | Prompt | NVML peak MiB | Prefill tok/s | Decode tok/s | Check |
|---|---:|---:|---:|---:|---|
| 16K | 2,048 | 7,594 | 516.9 | 17.4 | Short generation |
| 32K | 2,048 | 7,632 | 52.8 | 17.9 | Short generation |
| 32K | 31,744 | 7,958.7 | 335.03 | 14.91 | Passcode at token 15,861 retrieved |

The [filled receipt](results/rtx4060_8gb/rtx4060_8gb_filled32k.json) records `needle_pass=true` and `coding_pass=false`. The earlier sweep summary incorrectly marked both true. A [separate palindrome check](results/rtx4060_8gb/rtx4060_8gb_coding32k.json) passed but lacks prompt length, cache position and run identity. Output continued beyond the turn marker. A successful filled-context coding check remains unproven.

## Release Comparison

| Release | Avg bpw | GPU Weights | Disk Size | OpenEvals 262K Est. | Wiki2 PPL | Wiki2 KL (med / mean) | Wiki2 Top-1 | Agent-24 (`2K` / `4K` / TabbyAPI `xhigh`) | DFlash-2 Agentic Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SC-QAD 1.93 bpw (Recommended)** | 1.93 | **6.75 GB** | 10.41 GB | **11.85 GB** | **8.15** | **0.143 / 0.361** | **77.50%** | 18/24 / 21/24 / **23/24** | **248.2 tok/s (2.36x)** |
| SC-ToolCal 1.88 bpw (Ultra-compact) | 1.88 | 6.59 GB | 10.25 GB | 11.69 GB | 8.58 | 0.209 / 0.459 | 74.42% | 19/24 / n/a / n/a | 222.2 tok/s (2.11x) |

*Agent-24 is an internal benchmark (12 terminal + 12 DeepSWE tasks). `2K`/`4K` runs use greedy `temp=0`, 32K ctx, `reasoning_effort=low`, ExLlamaV3 + DFlash-2. The TabbyAPI `xhigh` run matches OpenEvals's profile (`TabbyAPI 6c24cb59`, `ExLlamaV3 1.7.6`, 4 slots, 262K FP16 KV, `temp=1.0`, `top_k=20`, `32K` output cap, no drafter). Not official OpenEvals scores. BF16 teacher WikiText-2 PPL is `6.04`.*


The 17/24, 21/24 and 23/24 Agent results used different output caps, caches, draft settings and sampling. The 23/24 validation also recorded one heuristic reasoning-pattern flag. The DFlash-2 rates in this release table use Honkware on Blackwell.

## SC-QAD training and validation

The decoder trellis averages **1.92646 bpw**. The separate output head uses four bits and the input embedding is BF16. The GPU weight budget is 6,748,551,556 bytes. The 11.85 GB OpenEvals estimate at 262K excludes a separate draft. The 10.41 GB checkpoint includes other tensors.

Stage A used a 40/60 blend of general and Harmony tool-calling sensitivity, a `mul1` codebook, a 4-bit vision tower and a 3-bit floor for 65 global NoPE projections. Stage B trained existing scales and norms against the BF16 teacher using KL and JSD over 2,097,152 tokens in 128 steps. The [export check](results/qad/export_integrity.json) found zero bytes added and no digest differences across 720 trellises, 1,718 vision tensors and four frozen head tensors.

The [QAD corpus scan](results/qad/leak_audit.json) included all 164 HumanEval tasks. Filters used case-folded ten-word and thirteen-code-token matches, selected five-word phrases, entry points, benchmark IDs and repository exclusions. The decoded audit passed and found no train/validation shingle overlap. These checks cover the sampled QAD corpus only. Base pretraining exposure remains unknown. [Allocation and held-out metrics](results/qad/validation.json)

### SC-QAD 1.93 bpw vs Stage A PTQ (`6.75 GB` GPU)

- **WikiText-2 (`model_diff.py -r 10 -l 2048`):** KL mean `0.419 -> 0.361` (**-14.0%**), KL median `0.187 -> 0.143` (**-23.5%**), PPL `8.48 -> 8.15`, Top-1 `75.46% -> 77.50%` (**+2.04 pts**).
- **4-Domain Held-Out OOD Val (`131K` tokens):** All-token KL `0.2934 -> 0.2219` (**-24.4%**), Assistant KL `0.0955 -> 0.0667` (**-30.1%**), High-entropy Top-1 `57.30% -> 66.00%` (**+8.70 pts**; code `+10.85 pts`), Harmony special-token Top-1 `90.46% -> 95.57%` (**+5.11 pts**).
- **Internal Agent-24 (`2,048` max tok/turn):** `16/24` (`12/12` TB, `4/12` SWE, `125.3 tok/s`, 3 `length` cutoffs) -> **`18/24`** (`12/12` TB, `6/12` SWE, `137.9 tok/s`, 1 `length` cutoff, 0 tool errors).
- **Internal Agent-24 (`4,096` max tok/turn):** `20/24` (`12/12` TB, `8/12` SWE, `140.3 tok/s`, 1 tool error) -> **`21/24` (`87.5%`)** (`12/12` TB, `9/12` SWE, `142.9 tok/s`, 5.62 avg turns, 0 tool errors, 0 parse errors, 0 cutoffs).
- **OpenEvals-Style TabbyAPI Validation (`TabbyAPI@6c24cb59` + `ExLlamaV3 1.7.6`, 4 x 262K FP16 KV slots, `xhigh`, `temp=1.0`, `top_k=20`, `32K` output cap, no drafter):** **`23/24` (`95.8%`: `12/12` TB, `11/12` SWE)**, **`0` unknown tool calls**, `1` bad tool arg, mean `12,229` output tokens (`8,615` reasoning), `2.40 min/task`. **4/4** concurrent two-turn needle retrieval across `65,745` to `131,596` prompt tokens. `20.54 GiB` startup / **`21.05 GiB`** peak 4-slot VRAM on RTX PRO 6000 Blackwell. Native tool probes passed at both `top_k=20` and `top_k=64`.
- **Memory with host embeddings and no draft**
  - The Linux 16K FP16 probe recorded 6.74 GiB allocated, 7.35 GiB peak allocated and 7.51 GiB reserved. The Windows stock sweep flagged this profile as insufficient.
  - The [Linux 131K Q4 probe](results/filled_vram_qad_675gb.json) retrieved the needle at 8.0547 GiB process use, beyond the 8 GiB gate.

### DFlash-2 Speculative Decoding (`SC-QAD 1.93 bpw`)

The server benchmark used `exllamav3 eval/spec_decode.py -cs 65536 -tokens 512` (greedy) with [`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw) on RTX PRO 6000 Blackwell.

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

The 262,144-position Q4 profile is experimental. The allocation probe recorded **7.26 GiB allocated, 7.88 GiB peak allocated and 8.0352 GiB PyTorch reserved** (7.2636 and 7.8769 before rounding). Its heuristic allowed up to 8.05 GiB reserved. A filled physical 8 GB run remains unverified.


- **Footprint:** `5.92 GB` text decoder (`1.88 bpw`) + `0.67 GB` `lm_head` (`4 bpw`, H4) = **`6.59 GB` GPU weights** (`10.25 GB` on disk with `2.69 GB` BF16 `embed_tokens` and `0.97 GB` 4-bit vision tower).
- **Calibration:** `224 x 2048` interleaved self-sampled general + multi-turn Harmony tool-calling trajectories (`0` fallbacks).
- **Internal Agent-24 (`2,048` max tok/turn):** `19/24` (`11/12` TB, `8/12` DeepSWE, `0` tool errors, `0` bad args, `135.2 tok/s`), up from `13/24` on the `1.85 bpw` general-only ablation.
- **WikiText-2 (`10 x 2048`):** PPL `8.58`, Top-1 `74.42%`, KL median `0.209` / mean `0.459` / p90 `1.041`.
- **DFlash-2:** Agentic code `105.49 -> 222.17 tok/s` (`2.11x`), Agentic curl `104.06 -> 165.94 tok/s` (`1.59x`).

## TabbyAPI profiles and other downloads

The [server reproduction](REPRO.md) uses TabbyAPI `6c24cb59` with ExLlamaV3 1.7.6. For the [example configurations](configs/), launch from the directory containing `./models` and use the exact model names in the YAML. If using the quick-start download directories, adjust the YAML names to match them. These examples are pending hardware validation.

- [Windows stock starting point](configs/tabbyapi_8gb_qad_193bpw.yml) uses one 16K Q4 slot, 256-token chunks and drafting disabled.
- [Experimental ToolCal capacity probe](configs/tabbyapi_8gb_262k.yml) requests 262K Q4 on the [1.88 bpw sibling](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-ToolCal-1.88bpw). PyTorch reserved 8.0352 GiB.
- The [QAD](configs/tabbyapi_12gb_qad_193bpw_dflash2.yml) and [ToolCal](configs/tabbyapi_12gb_dflash2.yml) FP16 examples load Honkware. Capacity at 12 GB with the separate draft is unverified. OpenEvals estimates exclude draft memory and the 21.05 GiB four-slot measurement used no draft.

## Credits and license

Meta provided the [base model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [five-layer assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). [ExLlamaV3](https://github.com/turboderp-org/exllamav3) supplies the runtime and quantization engine. The [leaderboard request](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions/94) is separate from the internal tests. See [Apache License 2.0](LICENSE) and the [Muse usage policy](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw/blob/main/USAGE_POLICY.md).
