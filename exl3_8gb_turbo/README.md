# Win8GB runner and reversible ExLlamaV3 adapters

The [public smoke receipt](../results/rtx4060_8gb_turbo/public_repro_smoke.json) covers the Python runner on Windows 11 WDDM, RTX 4060 Laptop 8 GB, driver 621.01 and one visible GPU. Run one command at a time in a fresh process. K=256 is approximate. Use it for unfiltered greedy decoding only. The first call can spend tens of seconds in compilation. Linux GPU and TabbyAPI integration for this pair remain unverified.

## Windows setup

From the repository root in PowerShell, use 64-bit CPython 3.12 (tested 3.12.10), a CUDA 12.8 compatible NVIDIA driver, and the matching prebuilt engine and Torch. The engine is pinned to 1.7.6 including its internal cache and generator interfaces. GPU 0 must be the only visible GPU. Allow space for both models, Torch and compilation caches.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
$wheel = 'exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-win_amd64.whl'
Invoke-WebRequest "https://github.com/turboderp-org/exllamav3/releases/download/v1.7.6/$wheel" -OutFile $wheel
if ((Get-FileHash $wheel).Hash -ne 'eb52c9dd5a4553723f6d9523723ae38229557fa12e1f98344d0b98a08aa4bf2b') { throw 'Wrong engine wheel' }
python -m pip install ".\$wheel" "triton-windows>=3.5,<3.6" nvidia-ml-py huggingface-hub "jinja2>=3.1.6"
python -m pip install --no-deps .\exl3_8gb_turbo
python -I -c "import exl3_8gb_turbo.cli, torch; from exllamav3.ext import exllamav3_ext; print(torch.__version__, torch.cuda.get_device_name())"
hf download yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw --revision 0bc142747684febb100fe0488ad5bbdb05c5d866 --local-dir models/target --exclude "results/*"
hf download yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB --revision 91ea6e3cd13b46b3e341a379e0127ff8f66db5e9 --local-dir models/draft
```

The revisions pin the measured model files. Get the runner and current documentation from this checkout. The package build metadata is inside `exl3_8gb_turbo`. The no-dependencies install assumes the preceding steps succeeded. For the installed copy instead of source resolution, add `-I` before `-m` in the commands below.

## Run

```powershell
python -m exl3_8gb_turbo.cli --mode stock --verify-weights --output stock.json
python -m exl3_8gb_turbo.cli --mode dflash2 --prompt "Return a single Python function that adds two integers."
python -m exl3_8gb_turbo.cli --mode dflash2 --output short.json
python -m exl3_8gb_turbo.cli --mode long96k --output long.json
```

- **stock** runs the stock `Generator` with no drafter. It compares a 16-ID greedy native prefix with a second full job through `HeadSwapLMHead`, including the stock first-step validity check. A mismatch fails that test. `--verify-weights` hashes both target shards and the tokenizer. DFlash-2 always checks its shard. Use `--target` and `--draft` to change directories.
- **dflash2** without a prompt performs one 48-ID warmup then five forced 128-ID prefixes. `--prompt` instead renders `chat_template.jinja` from the target (the pinned Muse template), with a single BOS, low effort and fixed date 2026-12-28. `encode_special_tokens=True` and `add_bos=False` preserve delimiters. The job stops on `<|eot|>` (200008) and prints only the user-directed answer plus metrics. The runner closes the generator even on errors. Increase `--max-tokens` if a response truncates. See [evaluation instructions](../REPRO.md) for all 164 tasks.
- **long96k** requires only the target. It builds the four-depth archive, replaces the idle 16K cache with 98,304 Q4 positions (351 MiB global, 97.5 MiB recurrent), warms q=1/4/8/16 and shares one generator across retrieval, Python edit and JSONL. It sets a 1 GiB recurrent checkpoint budget and a 15,360-token prefill interval. Each job gets a fresh adaptive CPU suffix proposer. The default uses live history only. For the earlier frozen-corpus experiment build [SAM Turbo](../sam_turbo/) and add `--bank-dir sam_turbo` from this checkout with `zstandard` installed. The neural draft stays unloaded. `--save-answers answers` creates a new local directory. Check the strict value count, cache reuse, edit structure and exact JSONL match in the report. The runner never executes generated Python. The original edit test is recorded in the [96K summary](../results/rtx4060_8gb_turbo/96k_sam_turbo_laptop.json).
- Reports contain timing, sampled whole-device NVML peaks, cache counters and SHA-256 digests of compact JSON ID arrays. Decode excludes prefill and the first emitting batch. Request rates include both. Short workloads force all 128 IDs. Long jobs and chat stop at end of turn. Sampling can miss transient peaks.

## Placement and memory

The CLI sets `EXL3_AUTOSPLIT_MARGIN_MB=32` and `EXL3_DFLASH2_HOST_CB=1` before engine import and load. The margin is an admission setting. Host selector tables default on in 1.7.6. Other recorded settings are `EXL3_QC_STAGING=0`, `EXL3_INT8_SLICE_N=384` and `EXL3_PREFILL_SUB_CHUNK=128`. No isolated speedup is attributed to these settings.

The 16K loader uses one slot, Q4 global K/V, history 32 and 256-token prefill chunks. Disk embedding mode is replaced by a checked read-only file view because the asynchronous Windows reader failed in an earlier long run. The GPU reconstructs a 2,565.06 MiB FP16 host table. The CLI releases the packed head, validates tiled scores bitwise at q=1/4/8/16 and turns off decoder prefetch. The tuned kernel uses NVRTC supplied with Torch or CUDA. No nvcc executable is needed. If NVRTC is absent, `auto` uses the slow PyTorch reference screen. Force it with `--backend torch` or require CUDA kernels with `--backend tiled`. The engine itself still needs CUDA. The reference screen uses different reductions and can produce different IDs. Its speed is unverified.

The draft loader disables reconstruction and the tensor arena. Host selectors leave 660.95 MiB of draft weights on device. Mapping `fc` removes 105.625 MiB. Mapping the first MLP's three trellises and four convolution projections in blocks 0 and 1 removes another 116.1875 MiB. Callbacks run between module loads and refresh the fused MLP handles. That leaves **439.14 MiB plus 50 MiB of rings**. The earlier full run added 500.71 MiB of live PyTorch allocations across draft load. Host head rows and mapped draft data total 2,984.19 MiB before the 2.69 GB embedding view, OS and runtime. An earlier decode used PCIe Gen4 ×8.

The machine had about 16 GiB system memory. Free host RAM before and after each load appears in the smoke report. The 164-task run used `EXL3_HOST_MEM_RESERVE_MB=1536`. The earlier reversible wheel test hit this guard and completed at 1024. The current CLI honors the engine's reserve unless explicitly changed by the caller. The new smoke used 512 MiB for stock and 96K, and 256 MiB for DFlash-2, after the 1,024 MiB stock and 512 MiB draft attempts hit the guard. These are process-local observations. Free host memory first if the guard trips. A smaller reserve leaves less room for the desktop and can cause paging. Never infer usable WDDM headroom from a drop in PyTorch allocations alone.

The hybrid gate tries a qualifying 15-token suffix before neural work. A rolling mean below 1.8 accepted proposals across the last three drafted rounds from either source triggers 16 screened single steps. The gate buffers five sets of committed states, flushes them into draft KV together and forces a neural probe. Setting the stock hybrid width alone changes the order of work.

## Reversible adapter API

`attach(model)` on an already loaded, idle model defaults to the full mapped head. It keeps the original trellis for restoration. The CLI deliberately frees it instead. The older [0.1.0 smoke](../results/rtx4060_8gb_turbo/wheel_gpu_smoke.json) checked compact activations and resident prefetch. Use the current stock job test for screened generation.

### Which mode to use

| Mode | Target | Draft | Additional locked host weights before decoder staging |
|---|---|---|---:|
| `resident` | Original resident head | Original resident head | 0 MiB |
| `exact` (default) | Full, mapped original 4-bit head | Same | 641.47 MiB |
| `draft` | Full, mapped original 4-bit head | K=256 only on marked DFlash-2 raw calls | 3,206.53 MiB |
| `screen` | Approximate K=256 | Approximate K=256 | 3,206.53 MiB |

**Start with `resident` and `prefetch=4` when latency matters.** A mapped full head exchanges VRAM for substantial PCIe latency. It reads the full trellis and can be much slower than resident scoring. The screen retains that mapped trellis for reference, fallback and restoration. Its extra 2,565.06 MiB of FP16 host rows and 161.09 MiB of GPU signs and scales enable selective rescoring. The initial resident load must already fit. Free VRAM after attachment depends on allocator granularity, model loading, caches and driver reservations.

**Exact** means the stock head on the same hidden input, batch shape and engine settings. The adapter checks every output bit on seeded inputs at q=1,4,8,16 before and after mapping. It aborts installation if a probe fails. This check covers the head only. Different decoder passes or verification widths can produce different hidden inputs and winners. For full-target speculative verification keep `resident`, `exact` or `draft`. The last mode requires DFlash-2's anchor and raw-logit flags. Keep the engine's own sparse head disabled.

**Screen** uses a one-bit sign projection and FP32 accumulation over reconstructed FP16 rows. Only the K selected columns per position survive. A shortlist can omit the best output, and rescore rounding can change a near tie. Use this mode only for explicitly approximate, unfiltered greedy decoding. Sampling, top-p, repetition penalties, structured decoding, log probabilities and lossless target verification require a full head. Choose `attach(model, mode="screen", k=256, prefetch=4)` for the experimental combination. The adapter handles one sequence of 1–16 head queries. Larger forwards fall back to the mapped head.

The CUDA path loads NVRTC from the local torch or CUDA installation and compiles for the active device. It needs no compiler executable. Runtime execution requires matching driver and NVRTC support. Disk-backed embeddings can reduce host pressure. Leave system RAM for the engine reserve, CUDA staging and the operating system. On Linux check the process's locked-memory allowance if registration fails. On Windows check free memory and the process commit limit.

### Decoder prefetch

| `prefetch` | Zero-based MLP down projections | Host payload per target pass | Device slots | Nominal reduction |
|---|---|---:|---:|---:|
| 0 | Off by default | 0 | 0 | 0 |
| 4 | 0, 14, 28, 40 | 126.75 MiB | 31.69 MiB | 95.06 MiB |
| 7 | 0, 7, 14, 20, 28, 36, 44 | 221.81 MiB | 31.69 MiB | 190.13 MiB |
| 18 | Every third from 0 through 51 | 562.45 MiB | 79.22 MiB | 483.23 MiB |

The ring verifies every staged byte before use. A copy stream uploads the next owner only after the previous whole block releases its slot. A ready event protects the next read. One verification block pays one set of decoder transfers. Throughput depends on overlap, thermals and PCIe bandwidth.

Use one model worker, a single compute stream and complete ordered target passes. Avoid concurrent jobs, changed streams, outer CUDA graph capture, independent layer calls, runtime LoRA changes and weight rewriting. The optional block hook temporarily wraps the engine class and dispatches by instance identity to preserve fused residuals. Only one prefetch installation can run in a process. An interrupted or out-of-order block disables further staged execution. Stop serving and close or unload the installation before restarting.

Use `turbo.close()` on an idle model to restore all bindings. Release extra allocations first so the original resident weights fit. If restoration runs out of memory, free the extra allocations and retry close. For final shutdown `turbo.unload()` unloads the model directly, avoiding a resident reload. Do not unload the model independently while the adapter is active.

### TabbyAPI

TabbyAPI loads a separate draft before the target in the pinned backend. A post-warmup hook cannot fix an earlier placement failure. The [example presets](../configs/) do not implement Win8GB. Use the Python CLI for these experiments.

### Optional SAM proposals

For a standalone synchronous generator, create it with `**GENERATOR_OPTIONS` in place of its batch and draft options. Reserve at least 15 tokens of recurrent history. The ranker reads committed history and a live suffix match. A compatible engine corpus is optional. The engine owns verification, acceptance and rollback.

```python
from exllamav3 import Generator, GreedySampler, Job
from exl3_8gb_turbo import GENERATOR_OPTIONS, attach_sam

gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=256,
                **GENERATOR_OPTIONS)
job = Job(input_ids=input_ids, max_new_tokens=64, sampler=GreedySampler())
proposal = attach_sam(job)
try:
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        for event in gen.iterate():
            consume(event)
finally:
    gen.close()
    proposal.close()
```

Here `input_ids` is a contiguous CPU long tensor with shape [1, length] and `consume` is the application's event handler. Use a fresh job and ranker per request. A [frozen frequency ranker](../sam_turbo/) can be supplied with `ranker_factory=lambda: Ranker(index)` if available. The included live ranker has no bundled corpus or static counts. Widths are 0, 3, 7 or 15 proposals. Use unfiltered append-only jobs without requeue, forced tokens or a neural draft model on this hook.

### Verification and reproducibility

With a screened installation, `turbo.swap.compact(x, params)` returns per-query IDs, values and union size. The CUDA kernel computes a q by U matrix, reading each of the U unique FP16 rows once into shared memory. An inverse gather excludes tokens that belong only to other queries. Screened greedy target calls fill only excluded and padded positions with −65,504. Genuine non-finite retained scores remain visible to the engine. Draft-only raw projections retain their negative-infinity mask. Cutoff ties and compact argmax ties favor the smaller vocabulary ID. Raw logits and bypassing pre-scale are independent flags.

For an exact compact result use `turbo.swap.stock_topk(x, params)` in a mapped mode. This evaluates the full native head first. For diagnosis use `turbo.swap.audit(x, params, control_x=baseline_x)` in a screened mode. Pass normalized inputs at the first differing decision under the same prefix. This returns aggregate counts for native winner changes, missing winners and rescore flips. It writes no files.

From the repository root install pytest and run `python -m pytest -q`. The CPU benchmark requires NumPy, about 2.6 GiB of temporary disk and a local safetensors shard containing the 4-bit output projection. Supply a trusted local torch archive with normalized FP16 `x` shaped [1, positions, 6656], optional stock `winner` and `top` tensors, and the length of each contiguous sequence in multiples of 16. The following command assumes an installed package.

```sh
python -m exl3_8gb_turbo.benchmarks.union HEAD_SHARD STATES --lengths 224 128 224
```

The example results cover 576 positions from three sequences. At q=8 the average was 1,494.88 unique rows, and at q=16 it was 2,502.03. Payload fell by 27.01% and 38.92% respectively. These are counts from CPU reconstruction. These counts do not measure physical PCIe traffic. CPU timings exclude screening and the reference calculations.

Licensed under Apache-2.0. External engine and checkpoint licenses remain separate.
