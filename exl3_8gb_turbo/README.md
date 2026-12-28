# exl3_8gb_turbo

Single-GPU inference adapters for **ExLlamaV3 1.7.6** and the [Muse Glimmer 1.5 30B SC-QAD 1.93 bpw target](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw). The package checks layer geometry before changing weights.

The [Windows 11 GPU smoke test](../results/rtx4060_8gb_turbo/wheel_gpu_smoke.json) used the 0.1.0 wheel on an RTX 4060 Laptop GPU. Four-layer prefetch with the resident head reproduced four stock tokens. In a separate test, the K=256 screen matched the stock top choice for nested prefixes of 1, 8 and 16 activations. Live PyTorch allocations fell by 480.82 MiB. Driver-reported free memory fell by 2 MiB. The reversible adapter retains the original packed head in host RAM. The first attempt hit a host memory guard with 1,536 MiB reserved. The successful test reserved 1,024 MiB. Linux GPU behavior is unverified.

**Scope of the benchmark.** The [164-task run](../results/rtx4060_8gb_turbo/full164_humanevalplus_laptop.json) used the same head, CUDA interface and union projection with a separate tiled screen, finite exclusion mask (−65,504), custom [assistant](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB) placement and acceptance gate. That wrapper released the packed head and disabled decoder prefetch. Installing this package alone does not enable that configuration. The public screen uses negative infinity for excluded logits, which some engine samplers reject on the first step. For ordinary generation start with the resident head.

## Five-line attachment

Use an environment with the matching CUDA builds of PyTorch and ExLlamaV3 already installed. From the package directory run `python -m pip install --no-deps .`. The module needs Python 3.10+ and torch 2.9+. Use the engine's supported Python version. No model, corpus, tokenizer, engine or GPU binary is included.

With a loaded, idle `model`, its warmed single-request `generator` and a formatted string `prompt`, this example keeps the resident head and stages four projections. Exiting the context restores resident weights.

```python
from exllamav3 import GreedySampler
from exl3_8gb_turbo import attach
with attach(model, mode="resident", prefetch=4) as turbo:
    text = generator.generate(prompt, max_new_tokens=64, sampler=GreedySampler())
print(text)
```

For a new process, initialize the model and generator first. Set `model_dir` to a local checkpoint directory and use a prompt in the model's chat format. Keep prefill chunks modest, disable tensor parallelism and use one cache slot. This example starts at 8K with Q4 KV and reserves history for speculative rollback. Close the generator after use.

```python
import argparse
from exllamav3 import Generator, model_init

parser = argparse.ArgumentParser()
model_init.add_args(parser, default_cache_size=8192, default_chunk_size=256)
args = parser.parse_args(["-m", str(model_dir), "-cs", "8192", "-ambs", "1",
                          "-gs", "8", "-cq", "4", "-embd"])
model, config, cache, tokenizer = model_init.init(args, min_draft_len=32, progress=False)
generator = Generator(model=model, cache=cache, tokenizer=tokenizer,
                      max_batch_size=1, max_chunk_size=256)
```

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

This is a Python integration for the ExLlamaV3 backend. It adds no automatic server discovery or configuration key. Configure one active sequence and one GPU, with sparse draft heads and runtime adapters disabled. In the backend's model load routine, after model warmup and before the first generator is created, retain the handle on the container.

```python
from exl3_8gb_turbo import attach
self.turbo = attach(self.model, mode="resident", prefetch=4)
```

Keep the handle across generator recreation. After jobs drain and the asynchronous generator closes, replace the backend's final model unload call with `self.turbo.unload()` for an attached model. Keep the original unload path for unattached models. Run cleanup on load failure too. Use full target scoring for ordinary API traffic.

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

With a screened installation, `turbo.swap.compact(x, params)` returns per-query IDs, values and union size. The CUDA kernel computes a q by U matrix, reading each of the U unique FP16 rows once into shared memory. An inverse gather excludes tokens that belong only to other queries. The full-width adapter masks excluded and padded positions with negative infinity. Cutoff ties and compact argmax ties favor the smaller vocabulary ID. Raw logits and bypassing pre-scale are independent flags.

For an exact compact result use `turbo.swap.stock_topk(x, params)` in a mapped mode. This evaluates the full native head first. For diagnosis use `turbo.swap.audit(x, params, control_x=baseline_x)` in a screened mode. Pass normalized inputs at the first differing decision under the same prefix. This returns aggregate counts for native winner changes, missing winners and rescore flips. It writes no files.

From the source package directory run `python -m unittest discover -s tests`. The CPU benchmark requires NumPy, about 2.6 GiB of temporary disk and a local safetensors shard containing the 4-bit output projection. Supply a trusted local torch archive with normalized FP16 `x` shaped [1, positions, 6656], optional stock `winner` and `top` tensors, and the length of each contiguous sequence in multiples of 16. The following command assumes an installed package.

```sh
python -m exl3_8gb_turbo.benchmarks.union HEAD_SHARD STATES --lengths 224 128 224
```

The example results cover 576 positions from three sequences. At q=8 the average was 1,494.88 unique rows, and at q=16 it was 2,502.03. Payload fell by 27.01% and 38.92% respectively. These are counts from CPU reconstruction. These counts do not measure physical PCIe traffic. CPU timings exclude screening and the reference calculations.

Licensed under Apache-2.0. External engine and checkpoint licenses remain separate.
