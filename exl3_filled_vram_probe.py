"""Single-run reproduction of the 131,072-token Q4 cache experiment."""

import argparse
import datetime
import gc
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import jinja2
from jinja2.ext import Extension

DEFAULT_MAX_RESERVED_GIB = 7.90
DEFAULT_MAX_GEN_ALLOC_GIB = 7.75
DEFAULT_NEEDLE_CODE = "AMBER-FALCON-8427"
DEFAULT_NEEDLE_ID = "Q4KV-NEEDLE-7391"
DEFAULT_NEEDLE_DEPTH = 0.50

_HAYSTACK_TOPICS = (
    "distributed consensus logs and raft term snapshots across regional storage partitions",
    "paged key-value cache eviction schedules for hybrid sliding-window and global attention layers",
    "deterministic build graphs with content-addressed object stores and hermetic sandbox roots",
    "quantized matrix-vector kernels with per-group Hadamard rotations and fused dequantization",
    "asynchronous telemetry ingestion queues with backpressure thresholds and monotonic sequence ids",
    "virtual memory fragmentation behavior under long-lived caching allocators on consumer GPUs",
    "syntax-preserving code patching pipelines with unit-test verification and rollback checkpoints",
    "streaming serialization formats using fixed-width headers and zero-copy tensor offset tables",
    "network packet pacing policies for high-throughput artifact transfer over tailnet tunnels",
    "numerical stability of log-sum-exp merges across split prefix and tree verification batches",
    "scheduler fairness invariants for multi-turn tool-calling agents under strict wall-clock caps",
    "checksum manifests validating untouched trellis weight blocks after post-quantization distillation",
)


class _GenerationExtension(Extension):
    """No-op Jinja extension accepting `{% generation %}...{% endgeneration %}` blocks."""

    tags = frozenset({"generation"})

    def parse(self, parser: Any) -> Any:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _jinja_raise_exception(msg: str) -> Any:
    raise jinja2.TemplateError(str(msg))


def _jinja_strftime_now(fmt: str = "%Y-%m-%d") -> str:
    return datetime.datetime.now(datetime.UTC).strftime(fmt)


def render_muse_chat_prompt(template_text, messages, *, reasoning_effort):
    env = jinja2.Environment(extensions=[_GenerationExtension], keep_trailing_newline=True)
    env.globals["raise_exception"] = _jinja_raise_exception
    env.globals["strftime_now"] = _jinja_strftime_now
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    return env.from_string(template_text).render(
        messages=messages,
        tools=None,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=True,
        bos_token="<|begin_of_text|>",
    )


def make_haystack_paragraphs(num_paragraphs: int = 48) -> list[str]:
    """Generate diverse, non-degenerate technical paragraphs for realistic long-context prefill."""
    paragraphs: list[str] = []
    for i in range(num_paragraphs):
        topic = _HAYSTACK_TOPICS[i % len(_HAYSTACK_TOPICS)]
        sector = (i % 7) + 1
        rev = 100 + (i * 17) % 899
        latency = 12 + (i * 23) % 78
        ratio = 0.62 + ((i * 7) % 31) * 0.01
        paragraphs.append(
            f"[Archive Entry #{i + 1:03d} | Subsystem S{sector} | Rev r{rev}] "
            f"Operational audit notes covering {topic}. "
            f"During soak cycle {i + 10}, observed median step latency of {latency}.{i % 9} ms "
            f"with effective bandwidth efficiency {ratio:.2f} across 64 concurrent page blocks. "
            f"Routine calibration checks confirmed bounded residual variance, intact header offsets, "
            f"and zero stale descriptor leaks across window boundaries while flushing batch {i * 3 + 5}. "
            f"Follow-up verification scheduled for maintenance tranche T{(i % 12) + 1:02d} "
            f"with checksum tag VERIFY-{sector:02d}-{rev:03d}.\n"
        )
    return paragraphs


def make_needle_sentence(needle_code: str = DEFAULT_NEEDLE_CODE, needle_id: str = DEFAULT_NEEDLE_ID) -> str:
    return (
        f"\nCRITICAL AUDIT RECORD [ID={needle_id}]: "
        f"The archival verification passcode for Sector 9 is {needle_code}.\n"
    )


def build_filled_prompt_ids(
    encode_fn: Any,
    *,
    ctx_size: int,
    reserve_tokens: int = 512,
    include_needle: bool = True,
    needle_code: str = DEFAULT_NEEDLE_CODE,
    needle_depth: float = DEFAULT_NEEDLE_DEPTH,
    chat_template_text: str | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Assemble an exact-length `ctx_size - reserve_tokens` token sequence with optional deep needle."""
    target_tokens = int(ctx_size) - int(reserve_tokens)
    if target_tokens < 256:
        raise ValueError(f"ctx_size ({ctx_size}) - reserve_tokens ({reserve_tokens}) must be >= 256")
    if not (0.05 <= float(needle_depth) <= 0.95):
        raise ValueError(f"needle_depth must be in [0.05, 0.95], got {needle_depth}")

    def _to_id_list(text: str, special: bool) -> list[int]:
        raw = encode_fn(text, special)
        if hasattr(raw, "reshape"):
            return [int(x) for x in raw.reshape(-1).tolist()]
        return [int(x) for x in raw]

    prefix_text = (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are a precise technical auditor. Reasoning strength: 8.<|eot|>"
        "<|start|>user<|message|>"
        "Review the archive entries below carefully.\n\n"
    )
    if include_needle:
        suffix_text = (
            "\n\nEND OF ARCHIVE.\n"
            f"First, quote the exact archival verification passcode for Sector 9 from CRITICAL AUDIT RECORD [ID={DEFAULT_NEEDLE_ID}]. "
            "Then write a detailed technical explanation of how paged Q4 KV caches preserve long-context memory efficiency."
            "<|eot|><|start|>assistant"
        )
    else:
        suffix_text = (
            "\n\nEND OF ARCHIVE.\n"
            "Write a detailed 250-word technical summary of the recurring themes across the archive entries."
            "<|eot|><|start|>assistant"
        )

    if chat_template_text:
        marker = "__EXL3_ARCHIVE_CONTENT__"
        rendered = render_muse_chat_prompt(
            chat_template_text,
            [
                {
                    "role": "user",
                    "content": "Review the archive entries below carefully.\n\n"
                    + marker
                    + suffix_text.split("<|eot|>")[0],
                }
            ],
            reasoning_effort="low",
        )
        prefix_text, suffix_text = rendered.split(marker)
    prefix_ids = _to_id_list(prefix_text, True)
    suffix_ids = _to_id_list(suffix_text, True)
    needle_ids = _to_id_list(make_needle_sentence(needle_code), False) if include_needle else []

    overhead = len(prefix_ids) + len(needle_ids) + len(suffix_ids)
    if overhead >= target_tokens:
        raise ValueError(f"Prompt scaffolding ({overhead} tokens) exceeds target_tokens ({target_tokens})")

    haystack_budget = target_tokens - overhead
    before_budget = round(haystack_budget * float(needle_depth)) if include_needle else haystack_budget
    after_budget = haystack_budget - before_budget

    para_pool = [_to_id_list(p, False) for p in make_haystack_paragraphs(48)]
    para_pool = [p for p in para_pool if p]
    if not para_pool:
        raise RuntimeError("Tokenizer returned empty tokens for haystack paragraphs")

    def _fill_tokens(n_tokens: int, start_idx: int) -> tuple[list[int], int]:
        out: list[int] = []
        idx = start_idx
        while len(out) < n_tokens:
            chunk = para_pool[idx % len(para_pool)]
            rem = n_tokens - len(out)
            if len(chunk) <= rem:
                out.extend(chunk)
            else:
                out.extend(chunk[:rem])
            idx += 1
        return out, idx

    before_ids, next_idx = _fill_tokens(before_budget, 0)
    after_ids, _ = _fill_tokens(after_budget, next_idx) if after_budget > 0 else ([], next_idx)

    full_ids = prefix_ids + before_ids + needle_ids + after_ids + suffix_ids
    assert len(full_ids) == target_tokens, f"Expected {target_tokens} tokens, got {len(full_ids)}"

    needle_pos = (len(prefix_ids) + len(before_ids)) if include_needle else None
    meta = {
        "target_prompt_tokens": target_tokens,
        "actual_prompt_tokens": len(full_ids),
        "haystack_tokens": haystack_budget,
        "needle_included": bool(include_needle),
        "needle_token_offset": needle_pos,
        "needle_distance_from_end": (len(full_ids) - needle_pos) if needle_pos is not None else None,
        "needle_depth": float(needle_depth) if include_needle else None,
        "needle_code": needle_code if include_needle else None,
        "chat_template_supplied": bool(chat_template_text),
    }
    return full_ids, meta


def query_nvml_or_nvidiasmi_used_gib():
    import pynvml

    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device):
            if process.pid == os.getpid() and process.usedGpuMemory is not None:
                return round(process.usedGpuMemory / 2**30, 4), "pynvml_pid"
        return round(pynvml.nvmlDeviceGetMemoryInfo(device).used / 2**30, 4), "pynvml_device"
    finally:
        pynvml.nvmlShutdown()


def _safetensors_byte_breakdown(model_dir: Path) -> dict[str, Any]:
    """Read safetensors headers directly (zero tensor loading) for exact GPU byte breakdown."""
    cats = {"text_layers": 0, "lm_head": 0, "embed_tokens": 0, "vision": 0, "other": 0}
    total_file_bytes = 0
    for sf in sorted(model_dir.glob("*.safetensors")):
        total_file_bytes += sf.stat().st_size
        with sf.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for name, meta in hdr.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            offs = meta.get("data_offsets") or [0, 0]
            nb = int(offs[1]) - int(offs[0])
            if "vision" in name or "perception_emb_norm" in name:
                cats["vision"] += nb
            elif "embed_tokens" in name:
                cats["embed_tokens"] += nb
            elif "lm_head" in name:
                cats["lm_head"] += nb
            elif "layers." in name:
                cats["text_layers"] += nb
            else:
                cats["other"] += nb
    gpu_bytes = cats["text_layers"] + cats["lm_head"] + cats["other"]
    return {
        "total_file_bytes": total_file_bytes,
        "total_file_gb": round(total_file_bytes / 1e9, 4),
        "categories_gb": {k: round(v / 1e9, 4) for k, v in cats.items()},
        "categories_gib": {k: round(v / (1024.0**3), 4) for k, v in cats.items()},
        "total_gpu_weights_bytes": gpu_bytes,
        "total_gpu_weights_gb": round(gpu_bytes / 1e9, 4),
        "total_gpu_weights_gib": round(gpu_bytes / (1024.0**3), 4),
        "openevals_262k_vram_gb": round(gpu_bytes / 1e9 + 5.1, 3),
    }


def check_decoder_gpu_placement(model: Any) -> dict[str, Any]:
    """Verify every decoder layer (`layers.*`) and `lm_head` resides on CUDA (zero CPU offload)."""
    checked = 0
    cpu_modules: list[str] = []

    # In v1.7.6 model.modules contains top-level blocks. Model.__iter__
    # also walks nested projections, whose tensors live on Linear.inner.
    modules = list(model) if hasattr(model, "__iter__") else getattr(model, "modules", None)
    if isinstance(modules, (list, tuple)):
        for mod in modules:
            key = str(getattr(mod, "key", "") or "")
            if "layers." not in key and "lm_head" not in key:
                continue
            checked += 1
            dev = getattr(mod, "device", None)
            is_cpu = False
            if (
                isinstance(dev, int)
                and dev < 0
                or isinstance(dev, str)
                and dev.lower().startswith("cpu")
                or hasattr(dev, "type")
                and getattr(dev, "type", None) == "cpu"
            ):
                is_cpu = True
            for obj in (mod, getattr(mod, "inner", None)):
                if getattr(obj, "_pinned_store", None) is not None:
                    is_cpu = True
                for attr in ("trellis", "weight", "suh", "svh"):
                    t = getattr(obj, attr, None)
                    if getattr(getattr(t, "device", None), "type", None) == "cpu":
                        is_cpu = True
                        break
            if is_cpu:
                cpu_modules.append(key)

    return {
        "decoder_modules_checked": checked,
        "decoder_cpu_modules": cpu_modules,
        "no_cpu_decoder_offload": bool(checked > 0 and len(cpu_modules) == 0),
    }


def evaluate_8gb_fit(
    *,
    peak_reserved_gib: float,
    gen_peak_alloc_gib: float,
    no_cpu_decoder_offload: bool,
    max_reserved_gib: float = DEFAULT_MAX_RESERVED_GIB,
    max_gen_alloc_gib: float = DEFAULT_MAX_GEN_ALLOC_GIB,
    nvml_peak_gib: float | None = None,
) -> bool:
    """Apply strict filled-context 8 GB VRAM gate."""
    return bool(
        no_cpu_decoder_offload
        and (nvml_peak_gib is None or nvml_peak_gib <= 8.0)
        and float(peak_reserved_gib) <= float(max_reserved_gib)
        and float(gen_peak_alloc_gib) <= float(max_gen_alloc_gib)
    )


def _run_single_gpu(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from exllamav3 import Generator, GreedySampler, Job, model_init

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for GPU filled VRAM probe")

    ctx_size = int(args.ctx_size)
    cache_quant = str(args.cache_quant)
    reserve_tokens = int(args.reserve_tokens)
    gen_tokens = int(args.gen_tokens)
    chunk_size = int(args.chunk_size)
    include_needle = not bool(args.skip_needle)

    torch.cuda.reset_peak_memory_stats()
    parser = argparse.ArgumentParser()
    model_init.add_args(parser, default_cache_size=ctx_size, default_chunk_size=chunk_size)
    cli = ["-m", str(args.model_dir), "-cs", str(ctx_size)]
    if cache_quant.lower() not in ("fp16", "none", "16"):
        cli += ["-cq", cache_quant]
    model, _config, cache, tokenizer = model_init.init(parser.parse_args(cli))
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=chunk_size)

    torch.cuda.synchronize()
    load_peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
    load_peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024.0**3)

    # Flush one-time load scratch before measuring steady-state init + filled prefill/decode peaks
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    init_alloc_gib = torch.cuda.memory_allocated() / (1024.0**3)
    init_reserved_gib = torch.cuda.memory_reserved() / (1024.0**3)
    nvml_samples: list[float] = []
    nvml_source = "unavailable"
    nv0, src0 = query_nvml_or_nvidiasmi_used_gib()
    if nv0 is not None:
        nvml_samples.append(nv0)
        nvml_source = src0

    placement = check_decoder_gpu_placement(model)

    def _encode_exl3(text: str, special: bool) -> Any:
        return tokenizer.encode(text, add_bos=False, encode_special_tokens=special)

    prompt_id_list, prompt_meta = build_filled_prompt_ids(
        _encode_exl3,
        ctx_size=ctx_size,
        reserve_tokens=reserve_tokens,
        include_needle=include_needle,
        needle_code=args.needle_code,
        needle_depth=args.needle_depth,
        chat_template_text=args.chat_template.read_text(encoding="utf-8"),
    )
    input_ids = torch.tensor([prompt_id_list], dtype=torch.long)

    # Empty stop_conditions guarantees a full `gen_tokens` (256) decode at filled 131K KV cache
    job = Job(
        input_ids=input_ids,
        max_new_tokens=gen_tokens,
        stop_conditions=[],
        sampler=GreedySampler(),
        decode_special_tokens=True,
        seed=0,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    prefill_t0 = time.perf_counter()
    prefill_done = False
    prefill_elapsed_s = 0.0
    prefill_peak_alloc_gib = init_alloc_gib
    prefill_peak_reserved_gib = init_reserved_gib
    gen_t0 = prefill_t0

    generator.enqueue(job)
    chunks: list[str] = []
    tok_count = 0

    while generator.num_remaining_jobs():
        results = generator.iterate()
        for r in results:
            tids = r.get("token_ids")
            got_toks = int(tids.numel()) if tids is not None else 0
            if not prefill_done and got_toks > 0:
                torch.cuda.synchronize()
                prefill_elapsed_s = max(time.perf_counter() - prefill_t0, 1e-6)
                prefill_peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
                prefill_peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024.0**3)
                nv1, src1 = query_nvml_or_nvidiasmi_used_gib()
                if nv1 is not None:
                    nvml_samples.append(nv1)
                    nvml_source = src1
                torch.cuda.reset_peak_memory_stats()
                gen_t0 = time.perf_counter()
                prefill_done = True
            chunks.append(r.get("text", ""))
            tok_count += got_toks

    torch.cuda.synchronize()
    gen_elapsed_s = max(time.perf_counter() - gen_t0, 1e-6)
    gen_peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
    gen_peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024.0**3)

    nv2, src2 = query_nvml_or_nvidiasmi_used_gib()
    if nv2 is not None:
        nvml_samples.append(nv2)
        nvml_source = src2

    peak_reserved_gib = max(prefill_peak_reserved_gib, gen_peak_reserved_gib)
    nvml_peak_gib = max(nvml_samples) if nvml_samples else None

    if not prefill_done or tok_count != gen_tokens:
        raise RuntimeError(f"Incomplete filled-context decode: got {tok_count} of {gen_tokens} tokens")
    generated_text = "".join(chunks)
    needle_found = bool(args.needle_code in generated_text) if include_needle else None
    fits_8gb = evaluate_8gb_fit(
        peak_reserved_gib=peak_reserved_gib,
        gen_peak_alloc_gib=gen_peak_alloc_gib,
        no_cpu_decoder_offload=placement["no_cpu_decoder_offload"],
        nvml_peak_gib=nvml_peak_gib,
        max_reserved_gib=args.max_reserved_gib,
        max_gen_alloc_gib=args.max_gen_alloc_gib,
    )

    return {
        "offline_smoke": False,
        "ctx_size": ctx_size,
        "cache_quant": cache_quant,
        "chunk_size": chunk_size,
        "prompt_tokens": len(prompt_id_list),
        "gen_tokens": tok_count,
        "init_alloc_gib": round(init_alloc_gib, 4),
        "init_reserved_gib": round(init_reserved_gib, 4),
        "load_peak_alloc_gib": round(load_peak_alloc_gib, 4),
        "load_peak_reserved_gib": round(load_peak_reserved_gib, 4),
        "prefill_peak_alloc_gib": round(prefill_peak_alloc_gib, 4),
        "prefill_peak_reserved_gib": round(prefill_peak_reserved_gib, 4),
        "gen_peak_alloc_gib": round(gen_peak_alloc_gib, 4),
        "gen_peak_reserved_gib": round(gen_peak_reserved_gib, 4),
        "peak_reserved_gib": round(peak_reserved_gib, 4),
        "nvml_or_nvidiasmi_used_gib": round(nvml_peak_gib, 4) if nvml_peak_gib is not None else None,
        "nvml_source": nvml_source,
        "no_cpu_decoder_offload": placement["no_cpu_decoder_offload"],
        "decoder_modules_checked": placement["decoder_modules_checked"],
        "decoder_cpu_modules": placement["decoder_cpu_modules"],
        "fits_8gb": fits_8gb,
        "fits_8gb_filled_131k": fits_8gb if ctx_size == 131072 else None,
        "prefill_elapsed_s": round(prefill_elapsed_s, 3),
        "prefill_tok_s": round(len(prompt_id_list) / prefill_elapsed_s, 1),
        "gen_elapsed_s": round(gen_elapsed_s, 3),
        "gen_tok_s": round((tok_count - 1) / gen_elapsed_s, 2),
        "needle_checked": include_needle,
        "needle_found": needle_found,
        "needle_code": args.needle_code if include_needle else None,
        "needle_token_offset": prompt_meta["needle_token_offset"],
        "needle_distance_from_end": prompt_meta["needle_distance_from_end"],
        "generated_preview": generated_text[:320],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model-dir", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--contexts", dest="ctx_size", type=int, choices=[131072], default=131072)
    parser.add_argument("--cache-quant", choices=["4"], default="4")
    parser.set_defaults(
        reserve_tokens=512,
        gen_tokens=256,
        chunk_size=1024,
        skip_needle=False,
        needle_depth=DEFAULT_NEEDLE_DEPTH,
        needle_code=DEFAULT_NEEDLE_CODE,
        max_reserved_gib=DEFAULT_MAX_RESERVED_GIB,
        max_gen_alloc_gib=DEFAULT_MAX_GEN_ALLOC_GIB,
    )
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    weights = _safetensors_byte_breakdown(args.model_dir)
    probe = _run_single_gpu(args)
    report = {
        "model_dir": args.model_dir.name,
        "offline_smoke": False,
        "cache_quant": args.cache_quant,
        "thresholds": {
            "max_reserved_gib": args.max_reserved_gib,
            "max_gen_alloc_gib": args.max_gen_alloc_gib,
            "require_no_cpu_decoder_offload": True,
            "max_nvml_gib_if_available": 8.0,
        },
        "bytes": weights,
        "probes": [probe],
        "fits_8gb_filled_131k": probe["fits_8gb"],
        "needle_131k_passed": probe["needle_found"],
        "summary_131k": probe,
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
