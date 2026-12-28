# SPDX-License-Identifier: Apache-2.0
"""CPU-only benchmark. Reads local inputs, writes aggregate statistics to stdout."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ..head_swap import union_rescore
from .reconstruct import D, V, reconstruct


def project(shard, x, table):
    """Stream through the vocabulary without allocating full [queries, vocab] scores."""
    values = torch.empty((len(x), 0))
    indices = torch.empty((len(x), 0), dtype=torch.long)
    full = torch.empty((len(x), 0))
    fullids = torch.empty((len(x), 0), dtype=torch.long)
    for start, w in reconstruct(shard):
        table[start : start + len(w)] = w
        signs = (w >= 0).float().mul_(2).sub_(1)
        scores = (x.float() @ signs.T) * w.abs().mean(-1, dtype=torch.float32)
        mx, ix = scores.topk(257, dim=1)
        values, sel = torch.cat((values, mx), dim=1).topk(257, dim=1)
        indices = torch.cat((indices, ix + start), dim=1).gather(1, sel)
        y = (x.float() @ w.float().T).half()
        y *= 0.19611613513818404
        y = (20 * (y.float() / 20).tanh()).half()
        mx, ix = y.topk(21, dim=1)
        full, sel = torch.cat((full, mx), dim=1).topk(21, dim=1)
        fullids = torch.cat((fullids, ix + start), dim=1).gather(1, sel)
    if (values[:, 255] == values[:, 256]).any():
        raise ValueError("Ambiguous cutoff in streaming benchmark")
    return indices[:, :256], full, fullids


def measure(x, ids, table, lengths):
    if sum(lengths) != len(x) or any(length <= 0 or length % 16 for length in lengths):
        raise ValueError("Provide positive per-prompt lengths divisible by 16")
    k = ids.shape[1]
    result = {}
    payload = table.shape[1] * table.element_size()
    for q in (4, 8, 16):
        counts, timings = [], []
        max64 = max32 = 0.0
        changed_half = changed64 = naive_mismatches = 0
        for queries, group in zip(x.split(q), ids.split(q)):
            # Full per-position rescore with no cross-position reuse.
            plain = table.index_select(0, group.flatten()).reshape(q, k, -1)
            ref = (queries.double()[:, None, :] * plain.double()).sum(-1)
            checked = union_rescore(queries, table, group, dtype=torch.float64)
            max64 = max(max64, float((checked.values - ref).abs().max()))
            changed64 += int((checked.values.half() != ref.half()).sum())
            # Same batched matmul without deduplication. Retain the diagonal blocks.
            naive = (queries.float() @ plain.flatten(0, 1).float().T).reshape(q, q, k)
            naive = naive[torch.arange(q), torch.arange(q)]
            start = time.perf_counter()
            fast = union_rescore(queries, table, group)
            timings.append(1000 * (time.perf_counter() - start))
            counts.append(fast.unique_rows)
            naive_mismatches += int((fast.values != naive).sum())
            max32 = max(max32, float((fast.values - ref).abs().max()))
            changed_half += int((fast.values.half() != ref.half()).sum())
        if max64 >= 1e-10 or changed64:
            raise RuntimeError(f"FP64 mismatch {max64}")
        total = sum(counts)
        result[q] = {
            "blocks": len(counts),
            "unique_rows": counts,
            "total_unique": total,
            "unique_mean": statistics.mean(counts),
            "total_naive": ids.numel(),
            "payload_bytes": payload * total,
            "naive_bytes": payload * ids.numel(),
            "bytes_per_block": payload * total / len(counts),
            "fraction_saved": 1 - total / ids.numel(),
            "transfer_ratio": ids.numel() / total,
            "cpu_median_ms": statistics.median(timings),
            "fp64_max_abs": max64,
            "fp32_raw_max_abs": max32,
            "fp32_changed_half": changed_half,
            "fp64_changed_half": changed64,
            "fp32_naive_mismatches": naive_mismatches,
        }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="Local safetensors shard containing lm_head")
    parser.add_argument("states", type=Path, help="Local torch archive containing FP16 x")
    parser.add_argument("--lengths", nargs="+", required=True, type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    buf = torch.load(args.states, map_location="cpu", weights_only=True)
    x = buf["x"].reshape(-1, D)
    if x.dtype != torch.half:
        raise ValueError("Use FP16 normalized hidden inputs")
    with tempfile.TemporaryDirectory() as scratch:
        data = np.memmap(Path(scratch) / "rows", mode="w+", dtype="e", shape=(V, D))
        table = torch.from_numpy(data)
        ids, _full, fullids = project(args.shard, x, table)
        out = {"q": measure(x, ids, table, args.lengths), "threads": args.threads}
        if "winner" in buf:
            out["missing"] = int((~(ids == buf["winner"][:, None]).any(-1)).sum())
            out["dense_mismatches"] = int((fullids[:, 0] != buf["winner"]).sum())
        if "top" in buf:
            out["kept"] = int((ids[:, :, None] == buf["top"][:, None, :]).any(1).sum())
        del table, data
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
