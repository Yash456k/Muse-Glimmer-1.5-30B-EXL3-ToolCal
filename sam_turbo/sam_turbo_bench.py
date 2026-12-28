"""One-file CPU proposer and opt-in ExLlamaV3 1.7.6 single-job benchmark.
Copy this script and a matching turbo{50,150,300}.{sam,idx,manifest.json} beside it.
No remote access, training, build tools or engine source changes at runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib.metadata
import json
import os
import struct
import sys
import time
import weakref
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(getattr(__loader__, "archive", Path(__file__).parent)).resolve()
MODEL = "Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw"
SEED = 14695981039346656037
MASK = (1 << 64) - 1
COST = {0: 1.0, 3: 1.035, 7: 1.12, 15: 1.32}
ENGINE = {
    "generator/ngram.py": "36196e94a645012535276b77cbe06213822e8458496992ad12b49735ce707037",
    "model_init.py": "f677d98c18d3360cfc084a8110cc089011f1b0dfbae3f443b6ea9d9c7d183f17",
    "generator/job.py": "ff8eee05b5cf0f562bda1471a36c6fa6c6585da26095f70f986e03977d282073",
    "generator/generator.py": "cf16d3f0e0d4275adb4a5ad8f8951077a543c8bb98d9e232dcd4a521481beb8b",
}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_check(root, version):
    if version.partition("+")[0] != "1.7.6":
        raise RuntimeError(f"Expected ExLlamaV3 1.7.6, found {version}")
    for name, expected in ENGINE.items():
        data = (Path(root) / name).read_text(encoding="utf-8").encode()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Unrecognized 1.7.6 source: {name}")


def mix(key, token):
    return ((key ^ (token + 1)) * 1099511628211) & MASK


class Frequency:
    """Immutable flat CPU table of public counts. No request-derived state."""

    def __init__(self, data):
        if sys.byteorder != "little":
            raise RuntimeError("Little-endian host required")
        self.words = a = memoryview(data).cast("I").toreadonly()
        magic, slots, count, size = a[:4]
        if magic != 0x314D4153 or slots <= count or not count or len(a) != 4 + slots + size:
            raise ValueError("Invalid n-gram index")
        self.slots = slots

    def lookup(self, key):
        a, slots = self.words, self.slots
        pos = key % slots
        while at := a[4 + pos]:
            if a[at] == key & 0xFFFFFFFF and a[at + 1] == key >> 32:
                header = a[at + 2]
                return header >> 3, tuple(
                    (a[i], a[i + 1]) for i in range(at + 3, at + 3 + 2 * (header & 7), 2)
                )
            pos = (pos + 1) % slots
        return None


def load_files(size, folder=HERE, model=None):
    stem = Path(folder) / f"turbo{size}"
    m = json.loads(stem.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    sam = stem.with_suffix(".sam")
    if fingerprint(sam) != m["sha256"]:
        raise ValueError("SAM fingerprint mismatch")
    with sam.open("rb") as stream:
        magic, version, length, size_b = struct.unpack("<8sIIQ", stream.read(24))
        if (
            magic != b"EXL3SAM\0"
            or version != 1
            or length > 16 * 1024 * 1024
            or size_b != m["metadata"]["payload_bytes"]
            or json.loads(stream.read(length)) != m["metadata"]
        ):
            raise ValueError("SAM header mismatch")
    data = stem.with_suffix(".idx").read_bytes()
    if hashlib.sha256(data).hexdigest() != m["index"]["sha256"]:
        raise ValueError("N-gram fingerprint mismatch")
    if model is not None:
        for name, digest in m["metadata"]["tokenizer"]["files"].items():
            if name not in ("tokenizer.json", "tokenizer_config.json", "added_tokens.json"):
                raise ValueError("Unexpected tokenizer filename")
            path = Path(model) / name
            if (fingerprint(path) if path.exists() else None) != digest:
                raise ValueError(f"Tokenizer mismatch: {name}")
    return sam, Frequency(data), m


def clamp(width):
    return 15 if width >= 15 else 7 if width >= 7 else 3 if width >= 3 else 0


class Ranker:
    """A fresh instance belongs to one generation. Only extend() ingests tokens."""

    def __init__(self, index):
        self.index = index
        self.hist = []
        self.local = {}
        self.static = {}
        self.prompt = None

    def extend(self, tokens):
        hist, local = self.hist, self.local
        if self.prompt is None:
            self.prompt = len(tokens)
        for token in tokens:
            key = SEED
            for prev in reversed(hist[-5:]):
                key = mix(key, prev)
                # Positions point to the following ID, never a speculative ID.
                positions = local.get(key)
                if positions is None:
                    local[key] = [len(hist)]
                else:
                    positions.append(len(hist))
            hist.append(token)

    def predict(self, tail, live, copy, frozen, bank):
        hist = self.hist
        context = hist[-5:] + tail
        key = SEED
        scores = {}
        # Combine high-frequency short suffixes with more specific evidence.
        # Keep a per-job cache for the immutable public lookup only.
        if len(self.static) > 8192:
            self.static.clear()
        for order, token in enumerate(reversed(context[-5:]), 1):
            key = mix(key, token)
            if key not in self.static:
                self.static[key] = self.index.lookup(key)
            public = self.static[key]
            if public:
                total, pairs = public
                weight = (0.95 if order == 1 else 0.78) * total / (total + 1.75)
                for t in scores:
                    scores[t] *= 1 - weight
                unit = weight / total
                for t, n in pairs:
                    scores[t] = scores.get(t, 0.0) + unit * n
            positions = self.local.get(key)
            if positions:
                # Discount stale occurrences in long prompts. Give extra weight
                # to recent choices made by this target during the current turn.
                chosen = positions[-32:]
                counts = {}
                norm = 0.0
                for pos in chosen:
                    w = 2.5 if pos >= self.prompt else 1.0
                    t = hist[pos]
                    counts[t] = counts.get(t, 0.0) + w
                    norm += w
                t = hist[chosen[-1]]
                bonus = min(3.0, norm * 0.34)
                counts[t] += bonus
                weight = (0.0, 0.52, 0.66, 0.76, 0.77, 0.77)[order] * norm / (norm + 1.0)
                for t in scores:
                    scores[t] *= 1 - weight
                unit = weight / (norm + bonus)
                for t, n in counts.items():
                    scores[t] = scores.get(t, 0.0) + n * unit
            if not public and not positions and order >= 3:
                # Higher-order public thresholds are nondecreasing.
                break
        depth = len(tail)
        for m, cont, scale in ((frozen, bank, 0.74), (live, copy, 1.0)):
            if not m or depth >= len(cont) or tail != cont[:depth]:
                continue
            length = m + depth
            alpha = (
                0.94
                if length >= 12
                else 0.85
                if length >= 7
                else 0.70
                if length >= 5
                else 0.49
                if length >= 4
                else 0.28
                if length >= 3
                else 0.11
                if length >= 2
                else 0.025
            )
            weight = alpha * scale * (0.45 if m == 1 and depth < 3 else 1.0)
            for t in scores:
                scores[t] *= 1 - weight
            t = cont[depth]
            scores[t] = scores.get(t, 0.0) + weight
        return scores

    def propose(self, features, fanout=1, limit=15):
        """Best-first expansion. Parent 0 denotes the anchor. Never ingest candidate IDs."""
        if fanout not in range(1, 8) or limit not in range(16):
            raise ValueError("Out-of-range proposal budget")
        nodes, heap = [], []
        tail, mass, parent = [], 1.0, 0
        for _ in range(limit):
            scores = self.predict(tail, *features)
            if fanout == 1:
                if not scores:
                    break
                token = max(scores, key=scores.get)
                mass *= scores[token]
                tail.append(token)
            else:
                for t in sorted(scores, key=scores.get, reverse=True)[:fanout]:
                    heapq.heappush(heap, (-mass * scores[t], parent, t, tail))
                if not heap:
                    break
                negative, parent, token, history = heapq.heappop(heap)
                mass, tail = -negative, history + [token]
            nodes.append((parent, token, mass))
            parent = len(nodes)
        return nodes


def width_for(features, policy):
    l, _, f, _ = features
    if policy == "balanced":
        return 15 if l >= 5 else 7 if l >= 3 or f >= 3 else 3
    if policy == "select":
        return 15 if l >= 7 else 7 if l >= 2 or f >= 3 else 3
    if policy == "adaptive":
        return 15 if l >= 7 or f >= 9 else 7 if l >= 3 or f >= 4 else 3
    raise ValueError(f"Unknown policy: {policy}")


def priced(nodes, penalty=1.0):
    # Maximize estimated accepted path length per normalized target cost.
    score, best, expected = 1.0, 0, 1.0
    for i, (_, _, probability) in enumerate(nodes, 1):
        expected += probability
        if i in COST:
            utility = expected / (1.0 + penalty * (COST[i] - 1.0))
            if utility > score:
                score, best = utility, i
    return best


class Proposal:
    """Scoped replacement for Job.get_ngram_draft. The engine owns verification."""

    def __init__(self, job, index, policy):
        self.job = weakref.ref(job)
        self.ranker = Ranker(index)
        self.policy = policy
        self.widths = Counter()
        self.elapsed_ns = 0

    def __call__(self, draft_length):
        start = time.perf_counter_ns()
        job = self.job()
        gen = job.generator
        if (
            len(job.sequences) != 1
            or gen.max_batch_size != 1
            or gen.ngram_match_min != 1
            or gen.num_draft_tokens != 15
            or gen.hybrid_draft_tokens
            or gen.draft_model
            or job.banned_strings
            or job.corpus_cursor is None
            or getattr(job, "filters", None)
            or getattr(job, "is_requeued", False)
            or getattr(job, "orig_max_rq_tokens", None) is not None
            or getattr(job, "forced_ids", None) is not None
            or getattr(gen, "dynamic_draft", False)
        ):
            raise ValueError("Expected one fresh, append-only, unfiltered ngram job")
        seq = job.sequences[0].sequence_ids.torch()
        if seq.device.type != "cpu" or not seq.is_contiguous():
            raise ValueError("Expected contiguous CPU token history")
        n = seq.shape[-1]
        r = self.ranker
        if n < len(r.hist) or (
            r.hist and seq[0, max(0, len(r.hist) - 16) : len(r.hist)].tolist() != r.hist[-16:]
        ):
            raise RuntimeError("Rewind detected. Start a fresh turbo job")
        r.extend(seq[0, len(r.hist) :].tolist())
        beg, end = job.suffix_match(seq)
        f, tokens = job.corpus_cursor.draft(seq, 1, 15)
        features = (end - beg, r.hist[end : end + 15] if end > beg else [], f, tokens[0].tolist())
        cap = min(draft_length, gen.draft_max_rows - 1 if gen.draft_max_rows else 15, 15)
        dynamic = self.policy == "priced"
        limit = clamp(min(cap, 15 if dynamic else width_for(features, self.policy)))
        nodes = r.propose(features, limit=limit)
        width = priced(nodes) if dynamic else clamp(len(nodes))
        result = seq.new_tensor([[node[1] for node in nodes[:width]]]) if width else seq[:, :0]
        self.elapsed_ns += time.perf_counter_ns() - start
        self.widths[width + 1] += 1
        return result


def attach(job, index, policy="adaptive"):
    """Call on a new Job before enqueue. Discard the Job after one request."""
    if policy not in ("balanced", "select", "adaptive", "priced"):
        raise ValueError(f"Unknown policy: {policy}")
    if "get_ngram_draft" in vars(job):
        raise ValueError("Job already patched")
    patch = Proposal(job, index, policy)
    job.get_ngram_draft = patch
    return patch


def bundled(path, model=None):
    """Portable .pyz packages use DEFLATE so the target doesn't need zstandard."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("bank.json"))
        if model is not None:
            for name in ("tokenizer.json", "tokenizer_config.json", "added_tokens.json"):
                file = Path(model) / name
                if (fingerprint(file) if file.exists() else None) != manifest["metadata"]["tokenizer"][
                    "files"
                ][name]:
                    raise ValueError(f"Tokenizer mismatch: {name}")
        idx = archive.read("ranking.idx")
        if hashlib.sha256(idx).hexdigest() != manifest["index"]["sha256"]:
            raise ValueError("Invalid bundled ranking index")
        payload = bytearray(manifest["metadata"]["payload_bytes"])
        with archive.open("bank.csr") as stream:
            view = memoryview(payload)
            while view:
                n = stream.readinto(view[: 8 * 1024 * 1024])
                if not n:
                    raise ValueError("Truncated bundled SAM")
                view = view[n:]
            if stream.read(1):
                raise ValueError("Oversize bundled SAM")
        if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
            raise ValueError("Invalid bundled SAM")
    return payload, Frequency(idx), manifest


def restore(cls, tokenizer, payload, meta):
    """Attach the exact EXL3SAM sections to stock NgramCorpus, with its validation."""
    import torch

    if isinstance(payload, Path):
        return cls(payload, tokenizer)
    bank = cls.__new__(cls)
    bank.metadata = meta
    bank.check_tokenizer(tokenizer)
    bank.storage = payload
    bank.vocab_size = tokenizer.actual_vocab_size
    view = memoryview(payload)
    bank.sections = []
    end = 0
    names = [
        "link",
        "max_len",
        "min_end",
        "edge_offsets",
        "edge_token",
        "edge_to",
        "root",
        "corpus",
        "document_ends",
    ]
    if [s["name"] for s in meta["sections"]] != names or len(view) != meta["payload_bytes"]:
        raise ValueError("Invalid bundled layout")
    for section in meta["sections"]:
        start, length = section["offset"], 4 * section["count"]
        if (
            start % 64
            or start < end
            or start + length > len(view)
            or length <= 0
            or section["dtype"] != "<i4"
            or section["encoding"] != "byte_planes"
        ):
            raise ValueError("Invalid bundled section")
        end = start + length
        bank.sections.append(torch.frombuffer(view[start:end], dtype=torch.uint8))
    if end != len(view):
        raise ValueError("Trailing bundled data")
    bank._validate()
    return bank


def prime(torch, model, cache, ctx):
    """Match the local 4060 target's Q4 paged, batch-one warmup before enqueue."""
    pages = torch.arange(ctx // 256, dtype=torch.int32, device="cpu").reshape(1, -1)
    pages._static_dev_cache = True
    state = cache.get_new_state()
    try:
        common = {"cache": cache, "attn_mode": "flash_attn", "recurrent_states": [state]}
        model.prefill(
            torch.zeros((1, 256), dtype=torch.long, device="cpu"),
            dict(common, batch_shape=(1, ctx), past_len=0, pinned_staging=False),
        )
        for q in (1, 4, 8, 16):
            for _ in range(4):
                params = dict(
                    common,
                    block_table=pages,
                    pinned_staging=True,
                    cache_seqlens=torch.tensor([state.position], dtype=torch.int32, device="cpu"),
                )
                if q > 1:
                    params["recurrent_history"] = True
                model.forward(torch.zeros((1, q), dtype=torch.long, device="cpu"), params)
        torch.cuda.synchronize()
    finally:
        state.free()


def sample(engine, torch, model, cache, tokenizer, bank, index, mode, ids, n, policy):
    options = {"max_batch_size": 1, "max_chunk_size": 256, "max_q_size": 8}
    if mode == "live":
        options.update(ngram_match_min=4, num_draft_tokens=7)
    if mode == "turbo":
        options.update(ngram_match_min=1, num_draft_tokens=15, draft_max_rows=16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gen = engine.Generator(model=model, cache=cache, tokenizer=tokenizer, **options)
    try:
        if mode == "turbo":
            gen.ngram_corpus = bank
        job = engine.Job(
            input_ids=ids,
            max_new_tokens=n,
            stop_conditions=[],
            sampler=engine.GreedySampler(),
            decode_special_tokens=True,
            seed=0,
        )
        patch = attach(job, index, policy) if mode == "turbo" else None
        tokens, first, mid = [], 0, None
        torch.cuda.synchronize()
        start = time.perf_counter()
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for event in gen.iterate():
                t = event.get("token_ids")
                if t is not None and t.numel():
                    tokens.extend(t.flatten().tolist())
            if tokens and not first:
                torch.cuda.synchronize()
                mid, first = time.perf_counter(), len(tokens)
        torch.cuda.synchronize()
        end = time.perf_counter()
        if len(tokens) != n or first >= n:
            raise RuntimeError(f"Expected {n} tokens and a timed decode interval, got {len(tokens)}")
        stats = {
            "mode": mode,
            "tokens": n,
            "first_ids": first,
            "first_iteration_s": mid - start,
            "decode_s": end - mid,
            "decode_tps": (n - first) / (end - mid),
            "end_to_end_s": end - start,
            "accepted": job.accepted_draft_tokens,
            "rejected": job.rejected_draft_tokens,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
        }
        if patch:
            stats.update(policy=policy, q=dict(patch.widths), host_proposal_ms=patch.elapsed_ns / 1e6)
        return stats, tokens
    finally:
        gen.close()


def benchmark(args, payload, index, manifest):
    # This is the only entrypoint that imports the live CUDA engine.
    if not args.model.is_dir():
        raise ValueError("Provide a local model directory")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("EXL3_AUTOSPLIT_MARGIN_MB", "32")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for name in ("TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR"):
        folder = Path.cwd() / "cache" / name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(folder))
    dist = importlib.metadata.distribution("exllamav3")
    if dist.version.partition("+")[0] != "1.7.6":
        raise RuntimeError(f"Expected ExLlamaV3 1.7.6, found {dist.version}")
    import exllamav3 as engine
    import torch
    from exllamav3 import model_init
    from exllamav3.generator.ngram import NgramCorpus

    engine_check(Path(engine.__file__).parent, dist.version)
    if not torch.cuda.is_available():
        raise RuntimeError("The live benchmark requires CUDA")
    parser = argparse.ArgumentParser()
    model_init.add_args(parser, default_cache_size=args.ctx, default_chunk_size=256)
    opts = parser.parse_args(
        [
            "-m",
            str(args.model),
            "-cs",
            str(args.ctx),
            "-ambs",
            "1",
            "-gs",
            args.gpu_split,
            "-cq",
            "4",
            "-nw",
        ]
    )
    torch.set_grad_enabled(False)
    start = time.perf_counter()
    model, _, cache, tok = model_init.init(opts, min_draft_len=15, progress=False)
    if cache.max_history < 15:
        raise RuntimeError("Need at least 15 tokens of recurrent rollback")
    bank = restore(NgramCorpus, tok, payload, manifest["metadata"])
    prompts = [
        "Write Python code to group a stream of log records by service. Include type hints and docstrings.",
        "Inspect the current directory and report its Git status using a bash command. Explain the command.",
        "Change each enabled value to true. Return only JSON lines.\n"
        + "\n".join(json.dumps({"id": i, "enabled": False, "label": f"service-{i}"}) for i in range(32)),
    ]
    if args.prompts:
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(s, str) and s for s in prompts)
        ):
            raise ValueError("Expected a JSON array of nonempty text strings")
    stable = True
    with torch.inference_mode():
        prime(torch, model, cache, args.ctx)
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "engine": dist.version,
                    "setup_s": time.perf_counter() - start,
                    "ctx": args.ctx,
                    "cache": "Q4",
                }
            ),
            flush=True,
        )
        for i, prompt in enumerate(prompts):
            message = "<|start|>user<|message|>" + prompt + "<|eot|><|start|>assistant to="
            ids = (
                tok.encode("<|begin_of_text|>" + message, add_bos=False, encode_special_tokens=True)
                .reshape(1, -1)
                .cpu()
            )
            if ids[0, 0].item() != 200000 or ids[0, 1].item() == 200000:
                raise RuntimeError("Unexpected Muse BOS encoding")
            if ids.numel() + args.tokens + 16 > args.ctx:
                raise ValueError("Input and draft reserve exceed target cache")
            ref = None
            for mode in ("native", "native", "live", "turbo"):
                stats, out = sample(
                    engine, torch, model, cache, tok, bank, index, mode, ids, args.tokens, args.policy
                )
                stats.update(prompt_index=i, prompt_ids=ids.numel())
                if ref is None:
                    ref = out
                else:
                    stats["equal_to_first_native"] = out == ref
                    stats["common_prefix"] = next(
                        (j for j, (a, b) in enumerate(zip(ref, out)) if a != b), len(out)
                    )
                    stable = stable and out == ref
                print(json.dumps(stats), flush=True)
    return 0 if stable else 2


def main():
    portable = HERE.is_file() and zipfile.is_zipfile(HERE)
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="CPU package integrity only (default)")
    action.add_argument(
        "--run", action="store_true", help="Load the local Q4 CUDA target and compare greedy IDs"
    )
    p.add_argument("--model", type=Path, help="Local model directory, default ./models/" + MODEL)
    p.add_argument("--ctx", type=int, choices=(16384, 32768), default=16384)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--policy", choices=("adaptive", "select", "balanced", "priced"), default="adaptive")
    p.add_argument("--gpu-split", default="8")
    p.add_argument(
        "--prompts", type=Path, help="Local JSON array of plain user messages, never used for building"
    )
    if not portable:
        p.add_argument("--size", type=int, choices=(50, 150, 300), default=150)
    args = p.parse_args()
    if args.tokens < 17:
        p.error("Use --tokens >= 17 for decode timing")
    if args.run and args.model is None:
        args.model = Path.cwd() / "models" / MODEL
    if portable:
        payload, index, m = bundled(HERE, args.model)
    else:
        payload, index, m = load_files(args.size, model=args.model)
    print(
        json.dumps(
            {
                "checked": True,
                "sam_sha256": m["sha256"],
                "csr_bytes": m["metadata"]["payload_bytes"],
                "ranking_bytes": index.words.nbytes,
                "contexts": m["index"]["contexts"],
                "draft_device_bytes": 0,
                "mode": "gpu" if args.run else "integrity",
            }
        ),
        flush=True,
    )
    return benchmark(args, payload, index, m) if args.run else 0


if __name__ == "__main__":
    raise SystemExit(main())
