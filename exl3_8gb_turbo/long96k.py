# SPDX-License-Identifier: Apache-2.0
"""Shared-prefix retrieval, edit and rewrite with one 96K Q4 cache."""

import ast
import json
import re

from .needle16 import make_needle, needle_score
from .prompts import encode
from .workloads import suite

CTX = 98304


def resize(model, cache):
    import torch
    from exllamav3 import Cache, CacheLayer_quant

    assert len(cache.free_list) == cache.num_slots == 1 and model.pipeline is None
    for m in model.get_cache_layers() + model.get_recurrent_layers():
        m.bc_attn.clear()
    cache.detach_from_model()
    for layer in [*cache.layers.values(), *cache.recurrent_layers.values()]:
        layer.free()
    from .placement import clean

    clean()
    cache = Cache(
        model,
        max_num_tokens=CTX,
        max_batch_size=1,
        max_history=32,
        layer_type=CacheLayer_quant,
        k_bits=4,
        v_bits=4,
    )
    for layer in [*cache.layers.values(), *cache.recurrent_layers.values()]:
        layer.alloc(torch.device("cuda:0"))
    cache.initialized = True
    return cache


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


def requests(tok, meta):
    system = "<|begin_of_text|><|start|>system<|message|>You are a coding assistant. Respond directly to the user. Follow the requested output format exactly.<|eot|><|start|>user<|message|>"
    end = "<|eot|><|start|>assistant to=user<|message|>"
    n = 3900
    for _ in range(6):
        txt, expected = make_needle(n)
        records, question = txt.split("Retrieve stations ", 1)
        prefix = system + "Here is the station archive.\n" + records + "End of station archive.\n\n"
        size = len(encode(tok, prefix))
        if 92200 <= size <= 92800:
            break
        n = round(n * 92500 / size)
    assert 91700 < size < 93500
    tasks = suite()
    tasks = {k: tasks[k].split("<|start|>user<|message|>")[1] for k in ("file_edit", "jsonl")}
    tasks = {"needle": "Retrieve stations " + question + end, **tasks}
    meta.update(
        prefix_tokens=size,
        lines=n,
        expected=expected,
        offset={
            d: len(encode(tok, prefix[: prefix.index("Station S" + d + " receipt")])) for d in expected
        },
    )
    for name, suffix in tasks.items():
        inp = encode(tok, prefix + suffix)
        if not 90000 <= len(inp) <= 95000:
            raise RuntimeError("Unexpected archive token count")
        yield name, inp


def check(name, answer, expected):
    """Check structure only for generated Python. Never execute it in the inference process."""
    if name == "needle":
        hits = needle_score(answer, expected)
        return {"hits": hits, "strict": sum(sum(pair) for pair in hits.values())}
    if name == "jsonl":
        records = suite()["jsonl"].split("without fences.\n")[1].split("<|eot|>")[0]
        rows = []
        for line in records.splitlines():
            obj = json.loads(line)
            if obj["latency_ms"] > 500:
                obj.update(level="warn", retry=True)
            rows.append(json.dumps(obj, separators=(",", ":")))
        return {"exact_12_records": answer.strip() == "\n".join(rows)}
    match = re.search(r"```python\s*(.*?)```", answer, re.DOTALL)
    code = match[1] if match else answer
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"edit_structure": False}
    names = {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}
    return {
        "edit_structure": {"by_customer", "format_report", "utc_now"} <= names
        and "defaultdict" in code
        and "timezone.utc" in code
        and "datetime.utcnow" not in code
    }


def loose_bank(folder, target, tok, meta):
    """Optional offline data. Use the public SAM Turbo reader installed alongside this package."""
    from importlib.metadata import version
    from pathlib import Path

    import exllamav3
    from exllamav3.generator.ngram import NgramCorpus
    from sam_turbo import sam_turbo_bench as sam

    sam.engine_check(Path(exllamav3.__file__).parent, version("exllamav3"))
    path, index, manifest = sam.load_files(150, folder=folder, model=target)
    bank = NgramCorpus(path, tok)
    meta.update(
        proposer="adaptive live + frozen 150",
        bank_sha256=manifest["sha256"],
        index_sha256=manifest["index"]["sha256"],
    )
    return bank, lambda job: sam.attach(job, index, "adaptive")
