# SPDX-License-Identifier: Apache-2.0
"""Single-process Win8GB reproduction. Only stock Generator / Job owns the KV and sampling."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import closing, nullcontext
from importlib.metadata import version
from pathlib import Path

import torch

from . import long96k
from .gate16 import Routing
from .monitor import Peak
from .placement import (
    DRAFT,
    SETTINGS,
    WEIGHTS,
    HeadSwapLMHead,
    M,
    clean,
    configure,
    load_draft,
    load_target,
    map_inputs,
    mem,
    verify,
)
from .prompts import encode, extract, final_channel, problems, render, stop_ids, template
from .sam_turbo_wrapper import GENERATOR_OPTIONS, attach_sam
from .workloads import suite


def id_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def generate(gen, tok, name, inp, count, hw, *, stop=False, proposer=None):
    import exllamav3 as e

    if len(inp) + count + 272 >= gen.max_total_tokens:
        raise ValueError("Request exceeds cache capacity")
    job = e.Job(
        input_ids=torch.tensor([inp]),
        max_new_tokens=count,
        sampler=e.GreedySampler(),
        stop_conditions=stop_ids(tok) if stop else [],
        decode_special_tokens=True,
        seed=0,
    )
    router = Routing(gen) if gen.draft_model is not None else None
    proposal = proposer(job) if proposer else None
    rounds = Counter()
    accepted = Counter()
    probes = prev = last = 0
    ids = []
    eos = {}
    first = None
    low = torch.cuda.mem_get_info()[0] / M
    with router.install() if router else nullcontext():
        torch.cuda.synchronize()
        start = time.perf_counter()
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for event in gen.iterate():
                if event.get("stage") == "error":
                    raise RuntimeError(str(event.get("error", event)))
                if event.get("token_ids") is not None:
                    ids.extend(event["token_ids"].flatten().tolist())
                if event.get("eos_reason"):
                    eos = {
                        k: event.get(k)
                        for k in ("eos_reason", "eos_triggering_token_id", "cached_tokens", "new_tokens")
                    }
            pos = job.sequences[0].kv_position
            low = min(low, torch.cuda.mem_get_info()[0] / M)
            if job.new_tokens == prev:
                if pos - last >= 8192:
                    print("Prefill", pos, flush=True)
                    last = pos
                continue
            if first is None:
                torch.cuda.synchronize()
                first = time.perf_counter()
                nf = job.new_tokens
                if pos < len(inp) - 1:
                    raise RuntimeError("Prompt was not fully processed")
            if router:
                source = router.source
                n = job.new_tokens - prev - 1
                if source != "fallback" and tuple(job.draft_stats[-1]) != (job.new_tokens, 15, n):
                    raise RuntimeError("Unexpected draft statistics")
                probes += int(router.gate.probe)
                router.gate.commit(source, n)
                rounds[source] += 1
                accepted[source] += n
            prev = job.new_tokens
        torch.cuda.synchronize()
        finish = time.perf_counter()
    if (
        first is None
        or prev != len(ids) + int(eos.get("eos_reason") == "stop_token")
        or (not stop and prev != count)
    ):
        raise RuntimeError("Incomplete token stream")
    row = dict(
        prompt_tokens=len(inp),
        prompt_sha256=id_hash(inp),
        ids_sha256=id_hash(ids),
        stop=eos,
        first_tokens=nf,
        first_s=first - start,
        decode_tokens=prev - nf,
        decode_s=finish - first,
        decode_tps=(prev - nf) / (finish - first) if prev > nf else None,
        wall_s=finish - start,
        wall_tps=prev / (finish - start),
        min_cuda_free_mib=low,
        peak_nvml_mib=hw.peak(start),
    )
    if router:
        nd = rounds["dflash2"] + rounds["ngram"]
        if (
            job.accepted_draft_tokens != sum(accepted.values())
            or len(job.draft_stats) != nd
            or job.accepted_draft_tokens + job.rejected_draft_tokens != nd * 15
        ):
            raise RuntimeError("Generator counters disagree with gate")
        row.update(rounds=dict(rounds), accepted=dict(accepted), probes=probes, flushes=len(router.flushes))
    if proposal:
        row.update(widths=dict(proposal.widths), accepted=job.accepted_draft_tokens)
    print(name, json.dumps(row), flush=True)
    return row, ids, tok.decode(torch.tensor([ids]), decode_special_tokens=True)[0]


def short_generator(model, cache, tok, draft=None, dc=None):
    from exllamav3 import Generator

    return Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        draft_model=draft,
        draft_cache=dc,
        num_draft_tokens=15 if draft else 0,
        hybrid_draft_tokens=15 if draft else 0,
        max_batch_size=1,
        max_chunk_size=256,
        recurrent_cache_size=0,
        rolling_checkpoint=False,
        record_draft_stats=True,
        dynamic_draft_tokens=False,
        ngram_match_min=0,
        sparse_draft_head=0,
    )


def long_session(args, model, cache, tok, meta, hw):
    from exllamav3 import Generator

    cache = long96k.resize(model, cache)
    meta.update(
        context=long96k.CTX,
        q4_mib=sum(m.storage_size() for m in cache.layers.values()) / M,
        recurrent_mib=sum(m.storage_size() for m in cache.recurrent_layers.values()) / M,
        neural_draft=False,
        proposer="adaptive live suffixes",
    )
    if meta["q4_mib"] != 351 or cache.num_slots != 1:
        raise RuntimeError("Unexpected 96K cache")
    proposer = attach_sam
    bank = None
    if args.bank_dir:
        from .long96k import loose_bank

        bank, proposer = loose_bank(args.bank_dir, args.target, tok, meta)
    long96k.prime(torch, model, cache, long96k.CTX)
    clean()
    with closing(
        Generator(
            model=model,
            cache=cache,
            tokenizer=tok,
            max_chunk_size=256,
            recurrent_cache_size=1024**3,
            recurrent_checkpoint_interval_pp=15360,
            record_draft_stats=True,
            dynamic_draft_tokens=False,
            **GENERATOR_OPTIONS,
        )
    ) as gen:
        gen.ngram_corpus = bank
        for name, inp in long96k.requests(tok, meta):
            row, _, text = generate(gen, tok, name, inp, 768, hw, stop=True, proposer=proposer)
            row.update(long96k.check(name, text, meta["expected"]))
            meta["runs"][name] = row
            print(name, "checks", long96k.check(name, text, meta["expected"]), flush=True)
            if args.save_answers:
                (args.save_answers / (name + ".txt")).write_text(text, encoding="utf-8")


def short_session(args, model, cache, tok, meta, hw):
    draft, dc = load_draft(args.draft, meta) if args.mode == "dflash2" else (None, None)
    with closing(short_generator(model, cache, tok, draft, dc)) as gen:
        if args.prompt:
            inp = encode(tok, render(template(args.target / "chat_template.jinja"), args.prompt))
            row, _, text = generate(gen, tok, "chat", inp, args.max_tokens, hw, stop=True)
            meta["runs"]["chat"] = row
            answer = final_channel(text)
            if not answer:
                raise RuntimeError("No complete user channel. Increase --max-tokens.")
            print(answer, flush=True)
            return
        prompts = suite()
        warm = encode(tok, prompts["cold_python"])[:32]
        meta["warmup"] = generate(gen, tok, "warmup", warm, 48, hw)[0]
        clean()
        if args.humaneval:
            renderer = template(args.target / "chat_template.jinja")
            with args.solutions.open("x", encoding="utf-8") as out:
                for task, content in problems(args.humaneval):
                    name = task["task_id"]
                    inp = encode(tok, render(renderer, content))
                    row, _, text = generate(gen, tok, name, inp, 4096, hw, stop=True)
                    meta["runs"][name] = row
                    code = extract({"content": final_channel(text)}, task["entry_point"])
                    print(json.dumps(dict(task_id=name, solution=code)), file=out, flush=True)
        else:
            for name, text in prompts.items():
                meta["runs"][name] = generate(gen, tok, name, encode(tok, text), 128, hw)[0]


def run(args, meta, hw):
    model, cache, tok, head = load_target(args.target, 16384)
    meta.update(embedding_bytes=map_inputs(model), target_loaded=mem(), context=16384)
    stop_ids(tok)
    if args.mode == "stock" and not args.prompt and not args.humaneval:
        inp = encode(tok, suite()["file_edit"])
        with closing(short_generator(model, cache, tok)) as gen:
            row, baseline, _ = generate(gen, tok, "native", inp, 16, hw)
            meta["runs"]["native"] = row
        del gen
    swap = HeadSwapLMHead(head, args.backend)
    meta.update(screen=type(swap.screen).__name__, after_swap=mem())
    try:
        if args.mode == "long96k":
            long_session(args, model, cache, tok, meta, hw)
        elif args.mode == "stock" and not args.prompt and not args.humaneval:
            with closing(short_generator(model, cache, tok)) as gen:
                row, ids, _ = generate(gen, tok, "screen", inp, 16, hw)
                meta["runs"]["screen"] = row
                meta.update(
                    exact_ids=ids == baseline,
                    matched=sum(a == b for a, b in zip(ids, baseline)),
                    tested=len(ids),
                )
        else:
            short_session(args, model, cache, tok, meta, hw)
    finally:
        swap.screen.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path("models/target"))
    parser.add_argument("--draft", type=Path, default=Path("models/draft"))
    parser.add_argument("--mode", choices=("stock", "dflash2", "long96k"), required=True)
    parser.add_argument("--backend", choices=("auto", "tiled", "torch"), default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--bank-dir", type=Path, help="Optional loose SAM 150 directory")
    parser.add_argument("--save-answers", type=Path, help="Save 96K responses locally")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt")
    group.add_argument("--humaneval", type=Path, help="Unpacked HumanEvalPlus v0.1.10 JSONL")
    parser.add_argument("--solutions", type=Path, default=Path("solutions.jsonl"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    if args.mode == "long96k" and (args.prompt or args.humaneval):
        parser.error("long96k uses a fixed synthetic archive")
    if args.mode != "long96k" and (args.bank_dir or args.save_answers):
        parser.error("--bank-dir and --save-answers are specific to long96k")
    if args.save_answers:
        args.save_answers.mkdir(parents=True, exist_ok=False)
    configure()
    if args.verify_weights:
        verify(args.target, WEIGHTS)
    if args.mode == "dflash2":
        verify(args.draft, DRAFT)
    with Peak() as hw, torch.inference_mode():
        meta = dict(
            mode=args.mode,
            device=torch.cuda.get_device_name(),
            driver=hw.nv.nvmlSystemGetDriverVersion(),
            torch=str(torch.__version__),
            exllamav3=version("exllamav3"),
            settings=SETTINGS,
            host_reserve_mb=os.getenv("EXL3_HOST_MEM_RESERVE_MB"),
            before=mem(),
            runs={},
        )
        run(args, meta, hw)
        meta.update(peak_nvml_mib=hw.peak(), samples=len(hw.samples), peak_temp_c=max(hw.temps))
    report = json.dumps(meta, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
    if meta.get("exact_ids") is False:
        raise SystemExit("Native and screened IDs differ on this test")
    if args.mode == "long96k" and meta["runs"]["needle"]["strict"] != 8:
        raise SystemExit("Needle retrieval failed")


if __name__ == "__main__":
    main()
