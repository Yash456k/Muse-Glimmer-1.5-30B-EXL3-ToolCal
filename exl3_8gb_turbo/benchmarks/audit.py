# SPDX-License-Identifier: Apache-2.0
"""Cross-check two head replays and independent decodes without emitting token IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def _check(condition, what):
    if not condition:
        raise ValueError(f"Inconsistent evidence for {what}")


def _load(path, records, name):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _check(all(r[name + "_sha256"] == digest for r in records), name)
    return torch.load(path, weights_only=True, map_location="cpu")


def _split(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)


def audit(stock, screened, repeat, replay, states, paths):
    first = _load(states, [stock, screened], "states")
    second = _load(paths, [repeat, replay], "paths")
    diag = screened["diagnostic"]
    _check(first["top"].tolist() == diag["stock_ids"], "stock top IDs")
    _check(first["val"].tolist() == diag["stock_vals"], "stock top values")
    _check(first["winner"].tolist() == diag["stock_winners"], "stock winners")
    _check(torch.equal(first["generated"], first["winner"]), "capture replay")
    _check(stock["prompts"] == screened["prompts"] == repeat["prompts"], "prompts")
    delta = (torch.tensor(diag["forced_vals"]) - first["val"].float()).abs()
    first_misses = sum(
        a != b for a, b in zip(screened["k256"]["winners"], diag["stock_winners"], strict=True)
    )
    out = {
        "capture_rows": len(first["winner"]),
        "first_wrong": first_misses,
        "forced_entries": delta.numel(),
        "forced_changed": int((delta > 0).sum()),
        "forced_winner_changed_value": int((delta[:, 0] > 0).sum()),
        "max_forced_error": float(delta.max()),
        "mean_forced_error": float(delta.mean()),
        "splits": [],
    }
    start = 0
    for task, capture in stock["capture"].items():
        baseline = screened["stock"]["runs"][task]["ids"]
        old = stock["stock"]["runs"][task]["ids"]
        for k in (256, 512, 1024):
            candidate = screened["decode" + str(k)]["runs"][task]["ids"]
            i = _split(baseline, candidate)
            if i is None:
                continue
            j = start + i
            pair = diag["stock_ids"][j][:2]
            _check(baseline[:i] == capture["ids"][:i] == candidate[:i], "prefix")
            out["splits"].append(
                {
                    "prompt": task,
                    "k": k,
                    "position": i,
                    "stock_vs_stock_first_split": _split(old, baseline),
                    "split_pair_is_recorded_top_two": set(pair) == {candidate[i], baseline[i]},
                    "both_retained_in_recorded_replay": set(pair) <= set(screened[f"k{k}"]["final_ids"][j]),
                    "recorded_gap": float(first["val"][j, 0] - first["val"][j, 1]),
                    "max_pair_rescore_error": float(delta[j, :2].max()),
                }
            )
        start += capture["n"]
    _check(start == len(first["winner"]), "capture lengths")
    rows = drift = compared = wrong = ties = 0
    max_abs = 0.0
    for key, trace in second.items():
        native = replay["audit"][key]
        _check(trace["ids"].tolist() == native["generated"], "repeat generation")
        gold = torch.tensor(native["resident"])
        rows += len(gold)
        wrong += int((gold != trace["256"]).sum())
        ties += sum(a == b for a, b in native["val2"])
        label, name = key.split("_", 1)
        if label == "resident":
            continue
        control = second["resident_" + name]
        _check(torch.equal(trace["ids"], control["ids"]), "repeat prefix")
        diff = (trace["x"].float() - control["x"].float()).abs().amax(-1)
        compared += diff.numel()
        drift += int((diff > 0).sum())
        max_abs = max(max_abs, float(diff.max()))
    return {
        **out,
        "repeat_rows": rows,
        "repeat_wrong": wrong,
        "repeat_native_ties": ties,
        "compared": compared,
        "changed_inputs": drift,
        "max_hidden_delta": max_abs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "screened", "repeat", "replay", "states", "paths"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (args.stock, args.screened, args.repeat, args.replay)
    ]
    print(json.dumps(audit(*records, args.states, args.paths), indent=2))


if __name__ == "__main__":
    main()
