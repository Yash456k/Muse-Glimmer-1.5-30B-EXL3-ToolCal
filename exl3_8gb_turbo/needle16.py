# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

DEPTHS = [25, 50, 75, 90]


def sha(x):
    return hashlib.sha256(x).hexdigest()


def make_needle(lines):
    chunks, expected = [], {}
    depths = {lines * d // 100: d for d in DEPTHS}
    for i in range(lines):
        if i in depths:
            d = depths[i]
            key = sha(f"parcel-{d}".encode())[:12]
            code = f"return (x * {131 + d}) ^ {9007 + 13 * d}"
            expected[str(d)] = [key, code]
            chunks.append(f"Station S{d} receipt {key}\ndef patch_{d}(x):\n    {code}\n")
        chunks.append(
            f"Station A{i} receipt {sha(str(i).encode())[:12]} | batch {i % 97} cleared without changes.\n"
        )
    chunks.append(
        "Retrieve stations S25, S50, S75, S90 and their matching patch functions. "
        "Return ONLY a JSON object keyed by depth as a string, each value a two-element array "
        "containing the receipt and exact return statement including the word return."
    )
    return "".join(chunks), expected


def needle_score(answer, expected):
    try:
        result = json.loads(answer.strip().removeprefix(chr(96) * 3 + "json").strip(chr(96)).strip())
    except ValueError:
        result = {}
    if not isinstance(result, dict):
        result = {}
    hits = {}
    for depth, pair in expected.items():
        value = result.get(depth)
        hits[depth] = [
            isinstance(value, list) and len(value) == 2 and value[i] == v for i, v in enumerate(pair)
        ]
    return hits
