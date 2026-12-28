"""Public-only bank builder. No inputs from the replay harness or arbitrary paths."""

import importlib.metadata as md
import json
import re
import struct
import sys
import sysconfig
from pathlib import Path

import numpy as np
import torch
import zstandard
from lookup_env import TOKEN_FILES, cpu_ext, load_bank, sha, tokenizer

BASE = Path(__file__).resolve().parent
MODULES = """abc argparse ast base64 bisect calendar cmd code codecs collections
colorsys concurrent/futures contextlib copy csv dataclasses datetime difflib dis
email enum filecmp fileinput fnmatch fractions functools genericpath gettext glob
graphlib gzip hashlib heapq html http inspect io ipaddress itertools json linecache
logging mimetypes numbers operator pathlib pickle platform plistlib pprint queue
random re sched secrets selectors shlex shutil signal socket socketserver sqlite3
statistics string stringprep struct subprocess sysconfig tarfile tempfile textwrap
threading timeit token tokenize traceback types typing urllib uuid warnings weakref
xml/etree zipfile zoneinfo asyncio decimal posixpath configparser os _pydatetime
_collections_abc _pydecimal _strptime _weakrefset _pyio _colorize""".split()
LIMITS = {50: 1_166_000, 150: 3_540_000, 300: 6_850_000}
DENY = re.compile(r"human[ _-]?eval|(?:^|\W)mbpp\b|swe[ _-]?bench|agent[ _-]?24|evalplus", re.IGNORECASE)
STDLIB = Path(sysconfig.get_path("stdlib")).resolve()
LIB = Path(sysconfig.get_path("purelib")).resolve()


def language():
    # Short independent clauses, no named tasks, examples with concrete inputs, or solutions.
    for obj in [
        "data",
        "values",
        "items",
        "rows",
        "lines",
        "numbers",
        "text",
        "s",
        "seq",
        "arr",
        "nums",
        "result",
        "lst",
        "a",
        "b",
    ]:
        for var in ["x", "i", "item", "value", "n", "ch", "num"]:
            for expr in (var, f"{var} * 2", f"str({var})", f"{var}.strip()"):
                yield f"    return [{expr} for {var} in {obj} if {var}]\n"
            yield f"    result = []\n    for {var} in {obj}:\n        if {var} is not None:\n            result.append({var})\n"
            yield f"    for i, {var} in enumerate({obj}):\n        if {var} == target:\n"
        for f in ["len", "sorted", "min", "max", "sum", "set", "list", "reversed"]:
            yield f"    if not {obj}:\n        return None\n    return {f}({obj})\n"
        yield f"    for i in range(len({obj})):\n        for j in range(i + 1, len({obj})):\n"
        yield f"    return ''.join({obj})\n"
        yield f"    for i in range(1, len({obj})):\n        if {obj}[i] < {obj}[i - 1]:\n"
        for t in ("List[int]", "List[str]", "str", "int", "list[int]", "List[float]"):
            yield f'def process({obj}: {t}) -> {t}:\n    """Return a new value computed from the input.\n\n    Args:\n        {obj}: Input to process.\n    """\n'
    for line in (
        "from collections import Counter",
        "from collections import defaultdict",
        "import math",
        "import re",
        "from typing import List, Tuple, Optional",
        "import itertools",
        "from pathlib import Path",
        "import json",
    ):
        yield f"\n    {line}\n\n    "
        yield f"\n```python\n{line}\n\ndef "
    for verb in ("check", "read", "inspect", "write", "update", "find", "verify", "review", "run"):
        for obj in (
            "the file",
            "the directory",
            "the repository",
            "the output",
            "the code",
            "the changes",
            "the tests",
            "the implementation",
            "the script",
            "the result",
        ):
            for start in ("I'll", "I need to", "Let me", "Now I'll", "First, I'll", "We need to"):
                msg = f"{start} {verb} {obj}."
                for channel in ("self", "commentary"):
                    yield f"<|start|>assistant to={channel}<|message|>{msg}<|eom|><|start|>assistant to="
    for obj in (
        "list",
        "string",
        "number",
        "function",
        "array",
        "input",
        "element",
        "value",
        "dictionary",
        "sequence",
        "integer",
        "character",
        "result",
        "set",
        "tuple",
    ):
        for verb in ("find", "check", "return", "count", "get", "compute", "sort", "compare"):
            for intro in (
                "We need to",
                "I need to",
                "The function should",
                "We can",
                "Then we",
                "We want to",
            ):
                yield f"{intro} {verb} the {obj}. If the {obj} is empty, we can return "
        for start in ("Let me think", "Let's think", "We need to think", "I should think"):
            yield f"<|start|>assistant to=self<|message|>{start} about the problem. The input is a {obj} "
            yield f"{start} about edge cases. What if the {obj} is "
        for intro in ("For example,", "In this case,", "So", "However,", "That means", "Now", "Also,"):
            yield f"{intro} if the {obj} is not in the list, then we should return "
            yield f"{intro} we can use a {obj} to keep track of the "
        yield f"The time complexity is O(n) and the space complexity is O(n), where n is the length of the {obj}."
    for start in ("We need to", "I need to", "Let's", "We can", "I'll", "Let me"):
        for phrase in (
            "implement the function",
            "solve this problem",
            "think step by step",
            "check the examples",
            "look at the examples",
            "consider the edge cases",
            "make sure that the",
            "use a loop to",
            "write the code",
            "test the function",
            "understand the problem",
            "handle the case where",
            "figure out how to",
        ):
            yield f"<|start|>assistant to=self<|message|>{start} {phrase} "
            yield f"\n\n{start} {phrase}.\n\n"
    for channel, end in (("user", "<|eot|>"), ("self", "<|eom|>"), ("commentary", "<|eom|>")):
        for msg in (
            "Done.",
            "Here is the code.",
            "The tests pass.",
            "The implementation is complete.",
            "\n```python\ndef ",
            "```python\nfrom typing import ",
            "```python\ndef ",
            "```json\n{",
        ):
            yield f"<|start|>assistant to={channel}<|message|>{msg}{end}"


def tools():
    for path in (
        ".",
        "src",
        "tests",
        "README.md",
        "main.py",
        "src/app.py",
        "pyproject.toml",
        "package.json",
        "lib",
        "docs",
        "config.json",
        "index.js",
        "setup.py",
        "script.sh",
    ):
        for cmd in (
            "ls -la",
            "cat",
            "head -n 100",
            "sed -n '1,200p'",
            "find",
            "rg -n 'TODO'",
            "git diff --",
            "python -m pytest -q",
            "wc -l",
            "grep -n",
            "tail -n 50",
            "git status --short",
            "git log --oneline -5",
            "git add",
            "git show HEAD:",
        ):
            yield f'#!/usr/bin/env bash\nset -euo pipefail\ncd "$1"\n{cmd} {path}\n'
            for tool, key in (
                ("bash", "command"),
                ("shell", "command"),
                ("exec_command", "cmd"),
                ("terminal", "command"),
                ("read_file", "path"),
                ("list_files", "path"),
                ("write_file", "path"),
                ("search", "query"),
            ):
                val = path if key == "path" else f"{cmd} {path}"
                yield (
                    f"<|start|>assistant to={tool}<|message|><atem:function_calls>\n"
                    f'<atem:invoke name="{tool}">\n<atem:parameter name="{key}">{val}</atem:parameter>\n'
                    f"</atem:invoke>\n</atem:function_calls><|eot|>"
                )
                yield (
                    f'<|start|>tool {tool}<|message|><tool_output name="{tool}">\n'
                    f"{val}\n</tool_output><|eot|><|start|>assistant to=self<|message|>"
                )
                yield json.dumps({"name": tool, "arguments": {key: val}}, separators=(",", ":"))
                yield (
                    f"<|start|>assistant to=functions.{tool} <|channel|>commentary code<|message|>"
                    + json.dumps({key: val})
                    + "<|call|>"
                )
    for obj in ("file", "dir", "path", "line", "item", "name"):
        yield f'#!/bin/bash\nfor {obj} in "$@"; do\n    if [[ -f "${obj}" ]]; then\n        printf "%s\\n" "${obj}"\n    fi\ndone\n'
        yield f'while IFS= read -r {obj}; do\n  echo "${obj}"\ndone < "$1"\n'
        yield f"const result = data.filter(({obj}) => {obj} != null).map(({obj}) => {obj}.value);\n"


def approved():
    for group, fn in (("idioms", language), ("syntax", tools)):
        for i, doc in enumerate(dict.fromkeys(fn())):
            yield f"{group}/{i}", doc
    # Public implementations only. Installed distributions, never arbitrary project folders.
    yield "lodash/lodash.js", Path("/usr/share/nodejs/lodash/lodash.js").read_text(encoding="utf-8")
    seen = set()
    modules = MODULES + [
        "multiprocessing",
        "tomllib",
        "_pyrepl",
        "importlib",
        "xmlrpc",
        "xml",
        "ctypes",
        "venv",
        "dbm",
        "wsgiref",
        "curses",
        "pydoc_data",
        ".",
    ]
    roots = [("cpython", STDLIB, modules)]
    roots += [(pkg, LIB / pkg, ["."]) for pkg in ("networkx", "mpmath", "jinja2", "click", "packaging")]
    roots += [
        (
            "sympy",
            LIB / "sympy",
            [
                "core",
                "functions",
                "utilities",
                "polys",
                "matrices",
                "sets",
                "solvers",
                "series",
                "calculus",
                "concrete",
                "combinatorics",
                "discrete",
                "geometry",
                "logic",
                "simplify",
                "tensor",
                "integrals",
                "printing",
            ],
        )
    ]
    for name, base, subdirs in roots:
        for sub in subdirs:
            root = base / sub
            if root.is_dir():
                paths = sorted(root.glob("*.py" if name == "cpython" and sub == "." else "**/*.py"))
            else:
                paths = [root.with_suffix(".py")]
            for p in paths:
                key = name + "/" + p.relative_to(base).as_posix()
                if (
                    not p.is_file()
                    or p in seen
                    or p.is_symlink()
                    or p.resolve() != p
                    or re.search(
                        r"(^|/)(_?tests?|bench|example|demo|doctest|fixtures?|vendor|data/)|_test\.py$",
                        key,
                        re.IGNORECASE,
                    )
                ):
                    continue
                seen.add(p)
                doc = p.read_text(encoding="utf-8")
                if not DENY.search(key + "\n" + doc):
                    yield key, doc


def notices():
    d = BASE / "notices"
    d.mkdir(exist_ok=True)
    (d / "CPython.txt").write_bytes((STDLIB / "LICENSE.txt").read_bytes())
    (d / "Lodash.txt").write_bytes(Path("/usr/share/doc/node-lodash/copyright").read_bytes())
    for name in ("networkx", "mpmath", "jinja2", "click", "packaging", "sympy"):
        dist = md.distribution(name)
        for f in dist.files:
            if f.name.lower().startswith("license") and ".dist-info" in str(f):
                (d / f"{name}-{dist.version}-{f.name}.txt").write_bytes(
                    Path(dist.locate_file(f)).read_bytes()
                )


def save(size, raw, ends, provenance, tok, ext):
    ids = np.frombuffer(raw, dtype="<i4")
    sam = ext.BC_SAM()
    sam.reset(len(ids))
    sam.accept_tensor(torch.from_numpy(ids).long())
    sections = [a.numpy() for a in sam.export_csr()]
    del sam
    sections.extend([ids, np.asarray(ends, dtype="<i4")])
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
    descriptors = []
    offset = 0
    for name, arr in zip(names, sections, strict=True):
        offset += -offset % 64
        descriptors.append(
            {"name": name, "offset": offset, "count": arr.size, "dtype": "<i4", "encoding": "byte_planes"}
        )
        offset += arr.nbytes
    meta = {
        "format": "exllamav3.frozen_sam",
        "layout": "csr",
        "compression": "zstd",
        "version": 1,
        "separator": -1,
        "payload_bytes": offset,
        "sections": descriptors,
        "tokenizer": {"files": TOKEN_FILES},
        "token_count": len(ids),
        "document_count": len(ends),
        "state_count": sections[0].size,
        "edge_count": sections[4].size,
        "corpus_sha256": sha(raw),
        "python": sys.version.split()[0],
    }
    header = json.dumps(meta, sort_keys=True).encode()
    file = BASE / f"turbo{size}.sam"
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(struct.pack("<8sIIQ", b"EXL3SAM\0", 1, len(header), offset))
        stream.write(header)
        at = 0
        with zstandard.ZstdCompressor(level=5).stream_writer(stream, closefd=False) as compressed:
            for d, arr in zip(descriptors, sections, strict=True):
                compressed.write(bytes(d["offset"] - at))
                planes = arr.astype("<i4", copy=False).view("u1").reshape(-1, 4).T
                for plane in planes:
                    compressed.write(plane.tobytes())
                at = d["offset"] + arr.nbytes
    del sections, arr, planes
    if load_bank(ext, tok, tmp).metadata != meta:
        raise ValueError("stock loader validation failed")
    tmp.replace(file)
    manifest = {
        "metadata": meta,
        "bytes": file.stat().st_size,
        "sha256": sha(file.read_bytes()),
        "sources": provenance,
    }
    file.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print(size, len(ids), len(ends), offset, manifest["bytes"], manifest["sha256"], flush=True)


def main():
    notices()
    tok, ext = tokenizer(), cpu_ext()
    raw, ends, provenance = bytearray(), [], {}
    targets = iter(
        (size, limit) for size, limit in LIMITS.items() if not sys.argv[1:] or str(size) in sys.argv[1:]
    )
    if sys.argv[1:] and not set(sys.argv[1:]) <= set(map(str, LIMITS)):
        raise SystemExit("Use one or more tiers from 50, 150, 300")
    size, limit = next(targets)
    group = None
    for key, doc in approved():
        if DENY.search(key + "\n" + doc) or key in provenance:
            raise ValueError("Rejected source")
        if group != key.split("/")[0]:
            group = key.split("/")[0]
            print(group, len(raw) // 4, flush=True)
        ids = tok.encode(doc, add_special_tokens=False).ids
        if not ids:
            continue
        raw.extend(np.asarray(ids + [-1], dtype="<i4").tobytes())
        ends.append(len(raw) // 4 - 1)
        provenance[key] = [len(ids), sha(doc.encode())]
        if len(raw) // 4 >= limit:
            save(size, raw, ends, provenance, tok, ext)
            following = next(targets, None)
            if following is None:
                return
            size, limit = following
    raise RuntimeError(f"Insufficient public inputs: {len(raw) // 4}")


if __name__ == "__main__":
    main()
