# SPDX-License-Identifier: Apache-2.0
"""Synthetic, self-contained tasks. No user files or generated model answers required."""


def prompts():
    system = "<|begin_of_text|><|start|>system<|message|>You are a coding assistant. Respond directly to the user. Follow the requested output format exactly.<|eot|>"
    user = "<|start|>user<|message|>"
    bot = "<|eot|><|start|>assistant to=user<|message|>"
    file = """from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


@dataclass(frozen=True)
class Event:
    name: str
    customer: str
    duration_ms: int
    created_at: datetime
    failed: bool = False


def by_customer(events: Iterable[Event]) -> dict[str, list[Event]]:
    groups: dict[str, list[Event]] = {}
    for event in events:
        groups.setdefault(event.customer, []).append(event)
    return groups


def format_report(events: Iterable[Event]) -> str:
    lines = ["customer,count,total_ms,failed"]
    for customer, rows in sorted(by_customer(events).items()):
        count = len(rows)
        total = sum(row.duration_ms for row in rows)
        failed = sum(row.failed for row in rows)
        lines.append(f"{customer},{count},{total},{failed}")
    return "\\n".join(lines)


def utc_now() -> datetime:
    return datetime.utcnow()
"""
    source = """import json
from pathlib import Path


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def save_config(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\\n")
"""
    logs = "\n".join(
        '{"ts":"2026-11-18T10:%02d:00Z","service":"worker-%s","job_id":%d,"level":"info","latency_ms":%d,"retry":false}'
        % (i, "ab"[i % 2], 41382 + i, t)
        for i, t in enumerate([32, 823, 45, 41, 651, 55, 47, 38, 34, 901, 28, 21])
    )
    return dict(
        edit=system
        + user
        + "Refactor reports.py. Replace datetime.utcnow() with a timezone-aware UTC datetime and use collections.defaultdict to group events. Preserve the public API, formatting and all other lines. Return the entire updated file in a single Python code block.\n```python\n"
        + file
        + "```"
        + bot,
        tools=system
        + user
        + "Inspect config.py and fix the failing tests. Preserve error reporting for bad JSON."
        + "<|eot|><|start|>assistant to=terminal<|message|>cat config.py && pytest -q<|eom|><|start|>terminal to=assistant<|message|>"
        + source
        + "\nFAILED test_config.py::test_save_nested - FileNotFoundError: /tmp/state/config.json\nFAILED test_config.py::test_load_empty - JSONDecodeError: Expecting value: line 1 column 1\n2 failed, 12 passed in 0.18s"
        + "<|eot|><|start|>assistant to=user<|message|>The parent directory is missing on save, and loading an empty file tries to parse JSON."
        + "<|eot|>"
        + user
        + "Summarize in one sentence, then show the full corrected config.py as a Python block. Only change those two behaviors. Keep all other code intact."
        + bot,
        logs=system
        + user
        + 'Correct this JSONL export. For records with latency_ms over 500, set level to "warn" and retry to true. Preserve all records, key order and exact compact formatting. Return JSONL only, one object per line, without fences.\n'
        + logs
        + bot,
        cold=system
        + user
        + "Write a Python implementation of an LRU cache from scratch using a doubly linked list and a dictionary. Use O(1) get and put. Include the node class, type hints, eviction, and a small example with assertions. Do not use OrderedDict. Return one Python code block."
        + bot,
    )


def suite():
    items = prompts()
    return {
        "cold_python": items["cold"],
        "tool_agent": items["tools"],
        "file_edit": items["edit"],
        "jsonl": items["logs"],
        "prose": (
            "<|begin_of_text|><|start|>system<|message|>You are a writer.<|eot|><|start|>user<|message|>"
            "Write a 700 word first-person story about a night-shift baker who finds a letter in a library book. "
            "Begin with the first line of the letter. Include dialogue and concrete details."
            "<|eot|><|start|>assistant to=user<|message|>"
        ),
    }
