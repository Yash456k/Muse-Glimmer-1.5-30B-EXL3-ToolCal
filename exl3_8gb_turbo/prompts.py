# SPDX-License-Identifier: Apache-2.0
"""Render the pinned Muse template with one BOS. Extract only the final user channel."""

import ast
import json
import re

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .placement import fingerprint

TEMPLATE = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
DATASET = "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
BOS = "<|begin_of_text|>"
EOT = "<|eot|>"


class Generation(Extension):
    tags = frozenset({"generation"})

    def parse(self, parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True))


def template(path):
    if fingerprint(path) != TEMPLATE:
        raise ValueError("Use the pinned target chat_template.jinja")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
    return env.from_string(path.read_text(encoding="utf-8"))


def render(renderer, content):
    result = renderer.render(
        messages=[dict(role="user", content=content)],
        bos_token=BOS,
        current_date="2026-12-28",
        reasoning_effort="low",
        add_generation_prompt=True,
    )
    if not result.startswith(BOS) or result.count(BOS) != 1 or not result.endswith("<|start|>assistant"):
        raise ValueError("Unexpected Muse prompt boundaries")
    return result


def encode(tok, text):
    return tok.encode(text, add_bos=False, encode_special_tokens=True).flatten().tolist()


def stop_ids(tok):
    ids = encode(tok, EOT)
    if ids != [200008]:
        raise ValueError("Unexpected end-of-turn token")
    return ids


def final_channel(text):
    _, marker, answer = text.rpartition(" to=user<|message|>")
    return answer.split(EOT, 1)[0].strip() if marker else ""


def problems(path):
    if fingerprint(path) != DATASET:
        raise ValueError("Expected the unpacked HumanEvalPlus v0.1.10 JSONL")
    tasks = {row["task_id"]: row for row in map(json.loads, path.read_bytes().splitlines())}
    for i in range(164):
        task = tasks[f"HumanEval/{i}"]
        yield task, human_prompt(task["prompt"])[0]["content"]


def final_text(message):
    text = message.get("content") or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if any(tag in text for tag in ("<think>", "<|channel|>analysis", "to=self<|message|>")):
        return ""
    return text.strip()


def extract(message, entry):
    text = final_text(message)
    snippets = re.findall(
        r"^" + chr(96) * 3 + r"(?:python3?|py)?[ \t]*\r?\n(.*?)(?:\n" + chr(96) * 3 + r"|\Z)",
        text,
        re.DOTALL | re.MULTILINE | re.IGNORECASE,
    ) or [text]
    for code in reversed(snippets):
        try:
            module = ast.parse(code)
        except (ValueError, SyntaxError):
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name == entry for n in module.body):
            return code.strip() + "\n"
    return ""


def human_prompt(prompt):
    return [
        {
            "role": "user",
            "content": "Implement the following Python function. Return only a single Python "
            "code block with all imports and the complete function. Do not include tests.\n\n" + prompt,
        }
    ]
