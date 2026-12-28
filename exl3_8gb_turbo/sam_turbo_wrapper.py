# SPDX-License-Identifier: Apache-2.0
"""Request-local adaptive suffix proposals. Only the engine commits tokens."""

from __future__ import annotations

import weakref
from collections import Counter

import torch

GENERATOR_OPTIONS = {
    "max_batch_size": 1,
    "ngram_match_min": 1,
    "num_draft_tokens": 15,
    "draft_max_rows": 16,
}


def _width(available):
    return next(w for w in (15, 7, 3, 0) if w <= max(0, available))


class LiveRanker:
    """Combine the last five suffix lengths with live and optional corpus matches."""

    def __init__(self):
        self.history = []
        self.positions = {}
        self.prompt_length = None

    def extend(self, tokens):
        if self.prompt_length is None:
            self.prompt_length = len(tokens)
        for token in tokens:
            for n in range(1, min(len(self.history), 5) + 1):
                suffix = tuple(self.history[-n:])
                self.positions.setdefault(suffix, []).append(len(self.history))
            self.history.append(token)

    def propose(self, features, *, limit):
        live, continuation, frozen, corpus = features
        trail = []
        for step in range(limit):
            context = self.history[-5:] + trail
            scores = {}
            for n in range(1, min(len(context), 5) + 1):
                hits = self.positions.get(tuple(context[-n:]))
                if not hits:
                    break
                freq = Counter()
                for pos in hits[-32:]:
                    freq[self.history[pos]] += 2.5 if pos >= self.prompt_length else 1.0
                total = sum(freq.values())
                weight = (0, 0.52, 0.66, 0.76, 0.77, 0.77)[n] * total / (total + 1)
                freq[self.history[hits[-1]]] += min(3.0, total * 0.34)
                _mix(scores, freq, weight)
            for match, tokens, scale in ((frozen, corpus, 0.74), (live, continuation, 1.0)):
                if not match or step >= len(tokens) or trail != tokens[:step]:
                    continue
                length = match + step
                strength = next(
                    w
                    for threshold, w in (
                        (12, 0.94),
                        (7, 0.85),
                        (5, 0.70),
                        (4, 0.49),
                        (3, 0.28),
                        (2, 0.11),
                        (1, 0.025),
                    )
                    if length >= threshold
                )
                _mix(scores, {tokens[step]: 1}, scale * strength * (0.45 if match == 1 and step < 3 else 1))
            if not scores:
                break
            trail.append(max(scores, key=scores.get))
        return trail


def _mix(scores, freq, weight):
    for token in scores:
        scores[token] *= 1 - weight
    unit = weight / sum(freq.values())
    for token, count in freq.items():
        scores[token] = scores.get(token, 0.0) + count * unit


class Proposal:
    """Call attach_sam before enqueue. Discard the state after one request."""

    def __init__(self, job, ranker):
        self.job = weakref.ref(job)
        self.ranker = ranker
        self.committed = []
        self.widths = Counter()

    def __call__(self, draft_length):
        job = self.job()
        if job is None or job.generator is None:
            raise RuntimeError("The job must be enqueued")
        gen = job.generator
        if (
            len(job.sequences) != 1
            or gen.max_batch_size != 1
            or gen.ngram_match_min != 1
            or gen.num_draft_tokens != 15
            or gen.hybrid_draft_tokens
            or gen.draft_model
            or gen.dynamic_draft
            or job.banned_strings
            or job.filters
            or job.is_requeued
            or job.orig_max_rq_tokens is not None
            or job.forced_ids is not None
        ):
            raise ValueError("Expected one append-only, unfiltered N-gram job")
        seq = job.sequences[0].sequence_ids.torch()
        if (
            seq.device.type != "cpu"
            or seq.dtype != torch.long
            or not seq.is_contiguous()
            or seq.shape[:1] != (1,)
            or seq.ndim != 2
        ):
            raise ValueError("Expected a contiguous [1, length] CPU long tensor")
        n = len(self.committed)
        if seq[0, :n].tolist() != self.committed:
            raise RuntimeError("Job history rewound or replaced")
        new = seq[0, n:].tolist()
        self.ranker.extend(new)
        self.committed.extend(new)
        beg, end = job.suffix_match(seq)
        live = end - beg
        frozen, corpus = 0, []
        cursor = getattr(job, "corpus_cursor", None)
        if cursor is not None:
            frozen, tokens = cursor.draft(seq, 1, 15)
            corpus = tokens[0].tolist()
        features = (live, self.committed[end : end + 15] if live else [], frozen, corpus)
        limit = 15 if live >= 7 or frozen >= 9 else 7 if live >= 3 or frozen >= 4 else 3
        limit = _width(min(draft_length, gen.draft_max_rows - 1 if gen.draft_max_rows else 15, limit))
        proposals = self.ranker.propose(features, limit=limit)
        # Accept a compatible external SAM Turbo ranker's (parent, ID, probability) path.
        ids = [p[1] if isinstance(p, tuple) else p for p in proposals[:limit]]
        width = _width(len(ids))
        self.widths[width + 1] += 1
        return seq.new_tensor([ids[:width]])

    def close(self):
        job = self.job()
        if job is not None and vars(job).get("get_ngram_draft") is self:
            del job.get_ngram_draft
        self.committed.clear()
        self.ranker = None


def attach_sam(job, *, ranker_factory=LiveRanker):
    """Provide a factory, never a shared mutable ranker. No corpus required."""
    if job.generator is not None or "get_ngram_draft" in vars(job):
        raise ValueError("Use a fresh job before enqueue")
    proposal = Proposal(job, ranker_factory())
    job.get_ngram_draft = proposal
    return proposal
