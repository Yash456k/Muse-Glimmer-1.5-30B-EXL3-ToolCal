# SPDX-License-Identifier: Apache-2.0
"""One rolling acceptance gate per request, single-sequence greedy decoding only."""

from collections import deque
from contextlib import contextmanager
from unittest.mock import patch


class Gate:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.window = deque(maxlen=3)
        self.remaining = 0
        self.probe = False

    def commit(self, source, accepted):
        if self.remaining:
            assert source == "fallback" and accepted == 0
            self.remaining -= 1
            self.probe = self.remaining == 0
            return
        assert source in ("dflash2", "ngram") and 0 <= accepted <= 15
        if self.probe:
            assert source == "dflash2"
        self.probe = False
        self.window.append(accepted)
        if self.enabled and len(self.window) == 3 and sum(self.window) / 3 < 1.8:
            self.remaining = 16


class Routing:
    """Lookup first, skipping neural work on a hit. Buffer committed taps during a cooldown."""

    def __init__(self, g, enabled=True, lookup=True):
        self.g = g
        self.gate = Gate(enabled)
        self.lookup = lookup
        self.source = None
        self.pending = []
        self.flushes = []

    @contextmanager
    def install(self):
        import torch

        g = self.g
        neural = g.iterate_draftmodel_dflash_gen
        lookup = g.iterate_hybrid_gen
        update = g.draft_model.update_kv_from_target

        def choose(results, window):
            g._draft_conf_round = None
            jobs = [j for j in g.active_jobs if j.is_prefill_done()]
            if not jobs:
                return None
            assert len(jobs) == 1 and window == 15
            if self.gate.remaining:
                self.source = "fallback"
                return None
            assert not self.pending
            if self.lookup and not self.gate.probe:
                hit = lookup(None, 15)
                if hit is not None:
                    self.source = "ngram"
                    return hit
            self.source = "dflash2"
            assert jobs[0].recurrent_state.draft.position == jobs[0].sequences[0].kv_position
            return neural(results, window)

        def commit(target_hidden, cache, params, lengths=None):
            if self.source != "fallback":
                return update(target_hidden, cache, params, lengths)
            # Nothing needs the draft KV during the 16 single steps. Keep only the five
            # committed hidden vectors per token and issue one fc projection before probing.
            assert lengths == [1] and len(target_hidden) == 5 and all(x.shape[1] == 1 for x in target_hidden)
            rs = params["recurrent_states"][0]
            pos = params["cache_seqlens"].item()
            assert rs.position + len(self.pending) == pos
            self.pending.append([t.clone() for t in target_hidden])
            if self.gate.remaining != 1:
                return
            n = len(self.pending)
            assert n == 16
            states = [torch.cat(s, dim=1) for s in zip(*self.pending)]
            params = dict(params, cache_seqlens=params["cache_seqlens"] - (n - 1))
            update(states, cache, params, [n])
            assert rs.position == pos + 1
            self.flushes.append([pos + 1 - n, rs.position])
            self.pending.clear()

        with (
            patch.object(g, "iterate_draftmodel_dflash_gen", choose),
            patch.object(g, "iterate_hybrid_gen", lambda draft_tokens, H: draft_tokens),
            patch.object(g.draft_model, "update_kv_from_target", commit),
        ):
            yield self
        # A partial final cooldown belongs to a completed job and cannot carry into another.
        self.pending.clear()
