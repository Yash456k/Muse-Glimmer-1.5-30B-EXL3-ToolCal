# SPDX-License-Identifier: Apache-2.0
"""One-bit shortlist, union rescore and explicit full-head verification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

WIDTH = 6656
VOCAB = 202048
PADDED = 202112


@dataclass(frozen=True)
class CompactLogits:
    """One independent candidate set per query. IDs need not be sorted."""

    ids: torch.Tensor
    values: torch.Tensor
    unique_rows: int

    def dense(self, width: int, *, excluded: float = -65504.0) -> torch.Tensor:
        # Job.receive_logits validates the entire first row, even for greedy decoding.
        # Leave invalid retained scores untouched so the engine still rejects them.
        out = self.values.new_full((*self.values.shape[:-1], width), excluded)
        return out.scatter_(-1, self.ids, self.values)

    def argmax(self) -> torch.Tensor:
        # Match ascending vocabulary order even when topk enumerates a tie backwards.
        best = self.values.amax(-1, keepdim=True)
        return self.ids.masked_fill(self.values != best, torch.iinfo(torch.long).max).amin(-1)


def shortlist(scores: torch.Tensor, k: int, *, fix_ties=None) -> torch.Tensor:
    """Resolve ties at the kth boundary by smaller vocabulary ID."""
    if scores.ndim != 2 or not 1 <= k <= scores.shape[1]:
        raise ValueError("Expected a score matrix and 1 <= K <= vocabulary size")
    if k == scores.shape[1]:
        return torch.arange(k, device=scores.device).expand(len(scores), -1).contiguous()
    values, ids = scores.topk(k + 1, dim=-1, sorted=True)
    # Sorting every row is expensive. Only a tie spanning the cutoff can change membership.
    if fix_ties is not None:
        fix_ties(scores, values, ids, k)
        return ids[:, :k].contiguous()
    tied = values[:, k - 1] == values[:, k]
    result = ids[:, :k].contiguous()
    if tied.any().item():
        result[tied] = scores[tied].argsort(dim=-1, descending=True, stable=True)[:, :k]
    return result


def _union(x, ids, project):
    q = x.shape[0]
    if q == 1:  # shortlist produces distinct token IDs
        return CompactLogits(ids, project(x, ids[0]), ids.numel())
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    all_scores = project(x, unique)
    # A token in the union is only eligible on rows where it was selected.
    return CompactLogits(ids, all_scores.gather(1, inverse), unique.numel())


def union_rescore(
    x: torch.Tensor, rows: torch.Tensor, ids: torch.Tensor, *, dtype=torch.float32
) -> CompactLogits:
    """Portable reference for a [q, d] input and [q, k] candidate IDs.

    Accept CPU host rows with either CPU or CUDA queries. A single gather and
    transfer feed the whole matrix multiplication. Use float64 for an audit.
    """
    if (
        x.ndim != 2
        or rows.ndim != 2
        or ids.ndim != 2
        or x.shape[0] != ids.shape[0]
        or x.shape[1] != rows.shape[1]
        or ids.dtype != torch.long
        or not ids.numel()
        or ids.device != x.device
        or not x.is_floating_point()
        or not rows.is_floating_point()
        or dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Invalid inputs to union_rescore")
    if ids.min().item() < 0 or ids.max().item() >= len(rows):
        raise IndexError("Candidate outside weight table")

    def project(queries, unique):
        selected = rows.index_select(0, unique.to(rows.device)).to(x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return queries.to(dtype) @ selected.to(dtype).T

    if len(x) == 1:  # Public callers may supply a repeated ID within a row.
        unique, inverse = torch.unique(ids, return_inverse=True)
        return CompactLogits(ids, project(x, unique).gather(1, inverse), unique.numel())
    return _union(x, ids, project)


def postprocess(raw, params, *, pre_scale, softcap, post_scale, dtype, cap_fn=None):
    """Match Linear.forward's independent DFlash-2 scale and cap switches."""
    y = raw.to(dtype).contiguous()
    if pre_scale != 1.0 and not params.get("head_raw_unscaled"):
        y.mul_(pre_scale)
    if softcap and not params.get("head_raw_logits"):
        if cap_fn is None:
            y = (torch.tanh(y.float() / softcap) * softcap).to(dtype)
        else:
            cap_fn(y, y, softcap)
    if post_scale != 1.0:
        y.mul_(post_scale)
    return y


class HeadSwap:
    """Route between a stock callable and an optional K-row screen.

    'exact' never screens. 'draft' screens only marked DFlash-2 requests.
    'screen' truncates the target as well, so it is only for approximate use.
    """

    def __init__(self, head, *, mode="exact", screen=None, k=256):
        if mode not in ("exact", "draft", "screen"):
            raise ValueError("Expected exact, draft or screen")
        if mode != "exact" and screen is None:
            raise ValueError("Missing screen")
        if not isinstance(k, int) or not 1 <= k <= head.out_features_unpadded:
            raise ValueError("Invalid shortlist size")
        self.head, self.native = head, head.forward
        self.mode, self.screen, self.k = mode, screen, k

    def stock_topk(self, x, params, out_dtype=None):
        """Get exact compact logits from a full native contraction, excluding padding."""
        full = self.native(x, params, out_dtype)[..., : self.head.out_features_unpadded]
        ids = shortlist(full.reshape(-1, full.shape[-1]), self.k)
        ids = ids.view(*full.shape[:-1], self.k)
        return CompactLogits(ids, full.gather(-1, ids), torch.unique(ids).numel())

    @torch.inference_mode()
    def audit(self, x, params, *, control_x=None):
        """Compare a screened input to native on the same input and optional matched prefix.

        No prompt, token IDs, hidden states or logits leave this call. When
        control_x is provided, both runs must have the same committed prefix.
        """
        if control_x is not None and control_x.shape != x.shape:
            raise ValueError("Compare equal-shaped inputs before the first differing token")
        data = self.compact(x, params)
        ref = self.native(x, params)[..., : self.head.out_features_unpadded]
        winner = ref.argmax(-1)
        present = (data.ids == winner.unsqueeze(-1)).any(-1)
        changed = data.argmax() != winner
        retained = ref.gather(-1, data.ids)
        pair = ref.topk(2).values
        result = {
            "rows": winner.numel(),
            "shortlist_misses": int((~present).sum()),
            "rescore_flips": int((present & changed).sum()),
            "native_ties": int((pair[..., 0] == pair[..., 1]).sum()),
            "min_gap": float((pair[..., 0].float() - pair[..., 1]).min()),
            "max_retained_error": float((retained.float() - data.values.float()).abs().max()),
        }
        if control_x is not None:
            control = self.native(control_x, params)[..., : self.head.out_features_unpadded]
            result["changed_inputs"] = int((control_x != x).any(-1).sum())
            result["native_winner_changes"] = int((control.argmax(-1) != winner).sum())
        return result

    def compact(self, x, params, out_dtype=None):
        """Screen and score a verification block, keeping only K values per row."""
        if self.screen is None:
            raise RuntimeError("No screen installed")
        if (
            x.ndim not in (2, 3)
            or x.shape[-1] != self.head.in_features
            or x.dtype != torch.float16
            or (x.ndim == 3 and x.shape[0] != 1)
        ):
            raise ValueError("Expected single-sequence FP16 head input")
        if out_dtype not in (None, torch.float16, torch.float32):
            raise ValueError("Unsupported output dtype")
        flat = x.reshape(-1, self.head.in_features).contiguous()
        if not 1 <= len(flat) <= 16:
            raise ValueError("The screen supports 1 to 16 queries")
        ids = shortlist(self.screen.score(flat), self.k, fix_ties=getattr(self.screen, "fix_ties", None))
        result = _union(flat, ids, self.screen.project)
        values = postprocess(
            result.values,
            params,
            pre_scale=self.head.pre_scale,
            softcap=self.head.softcap,
            post_scale=self.head.post_scale,
            dtype=out_dtype or self.head.inner.default_out_dtype,
            cap_fn=self.screen.cap_fn,
        )
        shape = (*x.shape[:-1], self.k)
        return CompactLogits(ids.view(shape), values.view(shape), result.unique_rows)

    def forward(self, x, params, out_dtype=None):
        # The original 4-bit contraction is the only full-vocabulary reference.
        # Avoid routing ordinary raw-logit requests down the draft path.
        draft = "dflash2_anchor_ids" in params and params.get("head_raw_logits")
        if (
            self.mode == "exact"
            or (self.mode == "draft" and not draft)
            or self.head.lora_a_tensors
            or "ovr" in params
            or "capture" in params
            or params.get("reconstruct")
            or x.numel() > self.head.in_features * 16
        ):
            return self.native(x, params, out_dtype)
        width = self.head.out_features_unpadded if self.head.trim_padded_out else self.head.out_features
        return self.compact(x, params, out_dtype).dense(width, excluded=-torch.inf if self.mode == "draft" else -65504.0)


class DenseScreen:
    """Small CPU oracle for testing sign projection and rescore semantics."""

    cap_fn: Callable | None = None

    def __init__(self, rows):
        if rows.device.type != "cpu" or rows.ndim != 2 or rows.dtype != torch.float16:
            raise ValueError("Expected a CPU FP16 matrix")
        self.rows = rows
        self.scales = rows.abs().mean(-1, dtype=torch.float32)
        self.signs = (rows >= 0).float().mul_(2).sub_(1)

    def score(self, x):
        return (x.float() @ self.signs.T) * self.scales

    def project(self, x, unique):
        return x.float() @ self.rows.index_select(0, unique).float().T
