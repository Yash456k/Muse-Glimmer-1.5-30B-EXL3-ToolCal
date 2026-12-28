# SPDX-License-Identifier: Apache-2.0
"""Validate the tiled sign screen against the original before enabling it."""

import warnings

import torch

from ._cuda import CudaScreen
from .head_swap import VOCAB, WIDTH


class TiledScreen(CudaScreen):
    def score(self, x):
        if x.shape != (len(x), WIDTH) or x.dtype != torch.half or not 1 <= len(x) <= 16:
            raise ValueError("Expected 1..16 FP16 queries")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Outer CUDA graphs are unsupported")
        values = torch.empty((len(x), VOCAB), device=x.device, dtype=torch.float32)
        tables = torch.empty((len(x), WIDTH * 4), device=x.device, dtype=torch.float32)
        self.kernels.launch("lut", (len(x) * WIDTH * 4 // 256, 1), x, tables)
        for table, out in zip(tables, values):
            self.kernels.launch("tiled_score", (192, 1), self.bits, self.scales, table, out, threads=512)
        return values

    def upload(self):
        super().upload()
        rng = torch.Generator(device=self.device).manual_seed(1967)
        for q in (1, 4, 8, 16):
            x = torch.randn((q, WIDTH), device=self.device, dtype=torch.half, generator=rng)
            if not torch.equal(self.score(x).view(torch.int32), super().score(x).view(torch.int32)):
                raise RuntimeError(f"Tiled sign screen differs at q={q}")


class TorchScreen:
    """Slow, bounded-workspace reference. Keep weights in RAM and transfer only scores."""

    cap_fn = None

    def __init__(self, inner):
        self.rows = torch.empty((VOCAB, WIDTH), dtype=torch.half, device="cpu")
        self.scales = torch.empty(VOCAB, dtype=torch.float32, device="cpu")
        for start in range(0, VOCAB, 512):
            chunk = self.rows[start : start + 512]
            device = inner.trellis.device
            w = torch.empty((WIDTH, len(chunk)), dtype=torch.half, device=device)
            inner.reconstruct_columns(
                torch.arange(start, start + len(chunk), device=device), w, max_blocks=4
            )
            chunk.copy_(w.T)
            self.scales[start : start + len(chunk)] = chunk.abs().mean(-1, dtype=torch.float32)
        if not self.scales.isfinite().all() or self.scales.min() <= 0:
            raise ValueError("Invalid head weights")

    def upload(self):
        pass

    def score(self, x):
        cpu = x.float().cpu()
        parts = [cpu @ (chunk >= 0).float().mul_(2).sub_(1).T for chunk in self.rows.split(1024)]
        return (torch.cat(parts, dim=1) * self.scales).to(x.device)

    def project(self, x, unique):
        rows = self.rows.index_select(0, unique.cpu())
        return (x.float().cpu() @ rows.float().T).to(x.device)

    def close(self):
        self.rows = self.scales = None


def build_screen(inner, backend="auto"):
    if backend == "torch":
        return TorchScreen(inner)
    try:
        return TiledScreen(inner)
    except OSError as exc:
        error = exc
    except RuntimeError as exc:
        if "NVRTC" not in str(exc):
            raise
        error = exc
    if backend != "auto":
        raise error
    warnings.warn(f"CUDA compiler unavailable ({error}). Using slow Torch screen.", RuntimeWarning)
    return TorchScreen(inner)
