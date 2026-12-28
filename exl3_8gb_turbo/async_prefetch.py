# SPDX-License-Identifier: Apache-2.0
"""Bounded, ordered DMA ring for ExLlamaV3 down-projection trellises."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from threading import Lock, get_ident

import torch

PLANS = {4: ((0, 14, 28, 40), 1), 7: ((0, 7, 14, 20, 28, 36, 44), 1), 18: (tuple(range(0, 52, 3)), 2)}
_HOOK_LOCK = Lock()


class Rotation:
    """One consumer stream and one copy stream. CPU mode exercises the same ordering."""

    def __init__(self, host, slots=1, *, device="cpu"):
        self.host = dict(host)
        self.ops = tuple(sorted(host))
        if not 0 < slots < len(host) or len(host) % slots:
            raise ValueError("A slot must have a fixed set of owners across passes")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected CPU or CUDA")
        self.cuda = self.device.type == "cuda"
        for src in self.host.values():
            if (
                src.dtype != torch.int16
                or not src.numel()
                or src.device.type != "cpu"
                or not src.is_contiguous()
                or (self.cuda and not src.is_pinned())
            ):
                raise ValueError("Expected contiguous int16 host trellises, pinned for CUDA")
        self.reader = torch.cuda.current_stream(self.device) if self.cuda else None
        self.dma = torch.cuda.Stream(device=self.device) if self.cuda else None
        self.slots = slots
        self.ready = {}
        self.owner = [None] * slots
        self.dst = {}
        self.cursor = 0
        self.thread = None
        self.busy = self.failed = self.closed = False
        for slot in range(slots):
            layers = self.ops[slot::slots]
            length = max(host[i].numel() for i in layers)
            store = torch.empty(length, dtype=torch.int16, device=self.device)
            for i in layers:
                self.dst[i] = store[: host[i].numel()].view_as(host[i])
        if self.cuda:
            self.dma.wait_stream(self.reader)
        try:
            for j in range(slots):
                self._stage(j)
        except BaseException:
            self.close()
            raise

    def _stage(self, j):
        layer = self.ops[j % len(self.ops)]
        if self.cuda:
            with torch.cuda.stream(self.dma):
                self.dst[layer].copy_(self.host[layer], non_blocking=True)
                self.ready[layer] = self.dma.record_event()
        else:
            self.dst[layer].copy_(self.host[layer])
        self.owner[j % self.slots] = j

    @contextmanager
    def read(self, layer):
        """Guard the entire block. Any interrupted or out-of-order pass poisons the ring."""
        if self.closed or self.failed:
            raise RuntimeError("Inactive prefetch ring")
        try:
            if self.thread is None:
                self.thread = get_ident()
            if self.thread != get_ident() or self.busy:
                raise RuntimeError("Concurrent or nested model execution")
            if self.cuda and (
                torch.cuda.current_stream(self.device) != self.reader
                or torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError("Changed CUDA stream or outer graph capture")
            if (
                layer != self.ops[self.cursor % len(self.ops)]
                or self.owner[self.cursor % self.slots] != self.cursor
            ):
                raise RuntimeError("Unexpected decoder order or stale slot")
            self.busy = True
            if self.cuda:
                self.reader.wait_event(self.ready[layer])
            yield self.dst[layer]
            if self.failed:
                raise RuntimeError("Interrupted decoder pass")
            if self.cuda:
                if torch.cuda.current_stream(self.device) != self.reader:
                    raise RuntimeError("Reader stream changed inside block")
                self.dma.wait_event(self.reader.record_event())
            self._stage(self.cursor + self.slots)
            self.cursor += 1
            self.busy = False
        except BaseException:
            self.failed = True
            raise

    def verify(self):
        for layer in self.ops:
            with self.read(layer) as staged:
                if not torch.equal(staged.cpu(), self.host[layer]):
                    raise RuntimeError(f"Transfer verification failed at layer {layer}")
        self.thread = None  # The inference worker may differ from the loader.

    def close(self):
        if not self.closed:
            if self.cuda:
                self.reader.synchronize()
                self.dma.synchronize()
            self.closed = True


class BlockHook:
    """Keep the internal residual-fusion check on block.__dict__ unchanged."""

    def __init__(self, blocks, rotation):
        self.cls = type(next(iter(blocks.values())))
        if any(type(m) is not self.cls or "forward" in vars(m) for m in blocks.values()):
            raise ValueError("Expected unpatched, homogeneous decoder blocks")
        self.lookup = {id(m): i for i, m in blocks.items()}
        self.rotation = rotation
        self.active = False

    def install(self):
        if not _HOOK_LOCK.acquire(blocking=False):
            raise RuntimeError("Only one prefetch installation per process")
        try:
            original = self.original = self.cls.forward

            @wraps(original)
            def forward(block, *args, **kwargs):
                i = self.lookup.get(id(block))
                if i is None:
                    return original(block, *args, **kwargs)
                with self.rotation.read(i):
                    return original(block, *args, **kwargs)

            self.wrapper = forward
            self.cls.forward = forward
            self.active = True
        except BaseException:
            _HOOK_LOCK.release()
            raise

    def close(self):
        if self.active:
            if self.cls.forward is not self.wrapper:
                raise RuntimeError("Another component replaced the block hook")
            self.cls.forward = self.original
            self.wrapper = None
            self.active = False
            _HOOK_LOCK.release()
