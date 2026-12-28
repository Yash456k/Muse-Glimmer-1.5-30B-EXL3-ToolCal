# SPDX-License-Identifier: Apache-2.0
"""Single-model, reversible bindings for the ExLlamaV3 1.7.6 Muse layout."""

from __future__ import annotations

from importlib.metadata import version

import torch

from .async_prefetch import PLANS, BlockHook, Rotation
from .head_swap import PADDED, VOCAB, WIDTH, HeadSwap


def _validate(model, mode, prefetch, k):
    if mode not in ("resident", "exact", "draft", "screen"):
        raise ValueError("Choose resident, exact, draft or screen")
    if prefetch not in (0, *PLANS) or not isinstance(k, int) or not 1 <= k <= 1024:
        raise ValueError("Choose 0/4/7/18 projections and K in [1, 1024]")
    if getattr(model, "_exl3_turbo", None) is not None:
        raise RuntimeError("Model already attached")
    if getattr(model, "loaded_tp", False) or len(model.fwd_modules) != 56:
        raise ValueError("Expected the single-device Muse text model")
    head = model.fwd_modules[-1][0]
    blocks = [entry[0] for entry in model.fwd_modules[2:-2]]
    if (
        head.key != "lm_head"
        or head.in_features != WIDTH
        or head.out_features != PADDED
        or head.out_features_unpadded != VOCAB
        or head.inner.K != 4
        or head.inner.default_out_dtype != torch.half
        or head.inner.bias is not None
        or head.sparse_head is not None
        or "forward" in vars(head)
        or tuple(head.inner.trellis.shape) != (416, 12632, 64)
    ):
        raise ValueError("Expected an unpatched Muse 4-bit output projection")
    device = head.inner.trellis.device
    if device.type != "cuda" or any(b.device != device for b in blocks):
        raise ValueError("Head and all decoder blocks must be resident on one GPU")
    for layer in PLANS.get(prefetch, ((), 0))[0]:
        block = blocks[layer]
        if (
            block.layer_idx != layer
            or block.mlp.num_slices != 1
            or block.mlp.bc is None
            or block.mlp.downs[0].quant_type != "exl3"
        ):
            raise ValueError(f"Incompatible gated MLP at layer {layer}")
    for linear in [head] + [blocks[i].mlp.downs[0] for i in PLANS.get(prefetch, ((), 0))[0]]:
        w = linear.inner
        if (
            linear.lora_a_tensors
            or getattr(w, "_pinned_store", None) is not None
            or w.trellis.dtype != torch.int16
            or not w.trellis.is_contiguous()
            or w.trellis.device != device
            or w.bc is None
        ):
            raise ValueError("Use resident, unmodified EXL3 weights without LoRA")
    return device, head, blocks


def _bind(inner, weight, mlp=None):
    """Build fresh handles. On failure keep the previous bindings live."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.util.tensor import g_tensor_cache

    bc = ext.BC_LinearEXL3(
        weight,
        inner.suh,
        inner.svh,
        inner.K,
        inner.bias,
        inner.mcg,
        inner.mul1,
        g_tensor_cache.get(*inner.bsz1_xh_args),
    )
    if mlp is None:
        inner.trellis, inner.bc = weight, bc
        return
    old = inner.trellis, inner.bc, mlp.bc, mlp.multi_gu[0], mlp.bsz1_pa_args
    inner.trellis, inner.bc = weight, bc
    mlp.multi_gu[0] = None
    try:
        mlp.load_local(mlp.device, 0)
        if mlp.bc is None:
            raise RuntimeError("Failed to rebuild gated MLP")
    except BaseException:
        inner.trellis, inner.bc, mlp.bc, mlp.multi_gu[0], mlp.bsz1_pa_args = old
        raise


class _Trellis:
    """Retain the original bytes until the last handle using their alias is gone."""

    def __init__(self, inner, mlp=None):
        from exllamav3.util.pinned_arena import PinnedArena

        self.inner, self.mlp = inner, mlp
        src = inner.trellis
        self.device = src.device
        self.arena = PinnedArena(src.nbytes, "EXL3 packed weights", mapped=True, required=True)
        self.host = self.arena.tensor[: src.nbytes].view(torch.int16).view_as(src)
        self.host.copy_(src)
        self.location = "resident"

    def stage(self, slot):
        _bind(self.inner, slot, self.mlp)
        self.location = "slot"

    def map(self):
        from exllamav3.ext import exllamav3_ext as ext

        alias = ext.pinned_cuda_view(self.host, self.device.index)
        _bind(self.inner, alias, self.mlp)
        self.location = "mapped"

    def restore(self):
        if self.location != "resident":
            _bind(self.inner, self.host.to(self.device), self.mlp)
            self.location = "resident"
        self.host = None
        self.arena.close()


def _probe(native, device):
    generator = torch.Generator(device="cpu").manual_seed(7)
    sample = torch.randn((1, 16, WIDTH), generator=generator, dtype=torch.float16, device="cpu").to(device)
    return [(sample[:, :q], native(sample[:, :q], {}).cpu()) for q in (1, 4, 8, 16)]


def _check_parity(native, probes, swap=None):
    for x, before in probes:
        after = native(x, {}).cpu()
        if (
            after.dtype != before.dtype
            or after.shape != before.shape
            or not torch.equal(after.view(torch.int16), before.view(torch.int16))
        ):
            raise RuntimeError(f"Native mapped head changed logits at q={x.shape[1]}")
        if swap is not None:
            batch = swap.compact(x, {}).dense(VOCAB)
            serial = torch.cat([swap.compact(t, {}).dense(VOCAB) for t in x.split(1, dim=1)], 1)
            if not torch.equal(batch, serial):
                raise RuntimeError(f"Screen rescore disagrees with serial at q={x.shape[1]}")


class Installation:
    """Owns the GPU hooks and host allocations. Close while the model is idle."""

    def __init__(self, model, device, head):
        self.model, self.device, self.head = model, device, head
        self.weights = {}
        self.screen = self.swap = self.hook = self.rotation = None
        self.patched = self.closed = False

    def _install(self, blocks, mode, prefetch, k):
        torch.cuda.synchronize(self.device)
        if mode != "resident":
            probes = _probe(self.head.forward, self.device)
            if mode != "exact":
                from .selector16 import build_screen

                self.screen = build_screen(self.head.inner)
            self.weights["head"] = _Trellis(self.head.inner)
            self.weights["head"].map()
            if self.screen is not None:
                self.screen.upload()
            self.swap = HeadSwap(self.head, mode=mode, screen=self.screen, k=k)
            _check_parity(self.swap.native, probes, self.swap if self.screen is not None else None)
            if self.screen is not None:
                self.head.forward = self.swap.forward
                self.patched = True
        if prefetch:
            layers, slots = PLANS[prefetch]
            for i in layers:
                mlp = blocks[i].mlp
                self.weights[i] = _Trellis(mlp.downs[0].inner, mlp)
            host = {i: self.weights[i].host for i in layers}
            self.rotation = Rotation(host, slots, device=self.device)
            self.rotation.verify()
            self.hook = BlockHook({i: blocks[i] for i in layers}, self.rotation)
            for i in layers:
                self.weights[i].stage(self.rotation.dst[i])
            self.hook.install()
        torch.cuda.synchronize(self.device)

    def _stop(self):
        torch.cuda.synchronize(self.device)
        if self.hook:
            self.hook.close()
            self.hook = None
        if self.patched:
            if self.head.forward != self.swap.forward:
                raise RuntimeError("Another component replaced the head hook")
            del self.head.forward
            self.patched = False
        if self.screen:
            self.screen.close()
            self.screen = None
        self.swap = None
        if self.rotation:
            self.rotation.close()

    @torch.inference_mode()
    def unload(self):
        """Unload the whole model without allocating the resident weights again."""
        if self.closed:
            return
        with torch.cuda.device(self.device):
            self._stop()
            self.model.unload()
            self.rotation = None
            for entry in self.weights.values():
                entry.inner.bc = entry.inner.trellis = None
                entry.host = None
                entry.arena.close()
            self.weights.clear()
            del self.model._exl3_turbo
            self.closed = True

    @torch.inference_mode()
    def close(self):
        """Restore resident weights. Release any extra GPU consumers before closing."""
        if self.closed:
            return
        with torch.cuda.device(self.device):
            self._stop()
            if self.rotation:
                # Free slots before restoring large resident allocations. The
                # native mapped paths stay usable if restoration runs out of VRAM.
                for entry in self.weights.values():
                    if entry.location == "slot":
                        entry.map()
                self.rotation = None
            for key in list(self.weights):
                self.weights[key].restore()
                del self.weights[key]
            self.closed = True
            del self.model._exl3_turbo

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Installation closed")
        return self

    def __exit__(self, *exc):
        self.close()


@torch.inference_mode()
def attach(model, *, mode="exact", prefetch=0, k=256):
    """Attach to a loaded, idle Muse model. Use as a context manager or call close()."""
    if version("exllamav3").partition("+")[0] != "1.7.6":
        raise RuntimeError("This adapter requires ExLlamaV3 1.7.6")
    device, head, blocks = _validate(model, mode, prefetch, k)
    handle = Installation(model, device, head)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Do not install during CUDA graph capture")
        model._exl3_turbo = handle
        try:
            handle._install(blocks, mode, prefetch, k)
        except BaseException:
            handle.close()
            raise
    return handle
