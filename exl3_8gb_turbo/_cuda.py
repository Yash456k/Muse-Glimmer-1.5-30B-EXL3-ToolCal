# SPDX-License-Identifier: Apache-2.0
"""Lazy NVRTC loader. A driver, NVRTC and the engine's extension are required."""

from __future__ import annotations

import ctypes as C
import os
import sys
from ctypes.util import find_library
from pathlib import Path

import torch

from .head_swap import VOCAB, WIDTH

P = C.c_void_p


def _check(code):
    if code:
        raise RuntimeError(f"CUDA driver or NVRTC returned status {code}")


def _nvrtc():
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    windows = sys.platform == "win32"
    pattern = "nvrtc64_*.dll" if windows else "libnvrtc.so*"
    roots = [torch_lib, torch_lib.parents[1] / "nvidia" / "cuda_nvrtc" / "lib"]
    roots.append(torch_lib.parents[1] / "nvidia" / "cu13" / "lib")
    if os.getenv("CUDA_PATH"):
        roots.append(Path(os.environ["CUDA_PATH"]) / ("bin" if windows else "lib64"))
    for root in roots:
        for lib in sorted(root.glob(pattern), reverse=True):
            if "alt" not in lib.name:
                return C.CDLL(str(lib))
    name = find_library("nvrtc")
    if name:
        return C.CDLL(name)
    raise RuntimeError("NVRTC missing. Install the matching CUDA runtime for PyTorch.")


def compile_screen(nv, arch):
    """Compile without a driver, also usable for offline build checks."""
    code = Path(__file__).with_name("screen.cu").read_bytes()
    code += b"\n" + Path(__file__).with_name("tiled16.cu").read_bytes()
    prog = P()
    _check(nv.nvrtcCreateProgram(C.byref(prog), code, b"screen.cu", 0, None, None))
    try:
        opts = (C.c_char_p * 2)(f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17")
        size = C.c_size_t()
        if nv.nvrtcCompileProgram(prog, len(opts), opts):
            _check(nv.nvrtcGetProgramLogSize(prog, C.byref(size)))
            log = C.create_string_buffer(size.value)
            _check(nv.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(nv.nvrtcGetCUBINSize(prog, C.byref(size)))
        binary = C.create_string_buffer(size.value)
        _check(nv.nvrtcGetCUBIN(prog, binary))
        return binary
    finally:
        _check(nv.nvrtcDestroyProgram(C.byref(prog)))


class Kernels:
    def __init__(self, device):
        self.device = device
        self.driver = C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")
        major, minor = torch.cuda.get_device_capability(device)
        binary = compile_screen(_nvrtc(), 10 * major + minor)
        self.module = P()
        self.functions = {}
        _check(self.driver.cuModuleLoadData(C.byref(self.module), binary))
        try:
            for name in ("pack", "lut", "score", "tiled_score", "fix_ties", "project"):
                function = P()
                _check(self.driver.cuModuleGetFunction(C.byref(function), self.module, name.encode()))
                self.functions[name] = function
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.module:
            _check(self.driver.cuModuleUnload(self.module))
            self.module = None

    def launch(self, name, grid, *args, threads=256):
        if not self.module or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("Wrong or closed CUDA context")
        params = []
        for arg in args:
            if isinstance(arg, int):
                params.append(C.c_int(arg))
            else:
                if arg.device != self.device or not arg.is_contiguous():
                    raise ValueError("Expected contiguous tensor on the screen device")
                params.append(P(arg.data_ptr()))
        pointers = (P * len(params))(*(C.addressof(p) for p in params))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        _check(
            self.driver.cuLaunchKernel(self.functions[name], *grid, 1, threads, 1, 1, 0, stream, pointers, None)
        )


class CudaScreen:
    """Prepare while the original trellis is resident. Upload bits after offload."""

    def __init__(self, inner):
        from exllamav3.ext import exllamav3_ext as ext
        from exllamav3.util.pinned_arena import PinnedArena

        self.device = inner.trellis.device
        self.cap_fn = ext.softcap
        self.kernels = Kernels(self.device)
        self.arena = None
        self.rows = self.bits = self.scales = None
        try:
            size = 2 * WIDTH * VOCAB
            self.arena = PinnedArena(size, "FP16 head", mapped=True, required=True)
            host = self.arena.tensor[:size].view(torch.half).view(VOCAB, WIDTH)
            self.rows = ext.pinned_cuda_view(host, self.device.index)
            self.bits = torch.empty(VOCAB, WIDTH // 32, dtype=torch.int32, device="cpu")
            self.scales = torch.empty(VOCAB, dtype=torch.float32, device="cpu")
            for start in range(0, VOCAB, 512):
                end = min(start + 512, VOCAB)
                n = end - start
                w = torch.empty(WIDTH, n, device=self.device, dtype=torch.half)
                inner.reconstruct_columns(torch.arange(start, end, device=self.device), w, max_blocks=4)
                rows = w.T.contiguous()
                signs = torch.empty((n, WIDTH // 32), dtype=torch.int32, device=self.device)
                self.kernels.launch("pack", (n * WIDTH // 256, 1), rows, signs)
                host[start:end].copy_(rows, non_blocking=True)
                self.bits[start:end].copy_(signs)
                self.scales[start:end].copy_(rows.abs().mean(-1, dtype=torch.float32))
                del w, rows, signs
            torch.cuda.synchronize(self.device)
            if not self.scales.isfinite().all() or self.scales.min() <= 0:
                raise ValueError("Invalid head weights")
        except BaseException:
            self.close()
            raise

    def upload(self):
        self.bits = self.bits.to(self.device)
        self.scales = self.scales.to(self.device)

    def score(self, x):
        q = len(x)
        if (
            x.shape != (q, WIDTH)
            or x.dtype != torch.half
            or not 1 <= q <= 16
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("Unsupported screen input or outer CUDA graph")
        table = torch.empty((q, WIDTH * 4), dtype=torch.float32, device=self.device)
        scores = torch.empty((q, VOCAB), dtype=torch.float32, device=self.device)
        self.kernels.launch("lut", (q * WIDTH * 4 // 256, 1), x, table)
        self.kernels.launch("score", (VOCAB // 8, (q + 3) // 4), self.bits, self.scales, table, scores, q)
        return scores

    def fix_ties(self, scores, values, ids, k):
        self.kernels.launch("fix_ties", (len(scores), 1), scores, values, ids, k)

    def project(self, x, unique):
        # IDs are constructed exclusively by topk over valid columns.
        if (
            x.ndim != 2
            or x.shape[1] != WIDTH
            or x.dtype != torch.half
            or unique.dtype != torch.long
            or unique.ndim != 1
        ):
            raise ValueError("Invalid row projection arguments")
        scores = torch.empty((len(x), len(unique)), dtype=torch.float32, device=self.device)
        self.kernels.launch("project", (len(unique), 1), self.rows, unique, x, scores, len(x))
        return scores

    def close(self):
        torch.cuda.synchronize(self.device)
        self.rows = self.bits = self.scales = None
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        self.kernels.close()
