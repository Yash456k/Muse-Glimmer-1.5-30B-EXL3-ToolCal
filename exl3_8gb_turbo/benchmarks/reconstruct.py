# SPDX-License-Identifier: Apache-2.0
"""Optional CPU benchmark helper. Rebuild the 4-bit Muse output table from a local shard."""

import json
import math
from pathlib import Path

import numpy as np
import torch

D, V = 6656, 202048


def read_head(shard):
    with Path(shard).open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(n))

    def tensor(name, dtype, shape):
        meta = header["lm_head." + name]
        start, end = meta["data_offsets"]
        if (
            tuple(meta["shape"]) != shape
            or meta["dtype"] != dtype
            or end - start != math.prod(shape) * (4 if dtype == "I32" else 2)
        ):
            raise ValueError(f"Unexpected {name} layout")
        return np.memmap(
            shard,
            {"F16": "<f2", "I16": "<u2", "I32": "<u4"}[dtype],
            mode="c",
            offset=8 + n + start,
            shape=shape,
        )

    if tensor("mul1", "I32", ())[()] != 0x83DCD12D:
        raise ValueError("Expected the EXL3 mul1 codebook")
    packed = tensor("trellis", "I16", (416, 12632, 64))
    left = torch.from_numpy(tensor("suh", "F16", (D,)))
    right = torch.from_numpy(tensor("svh", "F16", (202112,)))
    return packed, left, right


def decode_tiles(tiles, lut):
    # A tile is a ring of 32 little-endian words. Read four consecutive
    # nibbles ending at each nibble, starting from the high end of each word.
    words = tiles.view("<u4")
    pair = (np.roll(words, 1, axis=-1).astype(np.uint64) << 32) | words
    states = (pair[..., None] >> np.arange(28, -1, -4, dtype=np.uint64)).astype(np.uint16)
    # MMA layout [input tile, output tile, column, row pair, column half,
    # row half, low bit of row] -> contiguous [output, input].
    m, n = tiles.shape[:2]
    values = lut[states].reshape(m, n, 8, 4, 2, 2, 2)
    return torch.from_numpy(values.transpose(1, 4, 2, 0, 5, 3, 6).reshape(n * 16, m * 16))


def reconstruct(shard):
    packed, left, right = read_head(shard)
    codes = np.arange(65536, dtype=np.uint32) * np.uint32(0x83DCD12D)
    sums = codes.view("u1").reshape(-1, 4).sum(1).astype("f")
    mul, bias = np.array([0x1EEE, 0xC931], dtype="<u2").view("<f2").astype("f")
    lut = ((1024 + sums) * mul + bias).astype("e").astype("f")
    had = torch.ones(1, 1)
    for _ in range(7):
        had = torch.kron(had, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    had *= 1 / math.sqrt(128)
    for start in range(0, V, 2048):
        tile = packed[:, start // 16 : (start + 2048) // 16]
        raw = decode_tiles(tile, lut)
        n = len(raw)
        # Match reconstruct_columns' FP16 writeback after each Hadamard and scale.
        x = (raw.view(-1, 128) @ had).view(n, D).half() * left
        w = (had @ x.float().view(-1, 128, D)).view(n, D).half() * right[start : start + n, None]
        yield start, w[: V - start]
