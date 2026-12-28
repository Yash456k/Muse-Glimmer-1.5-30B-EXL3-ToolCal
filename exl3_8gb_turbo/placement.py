# SPDX-License-Identifier: Apache-2.0
"""Single-use, single-GPU runner. The reversible attach() API keeps a separate stock copy."""

import argparse
import gc
import hashlib
import math
import mmap
import os
from importlib.metadata import version

import torch

from .head_swap import VOCAB, HeadSwap
from .selector16 import build_screen

M = 1 << 20
SETTINGS = dict(
    EXL3_DFLASH2_HOST_CB="1",
    EXL3_AUTOSPLIT_MARGIN_MB="32",
    EXL3_QC_STAGING="0",
    EXL3_INT8_SLICE_N="384",
    EXL3_PREFILL_SUB_CHUNK="128",
)
MLP = [f"layers.0.mlp.{op}_proj" for op in ("down", "gate", "up")]
CONV = [f"layers.{i}.{sub}_conv.kernel_projection" for i in range(2) for sub in ("attention", "mlp")]
PINS = {"fc": 105.625, **dict.fromkeys(MLP, 31.6875), **dict.fromkeys(CONV, 5.28125)}
WEIGHTS = {
    "model-00001-of-00002.safetensors": "2b57f57223aa85adb478a60acdf7242dc60f8883770b92a949dccfd85a03f78b",
    "model-00002-of-00002.safetensors": "127e33aeee3bc7edc66eeb4fabbaa7273440c563382dc654192bbc45dab363d3",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
}
DRAFT = {"model.safetensors": "9f37550f29a8288ba01a449860bd1c430705b536c42eedda43dceb3e435d2788"}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder, expected):
    for name, digest in expected.items():
        if fingerprint(folder / name) != digest:
            raise ValueError(f"Unexpected digest for {name}")


def configure():
    # Must run before importing the engine. Preserve the user's host memory guard.
    os.environ.update(SETTINGS)
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    if version("exllamav3").split("+")[0] != "1.7.6":
        raise RuntimeError("Use the pinned ExLlamaV3 1.7.6 wheel")
    if os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0" or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only physical GPU 0 for NVML measurement")


def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def mem():
    from exllamav3.util.memory import host_memory_available

    return dict(
        cuda_free_mib=torch.cuda.mem_get_info()[0] / M,
        host_free_mib=(host_memory_available() or 0) / M,
        allocated_mib=torch.cuda.memory_allocated() / M,
        reserved_mib=torch.cuda.memory_reserved() / M,
    )


def target_args(target, context):
    return [
        "-m",
        str(target),
        "-cs",
        str(context),
        "-ambs",
        "1",
        "-gs",
        "8",
        "-lv",
        "-nw",
        "-cq",
        "4",
        "-embd",
    ]


def load_target(target, context):
    import torch
    from exllamav3 import model_init

    parser = argparse.ArgumentParser()
    model_init.add_args(parser, default_cache_size=context, default_chunk_size=256)
    args = parser.parse_args(target_args(target, context))
    model, cfg, cache, tok = model_init.init(args, min_draft_len=32, progress=False)
    head = model.fwd_modules[-1][0]
    if (
        (head.key, head.inner.K, cfg.vocab_size, head.in_features, head.out_features, head.inner.bias)
        != ("lm_head", 4, 202048, 6656, 202112, None)
        or len(model.fwd_modules[2:-2]) != 52
        or cache.num_slots != 1
        or not all(torch.device(m.device).type == "cuda" for m, _, _ in model.fwd_modules[2:])
    ):
        raise RuntimeError("Unexpected Muse target placement or head")
    return model, cache, tok, head


def map_inputs(model):
    """Replace the asynchronous disk reader with checked read-only tensor views."""
    mapped = 0
    for mod, _, _ in model.fwd_modules:
        table = getattr(getattr(mod, "embedding", None), "table", None)
        if table is None or not table.on_disk:
            continue
        table.drain_prefetch()
        tensors = []
        for h in table.stores:
            with open(h.filename, "rb") as f:
                view = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                rows = torch.frombuffer(
                    view, dtype=h.dtype, count=math.prod(h.shape), offset=h.abs_offset
                ).view(*h.shape)
                if rows.nbytes != h.num_rows * h.row_bytes:
                    raise ValueError("Unexpected embedding shape")
                for pos in (0, 1, h.num_rows // 2, h.num_rows - 1):
                    f.seek(h.abs_offset + pos * h.row_bytes)
                    if f.read(h.row_bytes) != rows[pos].view(torch.uint8).numpy().tobytes():
                        raise ValueError("Embedding view failed byte comparison")
                tensors.append(rows)
                mapped += rows.nbytes
        table._set_stores(tensors)
    if mapped != 2689662976:
        raise RuntimeError("Expected the target's BF16 embedding table")
    return mapped


class HeadSwapLMHead(HeadSwap):
    """Greedy K=256 projection. Deliberately discard the packed head in this process only."""

    def __init__(self, head, backend):
        clean()
        screen = build_screen(head.inner, backend)
        super().__init__(head, mode="screen", screen=screen, k=256)
        head.inner.bc = head.inner.trellis = None
        clean()
        try:
            screen.upload()
        except BaseException:
            screen.close()
            raise
        head.forward = self.forward
        clean()

    def forward(self, x, params, out_dtype=None):
        if self.head.lora_a_tensors or "ovr" in params or "capture" in params or params.get("reconstruct"):
            raise ValueError("Unsupported head operation after releasing the native weights")
        return self.compact(x, params, out_dtype).dense(VOCAB)


def pin_callback(dm, after_pin=clean):
    """Pin only after deferred fills, before allocating the next module."""
    mapped = {}

    def record(linear):
        inner = linear.inner
        store = inner._pinned_store
        if (
            not inner._pinned_arena.pinned
            or store.device.type != "cpu"
            or store.nbytes / M != PINS[linear.key]
        ):
            raise RuntimeError(f"Failed to map {linear.key}")
        mapped[linear.key] = store.nbytes / M

    def callback(index, total):
        if not index:
            return
        prev = dm.modules[index - 1]
        before = len(mapped)
        if prev is dm.input_layer:
            prev.proj.pin_linears()
            record(prev.proj)
        elif hasattr(prev, "attn_conv"):
            if prev.key == "layers.0":
                # The parent also rebuilds the native fused gate/up handles.
                prev.mlp.pin_linears()
                for key in MLP:
                    record(dm.find_module(key))
            for conv in (prev.attn_conv, prev.mlp_conv):
                if conv.proj.key in CONV:
                    conv.proj.pin_linears()
                    record(conv.proj)
        if len(mapped) > before:
            after_pin()

    return callback, mapped


def load_draft(path, meta):
    from exllamav3 import Cache, CacheLayer_quant, Config, Model

    clean()
    meta["before_draft"] = mem()
    cfg = Config.from_directory(str(path))
    cfg.stc.arena_enable = False
    cfg.infer_params.no_reconstruct = True
    dm = Model.from_config(cfg, swa_full=False)
    dc = Cache(
        dm,
        max_num_tokens=16384,
        layer_type=CacheLayer_quant,
        k_bits=4,
        v_bits=4,
        max_batch_size=1,
        max_history=32,
    )
    callback, mapped = pin_callback(dm)
    dm.load(max_batch_size=1, max_chunk_size=256, use_per_device=[8], verbose=False, callback=callback)
    rings = sum(m.storage_size() for m in dc.recurrent_layers.values()) / M
    if (
        mapped != PINS
        or len(dm.selector._pinned_store) != 2
        or rings != 50
        or len(dm.get_recurrent_layers()) != 5
        or dm.draft_verifier_params["export_state_layers"] != {1, 13, 25, 37, 49}
        or any(torch.device(m.device).type != "cuda" for m in dm.modules)
    ):
        raise RuntimeError("Unexpected draft placement, taps or rings")
    clean()
    meta.update(
        mapped_trellises_mib=mapped,
        rings_mib=rings,
        after_draft=mem(),
        resident_weight_mib=899951800 / M - 197.3125 - sum(mapped.values()),
    )
    return dm, dc
