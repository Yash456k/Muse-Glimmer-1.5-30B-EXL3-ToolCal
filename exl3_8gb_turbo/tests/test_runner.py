# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the pinned engine contract. Real Job integration runs on CUDA."""

from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import pytest
import torch

from exl3_8gb_turbo import long96k, placement, prompts, selector16
from exl3_8gb_turbo.gate16 import Gate, Routing
from exl3_8gb_turbo.head_swap import HeadSwap, CompactLogits, VOCAB
from exl3_8gb_turbo.needle16 import make_needle
from exl3_8gb_turbo.workloads import suite


def test_screen_first_token_and_greedy_steps():
    head = Obj(
        forward=Mock(side_effect=AssertionError),
        in_features=2,
        out_features_unpadded=VOCAB,
        trim_padded_out=True,
        lora_a_tensors={},
        inner=Obj(default_out_dtype=torch.half),
        pre_scale=1.0,
        softcap=None,
        post_scale=1.0,
    )
    screen = Obj(
        score=lambda x: torch.arange(VOCAB).float()[None, :],
        project=lambda x, ids: (ids - VOCAB).float()[None, :],
        cap_fn=None,
    )
    swap = HeadSwap(head, mode="screen", screen=screen)
    for _ in range(4):
        logits = swap.forward(torch.ones((1, 1, 2), dtype=torch.half), {})
        assert logits.shape == (1, 1, VOCAB)
        assert torch.isfinite(logits).all()
        assert (logits == -65504).sum() == 201792
        assert logits.argmax() == VOCAB - 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_invalid_retained_logits_still_fail_first_token_check(bad):
    dense = CompactLogits(torch.tensor([[1]]), torch.tensor([[bad]]), 1).dense(4)
    assert not torch.isfinite(dense).all()
    assert torch.isfinite(dense[:, [0, 2, 3]]).all()


def test_ordered_pins():
    seen = []

    def linear(key):
        store = Obj(device=torch.device("cpu"), nbytes=placement.PINS.get(key, 0) * placement.M)
        return Obj(
            key=key,
            inner=Obj(_pinned_arena=Obj(pinned=True), _pinned_store=store),
            pin_linears=lambda: seen.append(key),
        )

    fc = Obj(proj=linear("fc"))
    blocks = [
        Obj(
            key=f"layers.{i}",
            mlp=Obj(pin_linears=lambda: seen.append("first_mlp")),
            attn_conv=Obj(proj=linear(f"layers.{i}.attention_conv.kernel_projection")),
            mlp_conv=Obj(proj=linear(f"layers.{i}.mlp_conv.kernel_projection")),
        )
        for i in range(5)
    ]
    dm = Obj(input_layer=fc, modules=[fc, *blocks], find_module=linear)
    cb, mapped = placement.pin_callback(dm, lambda: seen.append("free"))
    for i in range(7):
        cb(i, 6)
    assert seen == ["fc", "free", "first_mlp", *placement.CONV[:2], "free", *placement.CONV[2:], "free"]
    assert mapped == placement.PINS and sum(mapped.values()) == 221.8125
    assert placement.SETTINGS["EXL3_AUTOSPLIT_MARGIN_MB"] == "32"
    assert placement.SETTINGS["EXL3_DFLASH2_HOST_CB"] == "1"
    fc.proj.inner._pinned_arena.pinned = False
    with pytest.raises(RuntimeError):
        cb(1, 6)


def test_gate_mean_and_recovery():
    gate = Gate()
    for n in (3, 1, 2):
        gate.commit("ngram", n)
    assert not gate.remaining
    gate.commit("dflash2", 2)
    assert gate.remaining == 16
    for _ in range(16):
        gate.commit("fallback", 0)
    assert gate.probe
    gate.commit("dflash2", 15)
    assert not gate.probe and not gate.remaining


def test_render_and_encode():
    renderer = Mock()
    renderer.render.return_value = prompts.BOS + "<|start|>assistant"
    text = prompts.render(renderer, "Example")
    renderer.render.assert_called_once_with(
        messages=[{"role": "user", "content": "Example"}],
        bos_token=prompts.BOS,
        current_date="2026-12-28",
        reasoning_effort="low",
        add_generation_prompt=True,
    )
    tok = Mock()
    tok.encode.return_value = torch.tensor([[200008]])
    assert prompts.encode(tok, text) == [200008]
    tok.encode.assert_called_once_with(text, add_bos=False, encode_special_tokens=True)
    assert prompts.stop_ids(tok) == [200008]
    assert (
        prompts.final_channel(
            " to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>OK<|eot|>"
        )
        == "OK"
    )
    assert not prompts.final_channel(" to=self<|message|>unfinished")
    renderer.render.return_value = prompts.BOS + text
    with pytest.raises(ValueError):
        prompts.render(renderer, "Example")


def test_no_compiler(monkeypatch):
    monkeypatch.setattr(selector16, "WIDTH", 2)
    monkeypatch.setattr(selector16, "VOCAB", 3)

    def fill(ids, w, max_blocks):
        w.copy_(torch.tensor([[1.0, -2.0, 3.0], [2.0, -3.0, -4.0]]))

    inner = Obj(trellis=torch.tensor(0), reconstruct_columns=fill)
    with (
        patch.object(selector16, "TiledScreen", side_effect=RuntimeError("NVRTC missing")),
        pytest.warns(RuntimeWarning),
    ):
        screen = selector16.build_screen(inner)
    x = torch.tensor([[1.0, 2.0]])
    assert screen.score(x).tolist() == [[4.5, -7.5, -3.5]]
    assert screen.project(x, torch.tensor([0, 2])).tolist() == [[5.0, -5.0]]
    screen.close()


def test_archive_checks():
    import json

    _, expected = make_needle(3000)
    assert long96k.check("needle", json.dumps(expected), expected)["strict"] == 8
    assert (
        long96k.check("needle", json.dumps({"S" + k: v for k, v in expected.items()}), expected)["strict"]
        == 0
    )
    assert not long96k.check("jsonl", "{}", expected)["exact_12_records"]
    assert len(suite()) == 5


class T(int):
    shape = (1, 1, 6656)

    def clone(self):
        return T(self)

    def item(self):
        return int(self)


def cat(tokens, dim):
    assert dim == 1
    return list(tokens)


def test_lookup_flush_and_restore():
    observed = []
    state = Obj(position=50)

    def update(hidden, cache, params, lengths):
        start = params["cache_seqlens"]
        assert start == state.position
        assert lengths == [16] and len(hidden) == 5
        for layer, col in enumerate(hidden):
            assert col == [layer * 1000 + i for i in range(start, start + 16)]
        observed.append(start)
        state.position += 16

    seq = Obj(kv_position=50)
    job = Obj(is_prefill_done=lambda: True, recurrent_state=Obj(draft=state), sequences=[seq])

    def neural(*args):
        return "dflash2"

    def lookup(*args):
        return "ngram"

    g = Obj(
        draft_model=Obj(update_kv_from_target=update),
        active_jobs=[job],
        iterate_draftmodel_dflash_gen=neural,
        iterate_hybrid_gen=lookup,
    )
    r = Routing(g)
    with patch.dict("sys.modules", {"torch": Obj(cat=cat)}), r.install():
        for n in (1, 2, 1):
            assert g.iterate_draftmodel_dflash_gen([], 15) == "ngram"
            r.gate.commit(r.source, n)
        for block in (16, 6):
            if observed:
                assert g.iterate_draftmodel_dflash_gen([], 15) == "dflash2"
                r.gate.commit(r.source, 0)
            for _ in range(block):
                assert g.iterate_draftmodel_dflash_gen([], 15) is None
                pos = seq.kv_position
                g.draft_model.update_kv_from_target(
                    [T(1000 * k + pos) for k in range(5)],
                    None,
                    dict(cache_seqlens=T(pos), recurrent_states=[state]),
                    [1],
                )
                seq.kv_position += 1
                r.gate.commit(r.source, 0)
    assert not r.pending and observed == [50] and state.position == 66
    assert g.iterate_hybrid_gen == lookup and g.iterate_draftmodel_dflash_gen == neural
    assert g.draft_model.update_kv_from_target == update


def test_stock_job_loop_and_first_batch_accounting(monkeypatch):
    """Drive the public request loop with CPU Job events, including a separately reported stop."""
    import sys

    from exl3_8gb_turbo.cli import generate

    monkeypatch.setitem(sys.modules, "exllamav3", Obj(Job=Obj, GreedySampler=object))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 4096))
    tok = Obj(encode=lambda *a, **k: torch.tensor([200008]), decode=lambda *a, **k: ["OK"])

    class Generator:
        draft_model = None
        max_total_tokens = 16384

        def enqueue(self, job):
            self.job = job
            job.sequences = [Obj(kv_position=2)]
            job.new_tokens = 0
            assert job.stop_conditions == [200008]

        def num_remaining_jobs(self):
            return self.job.new_tokens < 4

        def iterate(self):
            self.job.new_tokens += 1
            if self.job.new_tokens == 4:
                yield {"eos_reason": "stop_token", "new_tokens": 4, "eos_triggering_token_id": 200008}
            else:
                logits = CompactLogits(torch.tensor([[2]]), torch.tensor([[3.0]]), 1).dense(VOCAB)
                if self.job.new_tokens == 1:
                    assert torch.isfinite(logits).all()
                yield {"token_ids": logits.argmax(-1)}

    row, ids, text = generate(Generator(), tok, "chat", [1, 2], 8, Obj(peak=lambda start: 17), stop=True)
    assert ids == [2, 2, 2] and text == "OK"
    assert row["first_tokens"] == 1 and row["decode_tokens"] == 3
    assert row["stop"]["eos_triggering_token_id"] == 200008
