# SPDX-License-Identifier: Apache-2.0
"""CPU checks for arithmetic, routing, lifetime, staging and proposal isolation."""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exl3_8gb_turbo import GENERATOR_OPTIONS, HeadSwap, attach, attach_sam, union_rescore
from exl3_8gb_turbo import _integration as api
from exl3_8gb_turbo.async_prefetch import PLANS, BlockHook, Rotation
from exl3_8gb_turbo.head_swap import DenseScreen, postprocess, shortlist
from exl3_8gb_turbo.sam_turbo_wrapper import LiveRanker


def fixture(v=41, d=32):
    rng = torch.Generator().manual_seed(7)
    weights = torch.randn(v, d, generator=rng).half()
    x = torch.randn(1, 16, d, generator=rng).half()
    return weights, x


class UnionTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.x = fixture(v=512)
        self.x = self.x[0]

    def test_real_k_with_all_widths(self):
        for q in (1, 4, 8, 16):
            with self.subTest(q=q):
                x = self.x[:q]
                full = x.double() @ self.rows.double().T
                ids = full.topk(256).indices
                got = union_rescore(x, self.rows, ids, dtype=torch.float64)
                self.assertTrue(torch.equal(got.values, full.gather(1, ids)))
                self.assertTrue(torch.equal(got.argmax(), full.argmax(-1)))
                self.assertEqual(got.unique_rows, len(torch.unique(ids)))

    def test_identical_lists(self):
        ids = torch.arange(256).expand(16, 256)
        self.assertEqual(union_rescore(self.x, self.rows, ids).unique_rows, 256)

    def test_disjoint_lists(self):
        ids = torch.arange(512).reshape(16, 32)
        self.assertEqual(union_rescore(self.x, self.rows, ids).unique_rows, 512)

    def test_single_row_repeats(self):
        ids = torch.tensor([[2, 1, 1]])
        out = union_rescore(self.x[:1], self.rows, ids)
        self.assertEqual(out.unique_rows, 2)
        self.assertEqual(out.values[0, 1], out.values[0, 2])

    def test_no_cross_row_leak(self):
        ids = torch.tensor([[4, 2], [1, 4]])
        result = union_rescore(self.x[:2], self.rows, ids)
        out = result.dense(512, excluded=-torch.inf)
        self.assertTrue(out[0, 1].isneginf() and out[1, 2].isneginf())
        self.assertEqual(int(out.isfinite().sum()), 4)
        torch.testing.assert_close(out.gather(1, ids), result.values)

    def test_noncontiguous_inputs(self):
        x, w = self.x[:, ::2], self.rows[:, ::2]
        ids = torch.arange(128).view(8, 16).T
        result = union_rescore(x, w, ids)
        torch.testing.assert_close(result.values, (x.float() @ w.float().T).gather(1, ids))

    def test_invalid_ids(self):
        for bad in (-1, 512):
            with self.assertRaises(IndexError):
                union_rescore(self.x[:1], self.rows, torch.tensor([[bad]]))

    def test_invalid_inputs(self):
        for ids in (
            torch.tensor([1]),
            torch.zeros(16, 0, dtype=torch.long),
            torch.ones(15, 2, dtype=torch.long),
            torch.zeros(16, 1),
        ):
            with self.assertRaises(ValueError):
                union_rescore(self.x, self.rows, ids)

    def test_compact_tie_uses_smallest_id(self):
        x = torch.zeros(1, 32)
        out = union_rescore(x, self.rows, torch.tensor([[20, 15, 1, 3]]))
        self.assertEqual(int(out.argmax()), 1)
        self.assertEqual(int(out.dense(512).argmax()), 1)

    def test_cutoff_tie(self):
        scores = torch.tensor([[2.0, 2.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        self.assertEqual(shortlist(scores, 2).tolist(), [[3, 0], [3, 2]])

    def test_select_whole_vocab(self):
        self.assertEqual(shortlist(torch.zeros(2, 4), 4).tolist(), [list(range(4))] * 2)

    def test_shortlist_bounds(self):
        for k in (0, 4):
            with self.assertRaises(ValueError):
                shortlist(torch.ones(1, 3), k)


class FakeHead:
    def __init__(self, rows):
        self.rows = rows
        self.in_features = rows.shape[1]
        self.out_features_unpadded = len(rows)
        self.out_features = len(rows) + 3
        self.inner = SimpleNamespace(default_out_dtype=torch.half)
        self.lora_a_tensors = {}
        self.trim_padded_out = False
        self.pre_scale, self.softcap, self.post_scale = 0.19611613513818404, 20.0, 1.0
        self.calls = 0

    def forward(self, x, params, out_dtype=None):
        self.calls += 1
        raw = x.float() @ self.rows.float().T
        y = raw.to(out_dtype or torch.half)
        if not params.get("head_raw_unscaled"):
            y *= self.pre_scale
        if not params.get("head_raw_logits"):
            y = (20 * (y.float() / 20).tanh()).to(y.dtype)
        return torch.nn.functional.pad(y, (0, 3), value=-torch.inf)


class HeadTests(unittest.TestCase):
    def setUp(self):
        rows, self.x = fixture()
        self.head = FakeHead(rows)
        self.screen = DenseScreen(rows)
        self.swap = HeadSwap(self.head, mode="screen", screen=self.screen, k=8)

    def test_stock_compact_never_includes_padding(self):
        exact = HeadSwap(self.head, k=8)
        out = exact.stock_topk(self.x, {})
        ref = self.head.forward(self.x, {})
        self.assertTrue(torch.equal(out.values, ref.gather(-1, out.ids)))
        self.assertTrue(torch.equal(out.argmax(), ref.argmax(-1)))
        self.assertLess(int(out.ids.max()), 41)

    def test_audit_identifies_shortlist_miss_and_changed_input(self):
        w = torch.tensor([[1.0, 100.0], [2.0, -1.0]], dtype=torch.half)
        x = torch.tensor([[[1.0, 0.0]]], dtype=torch.half)
        screen = HeadSwap(FakeHead(w), mode="screen", screen=DenseScreen(w), k=1)
        stats = screen.audit(x, {}, control_x=-x)
        self.assertEqual(stats["shortlist_misses"], 1)
        self.assertEqual(stats["rescore_flips"], 0)
        self.assertEqual(stats["changed_inputs"], 1)
        self.assertEqual(stats["native_winner_changes"], 1)

    def test_audit_detects_flip_with_winner_present(self):
        swap = HeadSwap(self.head, mode="screen", screen=self.screen, k=41)
        self.screen.project = lambda x, ids: -(x.float() @ self.screen.rows[ids].float().T)
        stats = swap.audit(self.x, {})
        self.assertEqual(stats["shortlist_misses"], 0)
        self.assertEqual(stats["rescore_flips"], 16)

    def test_sign_scores(self):
        rows = torch.tensor([[0.0, -3.0, 3.0], [-1.0, 2.0, 3.0]], dtype=torch.half)
        scores = DenseScreen(rows).score(torch.tensor([[1.0, 2.0, 3.0]]))
        self.assertEqual(scores.tolist(), [[4.0, 8.0]])

    def test_batched_gather_once_per_block(self):
        self.screen.project = Mock(wraps=self.screen.project)
        out = self.swap.compact(self.x, {})
        self.screen.project.assert_called_once()
        unique = self.screen.project.call_args.args[1]
        self.assertTrue(torch.equal(unique, torch.unique(out.ids)))

    def test_serial_same_as_batch(self):
        for q in (1, 4, 8, 16):
            x = self.x[:, :q]
            got = self.swap.forward(x, {})
            ref = torch.cat([self.swap.forward(r, {}) for r in x.split(1, dim=1)], 1)
            self.assertTrue(torch.equal(got, ref))
            self.assertTrue(got.isfinite().all())
            self.assertEqual(int((got != -65504).sum()), q * 8)

    def test_exact_follows_stock_even_on_clear_shortlist_miss(self):
        rows = torch.tensor([[1.0, 100.0], [2.0, -1.0]], dtype=torch.half)
        x = torch.tensor([[[1.0, 0.0]]], dtype=torch.half)
        head = FakeHead(rows)
        approx = HeadSwap(head, mode="screen", screen=DenseScreen(rows), k=1)
        self.assertEqual(approx.forward(x, {}).argmax(), 0)
        self.assertEqual(HeadSwap(head, k=1).forward(x, {}).argmax(), 1)

    def test_draft_only_protects_target(self):
        router = HeadSwap(self.head, mode="draft", screen=self.screen, k=8)
        for p in ({}, {"head_raw_logits": True}, {"dflash2_anchor_ids": True}):
            self.assertTrue(torch.equal(router.forward(self.x, p), self.head.forward(self.x, p)))
        p = {"dflash2_anchor_ids": True, "head_raw_logits": True, "head_raw_unscaled": True}
        self.assertEqual(int(router.forward(self.x, p).isfinite().sum()), 16 * 8)

    def test_independent_raw_flags(self):
        for raw in (True, False):
            for bypass in (True, False):
                p = {"head_raw_logits": raw, "head_raw_unscaled": bypass}
                data = self.swap.compact(self.x, p)
                ref = self.head.forward(self.x, p).gather(-1, data.ids)
                self.assertTrue(torch.equal(data.values, ref))

    def test_scale_then_cap_then_post(self):
        result = postprocess(
            torch.tensor([10.0]), {}, pre_scale=2.0, softcap=5.0, post_scale=3.0, dtype=torch.half
        )
        self.assertEqual(result.item(), (5 * torch.tensor(4.0).tanh()).half().mul(3).item())

    def test_cap_uses_backend(self):
        cap = Mock()
        postprocess(
            torch.ones(2), {}, pre_scale=1.0, softcap=5.0, post_scale=1.0, dtype=torch.half, cap_fn=cap
        )
        cap.assert_called_once()
        self.assertEqual(cap.call_args.args[-1], 5.0)

    def test_preserve_width_padding_and_dtype(self):
        y = self.swap.forward(self.x, {}, torch.float32)
        self.assertEqual(y.shape, (1, 16, 44))
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue((y[..., 41:] == -65504).all())
        self.head.trim_padded_out = True
        self.assertEqual(self.swap.forward(self.x[0], {}).shape, (16, 41))

    def test_fallbacks(self):
        for p in ({"ovr": {}}, {"reconstruct": True}, {"capture": True}):
            self.swap.forward(self.x, p)
        self.swap.forward(self.x.repeat(1, 2, 1), {})
        self.head.lora_a_tensors[1] = object()
        self.swap.forward(self.x, {})
        self.assertEqual(self.head.calls, 5)

    def test_reject_unsupported_shape(self):
        for bad in (self.x.float(), self.x[:, :0], self.x.repeat(2, 1, 1), self.x[..., 1:]):
            with self.assertRaises(ValueError):
                self.swap.compact(bad, {})

    def test_reject_unsupported_modes(self):
        for kwargs in ({"mode": "bad"}, {"mode": "draft", "k": 3}, {"k": 42}, {"k": 0}):
            with self.assertRaises(ValueError):
                HeadSwap(self.head, **kwargs)

    def test_mapped_probe_rejects_signed_zero(self):
        ref = torch.tensor([[[0.0]]], dtype=torch.half)
        with self.assertRaises(RuntimeError):
            api._check_parity(lambda x, p: -ref, [(self.x, ref)])

    def test_screen_probe(self):
        probes = [(self.x[:, :q], self.head.forward(self.x[:, :q], {})) for q in (1, 4, 8, 16)]
        api._check_parity(self.head.forward, probes, self.swap)


def ring(count=4, slots=1):
    return Rotation({i: torch.full((5, i + 1), i, dtype=torch.int16) for i in range(count)}, slots)


class Block:
    def forward(self, x):
        return x + 1


class PrefetchTests(unittest.TestCase):
    def test_round_trip_all_layouts(self):
        for layers, slots in PLANS.values():
            host = {i: torch.full((4, 6 + i % 5), i, dtype=torch.int16) for i in layers}
            r = Rotation(host, slots)
            self.assertEqual(len({t.data_ptr() for t in r.dst.values()}), slots)
            for _ in range(50):
                for i in layers:
                    with r.read(i) as staged:
                        self.assertTrue(torch.equal(staged, host[i]))
            self.assertEqual(r.cursor, 50 * len(layers))
            r.close()

    def test_bad_layout(self):
        for count, slots in ((0, 1), (2, 0), (3, 2), (2, 2)):
            with self.assertRaises(ValueError):
                ring(count, slots)

    def test_bad_trellis(self):
        for bad in (
            torch.empty(4),
            torch.empty(0, dtype=torch.int16),
            torch.ones(2, 3, dtype=torch.int16).T,
        ):
            with self.assertRaises(ValueError):
                Rotation({0: bad, 1: bad})

    def test_unexpected_order_fails_closed(self):
        r = ring()
        with self.assertRaises(RuntimeError), r.read(1):
            pass
        with self.assertRaises(RuntimeError), r.read(0):
            pass

    def test_stale_slot(self):
        r = ring()
        r.owner[0] = 9
        with self.assertRaises(RuntimeError), r.read(0):
            pass

    def test_nested_calls(self):
        r = ring()
        with self.assertRaises(RuntimeError), r.read(0), r.read(0):
            pass

    def test_block_failure_poison(self):
        r = ring()
        with self.assertRaises(ValueError), r.read(0):
            raise ValueError("aborted")
        self.assertTrue(r.failed)
        self.assertEqual(r.cursor, 0)
        r.close()

    def test_corruption_detected(self):
        r = ring()
        r.dst[0].add_(1)
        with self.assertRaises(RuntimeError):
            r.verify()

    def test_close_idempotent(self):
        r = ring()
        r.close()
        r.close()
        with self.assertRaises(RuntimeError), r.read(0):
            pass

    def test_guard_different_thread(self):
        r = ring()
        r.thread = -1
        with self.assertRaises(RuntimeError), r.read(0):
            pass

    def test_scoped_hook(self):
        r = ring(2)
        a, b, other = Block(), Block(), Block()
        original = Block.forward
        hook = BlockHook({0: a, 1: b}, r)
        hook.install()
        try:
            self.assertNotIn("forward", vars(a))
            self.assertEqual(other.forward(1), 2)
            self.assertEqual(r.cursor, 0)
            self.assertEqual(b.forward(a.forward(0)), 2)
            self.assertEqual(r.cursor, 2)
            with self.assertRaises(RuntimeError):
                BlockHook({0: other}, r).install()
        finally:
            hook.close()
        self.assertIs(Block.forward, original)


class Job:
    def __init__(self):
        self.generator = None
        self.ids = torch.tensor([[1, 2, 3] * 5])
        self.sequences = [SimpleNamespace(sequence_ids=SimpleNamespace(torch=lambda: self.ids))]
        self.is_requeued = False
        self.orig_max_rq_tokens = self.forced_ids = None
        self.banned_strings, self.filters = [], []
        self.corpus_cursor = None

    def suffix_match(self, seq):
        return 0, len(seq[0]) - 3

    def get_ngram_draft(self, length):
        return None

    def enqueue(self):
        self.generator = SimpleNamespace(
            **GENERATOR_OPTIONS, hybrid_draft_tokens=0, draft_model=None, dynamic_draft=False
        )


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.job = Job()
        self.adapter = attach_sam(self.job)
        self.job.enqueue()

    def test_width_clamping(self):
        for n, expected in ((2, 0), (3, 3), (6, 3), (8, 7), (15, 15), (99, 15)):
            got = self.job.get_ngram_draft(n)
            self.assertEqual(got.shape, (1, expected))
        self.assertEqual(len(self.adapter.ranker.history), 15)

    def test_no_uncommitted_history(self):
        self.assertEqual(self.job.get_ngram_draft(15).tolist(), self.job.ids.tolist())
        self.job.ids = torch.cat((self.job.ids, torch.tensor([[37]])), 1)
        self.job.get_ngram_draft(15)
        self.assertEqual(self.adapter.ranker.history, self.job.ids[0].tolist())

    def test_rewind_rejected(self):
        self.job.get_ngram_draft(15)
        self.job.ids[0, 0] = 5
        with self.assertRaises(RuntimeError):
            self.job.get_ngram_draft(15)

    def test_disallow_requeue_and_filters(self):
        self.job.is_requeued = True
        with self.assertRaises(ValueError):
            self.job.get_ngram_draft(15)
        self.job.is_requeued = False
        self.job.filters = [object()]
        with self.assertRaises(ValueError):
            self.job.get_ngram_draft(15)

    def test_private_history(self):
        second = Job()
        adapter = attach_sam(second)
        self.job.get_ngram_draft(15)
        self.assertEqual(adapter.ranker.history, [])

    def test_corpus_and_external_ranker(self):
        ranker = Mock()
        ranker.propose.return_value = [(i, 44, 1.0) for i in range(15)]
        job = Job()
        attach_sam(job, ranker_factory=lambda: ranker)
        job.enqueue()
        job.suffix_match = lambda seq: (0, 1)
        job.corpus_cursor = SimpleNamespace(draft=lambda *args: (10, torch.tensor([[4, 3]])))
        self.assertEqual(job.get_ngram_draft(15).tolist(), [[44] * 15])
        self.assertEqual(ranker.propose.call_args.args[0][-2:], (10, [4, 3]))

    def test_no_match(self):
        ranker = LiveRanker()
        ranker.extend([1, 2, 3])
        self.assertEqual(ranker.propose((0, [], 0, []), limit=7), [])

    def test_restore(self):
        self.adapter.close()
        self.assertIsNone(self.job.get_ngram_draft(15))
        self.assertFalse(self.adapter.committed)

    def test_double_attach(self):
        with self.assertRaises(ValueError):
            attach_sam(self.job)


class IntegrationTests(unittest.TestCase):
    def test_unload_without_restoring_resident_weights(self):
        model = SimpleNamespace(unload=Mock())
        handle = api.Installation(model, "cpu", None)
        model._exl3_turbo = handle
        entry = Mock()
        handle.weights["head"] = entry
        with (
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "synchronize"),
        ):
            handle.unload()
            handle.close()
        entry.restore.assert_not_called()
        entry.arena.close.assert_called_once()
        model.unload.assert_called_once()
        self.assertFalse(hasattr(model, "_exl3_turbo"))

    def test_context_restores_slots_and_removes_hooks(self):
        model = SimpleNamespace()
        rows, _ = fixture()
        head = FakeHead(rows)
        handle = api.Installation(model, "cpu", head)
        handle.patched = True
        handle.swap = HeadSwap(head, k=8)
        head.forward = handle.swap.forward
        model._exl3_turbo = handle
        entry = Mock(location="slot")
        handle.weights[0] = entry
        handle.rotation = ring()
        with (
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "synchronize"),
            handle,
        ):
            self.assertIn("forward", vars(head))
        self.assertNotIn("forward", vars(head))
        entry.map.assert_called_once()
        entry.restore.assert_called_once()
        self.assertTrue(handle.closed)

    def test_version_gate_before_mutation(self):
        model = SimpleNamespace()
        with patch.object(api, "version", return_value="1.7.5"), self.assertRaises(RuntimeError):
            attach(model)
        self.assertFalse(vars(model))

    def test_reject_duplicate_and_incompatible_arguments(self):
        m = SimpleNamespace(_exl3_turbo=True)
        for mode, plan, k in (("bad", 0, 256), ("exact", 3, 256), ("screen", 4, 0)):
            with self.assertRaises(ValueError):
                api._validate(m, mode, plan, k)
        with self.assertRaises(RuntimeError):
            api._validate(m, "exact", 4, 256)

    def test_bind_transaction_restores_on_error(self):
        inner = SimpleNamespace(
            trellis=7, bc=8, suh=None, svh=None, K=4, bias=None, mcg=False, mul1=True, bsz1_xh_args=()
        )
        mlp = SimpleNamespace(
            bc=9,
            multi_gu=[10],
            bsz1_pa_args=[],
            device=None,
            load_local=Mock(side_effect=RuntimeError("test")),
        )
        modules = {"exllamav3.ext": Mock(), "exllamav3.util.tensor": Mock()}
        with patch.dict(sys.modules, modules), self.assertRaises(RuntimeError):
            api._bind(inner, 11, mlp)
        self.assertEqual((inner.trellis, inner.bc, mlp.bc, mlp.multi_gu), (7, 8, 9, [10]))

    def test_failed_install_restores_model(self):
        m = SimpleNamespace()
        with (
            patch.object(api, "version", return_value="1.7.6+cu128"),
            patch.object(api, "_validate", return_value=("cpu", None, [])),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "synchronize"),
            patch.object(api.Installation, "_install", side_effect=ValueError),
            self.assertRaises(ValueError),
        ):
            attach(m)
        self.assertFalse(vars(m))


if __name__ == "__main__":
    unittest.main()
