"""Hermetic tests for v1.0 closing §13.1: concurrent Phase B Reduce.

No network, no spend: core.chat is faked. Real grounding runs concurrently
on purpose (exercises Page.__dict__ memoization under threads).
"""
from __future__ import annotations

import re
import threading
import time
import unittest
from unittest.mock import patch

from qleric import core, costs, query
from qleric.coverage import _reduce_field_group, build_initial_ledger
from qleric.documents import Document, Page
from qleric.lm import LMError

NFIELDS = 8
NPAGES = 64


def _make_doc() -> Document:
    pages = []
    for i in range(NPAGES):
        fn = f"f{i % NFIELDS}"
        marker = f"Operative clause for {fn} recorded on page {i + 1}."
        pages.append(Page(number=i + 1, text=marker + " Padding lorem ipsum dolor sit amet. " * 40))
    return Document(format="TXT", pages=pages)


def _make_fields() -> list[dict]:
    return [
        {"name": f"f{i}", "strategy": "llm", "hint": f"operative clause f{i}", "retrieve": [f"f{i}"]}
        for i in range(NFIELDS)
    ]


def _map_hits(usr_p: str) -> dict:
    hits: dict[str, list[str]] = {}
    for m in re.finditer(r"\[(B\d+)\s*\|\s*Page\s*(\d+)\]\s*([^\n]+)", usr_p):
        bid, body = m.group(1), m.group(3)
        for i in range(NFIELDS):
            if f"Operative clause for f{i} " in body:
                hits.setdefault(f"f{i}", []).append(bid)
    return {"hits": hits}


def _reduce_all() -> dict:
    # Prefix (no page number) locates exact on every page of that field.
    return {
        f"f{i}": {
            "value": f"f{i}-value",
            "verbatim": f"Operative clause for f{i} recorded on page",
        }
        for i in range(NFIELDS)
    }


class TestConcurrentReduce(unittest.TestCase):
    def setUp(self):
        self._ledger_len = len(costs.LEDGER)

    def tearDown(self):
        del costs.LEDGER[self._ledger_len:]

    def test_parallel_reduce_matches_sequential_results(self):
        for _ in range(3):  # repeat to shake out races
            doc, fields = _make_doc(), _make_fields()
            with patch.object(core, "chat", side_effect=lambda s, u, h, model=None, max_completion=None: (
                _map_hits(u) if "high-recall document scanner" in s else _reduce_all()
            )):
                res = query(doc, fields, deep=True, coverage="full", max_workers=4)
            for i in range(NFIELDS):
                e = res["fields"][f"f{i}"]
                self.assertTrue(e["grounded"], f"f{i} ungrounded")
                self.assertEqual(e["value"], f"f{i}-value")
            cov = res["meta"]["coverage"]
            self.assertEqual(cov["coverage_ratio"], 1.0)
            self.assertEqual(cov["uninspected_pages"], [])

    def test_reduce_batches_truly_overlap(self):
        intervals: list[tuple[float, float]] = []
        lock = threading.Lock()

        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                return _map_hits(usr_p)
            t0 = time.perf_counter()
            time.sleep(0.05)
            out = _reduce_all()
            with lock:
                intervals.append((t0, time.perf_counter()))
            return out

        doc, fields = _make_doc(), _make_fields()
        with patch.object(core, "chat", side_effect=fake_chat):
            query(doc, fields, deep=True, coverage="full", max_workers=4)
        self.assertGreaterEqual(len(intervals), 2)
        overlapped = any(a0 < b1 and b0 < a1 for x, (a0, a1) in enumerate(intervals) for b0, b1 in intervals[x + 1:])
        self.assertTrue(overlapped, f"zero overlap across {len(intervals)} reduce calls")

    def test_cost_attribution_exact_under_threads(self):
        unit = costs.price("gpt-6-luna", 100, 50)
        n_calls = {"n": 0}
        count_lock = threading.Lock()

        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                return _map_hits(usr_p)
            costs.record("gpt-6-luna", 100, 50, 100, 50, unit)
            with count_lock:
                n_calls["n"] += 1
            return _reduce_all()

        c0 = costs.total()
        doc, fields = _make_doc(), _make_fields()
        with patch.object(core, "chat", side_effect=fake_chat):
            res = query(doc, fields, deep=True, coverage="full", max_workers=4)
        n = n_calls["n"]
        self.assertGreaterEqual(n, 2)
        d1 = costs.total()
        self.assertEqual(d1["calls"] - c0["calls"], n)
        self.assertEqual(d1["prompt_tokens"] - c0["prompt_tokens"], 100 * n)
        self.assertEqual(d1["completion_tokens"] - c0["completion_tokens"], 50 * n)
        self.assertEqual(res["meta"]["coverage"]["cost_usd"], round(n * unit, 6))

    def test_lmerror_notes_all_fields_without_loss(self):
        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                return _map_hits(usr_p)
            raise LMError("LLM request failed: 503")

        doc, fields = _make_doc(), _make_fields()
        with patch.object(core, "chat", side_effect=fake_chat):
            res = query(doc, fields, deep=True, coverage="full", max_workers=4)
        for i in range(NFIELDS):
            e = res["fields"][f"f{i}"]
            self.assertFalse(e["grounded"])
            self.assertIn("503", e["note"])
        cov = res["meta"]["coverage"]
        self.assertEqual(cov["coverage_ratio"], 1.0)  # pages stay SCREENED_MAP

    def test_worker_exception_propagates(self):
        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                return _map_hits(usr_p)
            raise RuntimeError("boom")

        doc, fields = _make_doc(), _make_fields()
        with patch.object(core, "chat", side_effect=fake_chat):
            with self.assertRaises(RuntimeError):
                query(doc, fields, deep=True, coverage="full", max_workers=4)

    def test_tripped_breaker_skips_chat(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="hello")])
        ledger = build_initial_ledger(doc, mode="full", max_cost_usd=0.05)
        tracker = costs.CostTracker()
        tracker.add(0, 0, 999.0)
        calls = {"n": 0}

        def fake_chat(*a, **k):
            calls["n"] += 1
            raise AssertionError("must not be called")

        _reduce_field_group(
            doc, [{"name": "f", "strategy": "llm"}], {"f": ["[Page 1] hello"]}, {},
            ledger, chat_fn=fake_chat, ground_fn=lambda d, f, i: None,
            field_line_fn=lambda f, v: f"- {f['name']}", system_prompt="s",
            schema_hint_fn=lambda g: "{}", system_compact="s",
            schema_hint_compact_fn=lambda g: "{}", compact=False, tracker=tracker,
            max_cost_usd=0.05, reduce_lock=threading.Lock(),
        )
        self.assertTrue(ledger.budget_exceeded)
        self.assertEqual(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
