"""Unit tests for Phase 5 Leg 17: CoverageLedger, Map-Filter-Reduce, max_cost_usd & thread cost isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
import re
import unittest
from unittest.mock import patch

from qleric import core, costs, query
from qleric.coverage import (
    CERTIFIED_ABSENT,
    EXTERNAL_DEPENDENCY_GAP,
    FAST_PARTIAL_READ,
    INSPECTED_DEEP,
    LOW_QUALITY_SCAN_GAP,
    SCREENED_MAP,
    SKIPPED_LOW_QUALITY_SCAN,
    SKIPPED_SPARSE,
    UNINSPECTED_BUDGET_CAP,
    UNVERIFIED_BUDGET_CAP,
    UNVERIFIED_ERROR,
    UNVERIFIED_KEYLESS,
    UNVERIFIED_VISUAL_GAP,
    build_initial_ledger,
    build_overlapping_chunks,
)
from qleric.documents import Document, Page


class TestCoverageLedgerAndAbstentions(unittest.TestCase):
    def test_fail_closed_abstention_taxonomy(self):
        pages = [Page(number=i + 1, text=f"Page {i + 1} routine administrative text.") for i in range(4)]
        doc_clean = Document(format="TXT", pages=pages)
        field = {"name": "limit_rule", "strategy": "llm", "hint": "annual aggregate cap", "retrieve": ["aggregate", "cap"]}

        # 1. Fast mode -> FAST_PARTIAL_READ
        lf = build_initial_ledger(doc_clean, mode="fast")
        self.assertEqual(lf.classify_abstention(field, deep=True), FAST_PARTIAL_READ)

        # 2. Full mode + deep=False -> UNVERIFIED_KEYLESS
        lfull = build_initial_ledger(doc_clean, mode="full")
        self.assertEqual(lfull.classify_abstention(field, deep=False), UNVERIFIED_KEYLESS)

        # 3. Full mode + not run / error -> UNVERIFIED_ERROR
        self.assertEqual(lfull.classify_abstention(field, deep=True), UNVERIFIED_ERROR)
        lfull.mark_pages([1, 2, 3], SCREENED_MAP)
        lfull.mark_error_if_uninspected([4])
        self.assertEqual(lfull.classify_abstention(field, deep=True), UNVERIFIED_ERROR)

        # 4. Budget cap -> UNVERIFIED_BUDGET_CAP
        lbud = build_initial_ledger(doc_clean, mode="full", max_cost_usd=0.01)
        lbud.mark_pages([1, 2], SCREENED_MAP)
        lbud.mark_budget_cap_if_uninspected([3, 4])
        lbud.budget_exceeded = True
        self.assertEqual(lbud.classify_abstention(field, deep=True), UNVERIFIED_BUDGET_CAP)

        # 5. Low-quality scan -> LOW_QUALITY_SCAN_GAP (never CERTIFIED_ABSENT)
        doc_lq = Document(
            format="PDF",
            pages=pages,
            meta={"low_quality_pages": [3], "ingest": {"reading_order": ["legacy", "legacy", "ocr-low-quality", "legacy"]}},
        )
        llq = build_initial_ledger(doc_lq, mode="full")
        self.assertEqual(llq.page_states[3], SKIPPED_LOW_QUALITY_SCAN)
        llq.mark_pages([1, 2, 4], SCREENED_MAP)
        self.assertEqual(llq.classify_abstention(field, deep=True), LOW_QUALITY_SCAN_GAP)

        # 6. Large uninspected sparse visual page -> UNVERIFIED_VISUAL_GAP
        doc_vis = Document(
            format="PDF",
            pages=[pages[0], Page(number=2, text="", sparse=True), pages[2]],
            meta={
                "ingest": {
                    "images": [
                        {"total": 0, "images": []},
                        {"total": 1, "images": [{"xref": 9, "width": 800, "height": 600, "icon": False}]},
                        {"total": 0, "images": []},
                    ]
                }
            },
        )
        lvis = build_initial_ledger(doc_vis, mode="full")
        self.assertEqual(lvis.page_states[2], SKIPPED_SPARSE)
        self.assertEqual(lvis.uninspected_visual_pages, [2])
        lvis.mark_pages([1, 3], SCREENED_MAP)
        self.assertEqual(lvis.classify_abstention(field, deep=True), UNVERIFIED_VISUAL_GAP)

        # 7. Unattached ExternalGap matching field stem -> EXTERNAL_DEPENDENCY_GAP
        lgap = build_initial_ledger(doc_clean, mode="full")
        lgap.mark_pages([1, 2, 3, 4], SCREENED_MAP)
        lgap.external_gaps = [{"ref": "Schedule B", "citing_page": 2, "citing_verbatim": "Aggregate cap limit appears on Schedule B."}]
        self.assertEqual(lgap.classify_abstention(field, deep=True), EXTERNAL_DEPENDENCY_GAP)

        # 8. Unrelated ExternalGap + 100% clean coverage -> CERTIFIED_ABSENT
        lgap.external_gaps = [{"ref": "Schedule Z", "citing_page": 2, "citing_verbatim": "Office parking passes on Schedule Z."}]
        self.assertEqual(lgap.classify_abstention(field, deep=True), CERTIFIED_ABSENT)

    def test_overlapping_chunks_preserve_seam_clauses(self):
        pages = [
            Page(number=i + 1, text=f"Paragraph {i + 1} alpha discussion " + ("word " * 140))
            for i in range(6)
        ]
        # Seam clause placed right at page 3-4 boundary inside small chunk window
        pages[2] = Page(number=3, text="Intro filler text.\nBoundary Clause Part A continues cleanly across seam.")
        pages[3] = Page(number=4, text="Boundary Clause Part B completes the full rule.\nTrailing text.")
        doc = Document(format="TXT", pages=pages)

        chunks = build_overlapping_chunks(doc, chunk_chars=1800, overlap_chars=400)
        self.assertGreaterEqual(len(chunks), 3)
        covered_pages = {p for ch in chunks for p in ch.pages}
        self.assertEqual(covered_pages, {1, 2, 3, 4, 5, 6})
        # Verify some chunk contains the overlapping seam block + next block
        all_chunk_texts = ["\n".join(b.text for b in ch.blocks) for ch in chunks]
        self.assertTrue(any("Boundary Clause Part A" in t and "Boundary Clause Part B" in t for t in all_chunk_texts))


class TestMapFilterReduceAndBreakers(unittest.TestCase):
    def test_full_coverage_paraphrased_needle_plus_buried_override_and_clean_absent(self):
        pages = [Page(number=i + 1, text=f"Section {i + 1}.1 Routine Operations.\nGeneral recordkeeping note {i}.") for i in range(40)]
        pages[0] = Page(number=1, text="Section 1.1 Definitions.\n\"Super Cap\" means $9,000,000 maximum threshold.")
        # Zero literal query keywords ("termination", "convenience") in buried paraphrase on p.32
        pages[31] = Page(
            number=32,
            text=(
                "Section 32.1 Discretionary Wind-Down Option.\n"
                "Subject to Section 38.4, Client may disengage without cause upon sixty days notice."
            ),
        )
        # Override clause on p.38
        pages[37] = Page(
            number=38,
            text=(
                "Section 38.4 Notice Adjustment.\n"
                "Notwithstanding Section 32.1, disengagement notice period is ninety days during peak cycles."
            ),
        )
        doc = Document(format="TXT", pages=pages)
        fields = [
            {"name": "wind_down", "strategy": "llm", "hint": "exit at convenience without cause", "retrieve": ["termination", "convenience"]},
            {"name": "royalty_tier", "strategy": "llm", "hint": "royalty percentage split", "retrieve": ["royalty", "percent"]},
        ]

        seen_reduce_docs: list[str] = []

        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                hits = {}
                for m in re.finditer(r"\[(B\d+)\s*\|\s*Page\s*(\d+)\]\s*([^\n]+)", usr_p):
                    bid, pno, body = m.group(1), int(m.group(2)), m.group(3)
                    if pno == 32 and "disengage without cause" in body:
                        hits.setdefault("wind_down", []).append(bid)
                return {"hits": hits}
            seen_reduce_docs.append(usr_p)
            return {
                "wind_down": {
                    "value": "90 days peak / 60 days standard",
                    "verbatim": [
                        "Client may disengage without cause upon sixty days notice.",
                        "Notwithstanding Section 32.1, disengagement notice period is ninety days during peak cycles.",
                    ],
                }
            }

        with patch.object(core, "chat", side_effect=fake_chat):
            res = query(doc, fields, deep=True, coverage="full", max_workers=4)

        cov = res["meta"]["coverage"]
        self.assertEqual(cov["mode"], "full")
        self.assertEqual(cov["coverage_ratio"], 1.0)
        self.assertEqual(cov["uninspected_pages"], [])
        self.assertEqual(res["fields"]["wind_down"]["grounded"], True)
        self.assertEqual(res["fields"]["wind_down"]["value"], "90 days peak / 60 days standard")
        self.assertIn("ninety", res["fields"]["wind_down"]["verbatim"])
        self.assertTrue(any("Section 38.4" in rd or "ninety days" in rd for rd in seen_reduce_docs))
        # royalty_tier had zero Map hits across 100% of clean pages -> CERTIFIED_ABSENT
        self.assertIsNone(res["fields"]["royalty_tier"]["value"])
        self.assertEqual(res["fields"]["royalty_tier"]["abstain_kind"], CERTIFIED_ABSENT)
        self.assertEqual(cov["page_states"][32], INSPECTED_DEEP)

    def test_max_cost_usd_breaker_fails_closed_to_unverified_budget_cap(self):
        pages = [
            Page(number=i + 1, text=f"Section {i + 1}.1 Routine Paragraph.\n" + ("Standard operational details here. " * 35))
            for i in range(45)
        ]
        doc = Document(format="TXT", pages=pages)
        field = {"name": "missing_rule", "strategy": "llm", "hint": "special option rule", "retrieve": ["special", "option"]}

        prev_len = len(costs.LEDGER)

        def expensive_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            costs.record("gpt-6-luna", 4000, 30, prompt_tokens=4000, completion_tokens=30, cost_usd=0.008)
            return {"hits": {}}

        try:
            with patch.object(core, "chat", side_effect=expensive_chat):
                res = query(doc, [field], deep=True, coverage="full", max_cost_usd=0.005, max_workers=1)
        finally:
            with costs._LOCK:
                del costs.LEDGER[prev_len:]

        cov = res["meta"]["coverage"]
        self.assertTrue(cov["budget_exceeded"])
        self.assertLess(cov["chunks_screened"], cov["chunks_total"])
        self.assertTrue(cov["uninspected_pages"])
        self.assertIn(UNINSPECTED_BUDGET_CAP, cov["page_states"].values())
        self.assertIsNone(res["fields"]["missing_rule"]["value"])
        self.assertEqual(res["fields"]["missing_rule"]["abstain_kind"], UNVERIFIED_BUDGET_CAP)

    def test_thread_safe_track_costs_isolation(self):
        prev_len = len(costs.LEDGER)
        try:
            with costs.track_costs() as outer:
                def worker(i: int):
                    costs.record("gpt-6-luna", 1000, 10, prompt_tokens=1000, completion_tokens=10, cost_usd=0.001 * (i + 1))

                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [pool.submit(contextvars.copy_context().run, worker, i) for i in range(4)]
                    for f in futs:
                        f.result()
            self.assertEqual(outer.calls, 4)
            self.assertAlmostEqual(outer.cost_usd, 0.010, places=6)
        finally:
            with costs._LOCK:
                del costs.LEDGER[prev_len:]

    def test_fast_mode_default_unchanged_and_marks_partial_abstention(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="Plain text page one.")])
        field = {"name": "missing_rule", "strategy": "llm", "hint": "absent item", "retrieve": ["absent"]}
        res = query(doc, [field], deep=False)
        self.assertEqual(res["meta"]["coverage"]["mode"], "fast")
        self.assertIsNone(res["fields"]["missing_rule"]["value"])
        self.assertEqual(res["fields"]["missing_rule"]["abstain_kind"], FAST_PARTIAL_READ)


if __name__ == "__main__":
    unittest.main()
