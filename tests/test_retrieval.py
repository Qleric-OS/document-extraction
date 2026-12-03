"""Retrieval circuit: cleaner hook + window behavior. No LLM, no key, no network.

Run: python -m unittest tests.test_retrieval -v
"""
from __future__ import annotations

import unittest

from qleric.packs.contract import clean_filing_lines as _clean_filing_lines
from qleric.retrieval import _targeted_context
from qleric.documents import Document, Page


def doc_of(*lines: str):
    return Document(format="TXT", pages=[Page(number=1, text="\n".join(lines))])


class TestCleaner(unittest.TestCase):
    def test_strips_filing_lines(self):
        t = "Source: Company 10-K filed 2020\nReal clause about renewal terms here."
        self.assertEqual(_clean_filing_lines(t), "Real clause about renewal terms here.")

    def test_keeps_normal_lines(self):
        t = "First line.\nSecond line with 10-Kids playing outside."
        self.assertEqual(_clean_filing_lines(t), t)

    def test_custom_cleaner_honored(self):
        t = "MARKER drop me\nKeep this renewal clause please."
        ctx, _ = _targeted_context(
            doc_of(t), [{"name": "renewal_term", "retrieve": ["renewal"]}],
            clean=lambda s: "\n".join(ln for ln in s.splitlines() if "MARKER" not in ln))
        self.assertNotIn("MARKER", ctx)
        self.assertIn("renewal clause", ctx)

    def test_field_clean_context_hook_applied(self):
        t = "MARKER drop me\nKeep this renewal clause please."
        ctx, _ = _targeted_context(
            doc_of(t),
            [{"name": "renewal_term", "retrieve": ["renewal"],
              "clean_context": lambda s: "\n".join(ln for ln in s.splitlines() if "MARKER" not in ln)}],
        )
        self.assertNotIn("MARKER", ctx)
        self.assertIn("renewal clause", ctx)


class TestWindows(unittest.TestCase):
    def test_keyword_window_recall(self):
        # Gold span must survive into the emitted context (window recall).
        gold = "The parties agree that renewal requires thirty days written notice."
        doc = doc_of("Header fluff about nothing at all.", gold, "Trailing boilerplate text here.")
        ctx, stats = _targeted_context(
            doc, [{"name": "notice_period_to_terminate_renewal", "retrieve": ["renewal", "notice"]}])
        self.assertIn("thirty days written notice", ctx)
        self.assertGreater(stats["fields"]["notice_period_to_terminate_renewal"]["sent"], 0)

    def test_starved_field_gets_letterhead(self):
        doc = doc_of("Acme Corp seller of fine goods", "Nothing relevant on this page at all.")
        _, stats = _targeted_context(doc, [{"name": "seller", "retrieve": ["zzz-no-such-word"]}])
        self.assertEqual(stats["fields"]["seller"]["sent"], 1)

    def test_empty_doc_falls_back_flagged(self):
        doc = doc_of("Nothing relevant here at all.")
        ctx, stats = _targeted_context(doc, [{"name": "seller", "retrieve": ["zzz-no-such-word"]}])
        # letterhead fallback fires first, so fallback stays False; context exists
        self.assertTrue(ctx)
        self.assertFalse(stats["fallback"])


class TestRanking(unittest.TestCase):
    # Red pair (filed): keyword-stuffed surroundings outranked the operative
    # clause under raw key-counts. Fuzzy span-ranking must prefer the gold.
    def test_stuffed_decoys_lose_to_gold(self):
        import fitz
        decoy = ("Renewal notice: the parties acknowledge the forthcoming successive "
                 "renewal period and its automatic auto-renewal terms. " * 4)
        filler = ("This amendment is entered into as of March 3 2026 by Alpha Corp "
                  "and Beta LLC. " * 4)
        gold = "Amendment: the parties agree to extend the term by two additional years."
        doc = fitz.open()
        for _ in range(6):
            pg = doc.new_page(width=612, height=792)
            pg.insert_textbox(fitz.Rect(50, 72, 562, 720), decoy, fontsize=10, align=3)
        pg = doc.new_page(width=612, height=792)
        pg.insert_textbox(fitz.Rect(50, 72, 562, 700), filler + gold, fontsize=10, align=3)
        from qleric import parse as _parse
        d = _parse(doc.tobytes(), "pdf")
        self.assertFalse(d.pages[-1].sparse)
        field = {"name": "renewal_term",
                 "retrieve": ["renew", "successive", "auto-renew", "initial term", "extend"]}
        ctx, stats = _targeted_context(d, [field], budget=3000)
        self.assertIn("extend the term by two additional years", ctx)


class TestAnchors(unittest.TestCase):
    # T1 anchor induction (nsc_002/003, skl_002/003): paraphrase synonyms mined
    # from filed misses. Pins the pack data; behavior gated by eval_retrieve.
    def test_nsc_paraphrase_anchors(self):
        from qleric.packs import CONTRACT_FIELDS
        f = next(f for f in CONTRACT_FIELDS if f["name"] == "no_solicit_customers")
        for a in ["clientele", "win their business", "court buyers"]:
            self.assertIn(a, f["retrieve"])

    def test_skills_paraphrase_anchors(self):
        from qleric.packs import RESUME_FIELDS
        f = next(f for f in RESUME_FIELDS if f["name"] == "skills")
        for a in ["skill", "list", "comma", "separated", "values",
                  "technical toolbox", "toolbox", "daily drivers", "drivers"]:
            self.assertIn(a, f["retrieve"])

    def test_paraphrase_recall_keyless(self):
        gold = "Neither party shall approach the other's clientele to win their business."
        doc = doc_of("Header fluff about nothing at all.", gold, "Trailing boilerplate text here.")
        from qleric.packs import CONTRACT_FIELDS as _CF
        f = next(f for f in _CF if f["name"] == "no_solicit_customers")
        ctx, _ = _targeted_context(doc, [f])
        self.assertIn("approach the other's clientele", ctx)

if __name__ == "__main__":
    unittest.main()
