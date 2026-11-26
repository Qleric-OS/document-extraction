"""Retrieval circuit: cleaner hook + window behavior. No LLM, no key, no network.

Run: python -m unittest tests.test_retrieval -v
"""
from __future__ import annotations

import unittest

from qleric.retrieval import _clean_filing_lines, _targeted_context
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

if __name__ == "__main__":
    unittest.main()
