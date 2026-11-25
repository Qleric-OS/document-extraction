"""Retrieval circuit: cleaner hook + window behavior. No LLM, no key, no network.

Run: python -m unittest tests.test_retrieval -v
"""
from __future__ import annotations

import unittest

from qleric.core import _clean_filing_lines, _targeted_context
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


if __name__ == "__main__":
    unittest.main()
