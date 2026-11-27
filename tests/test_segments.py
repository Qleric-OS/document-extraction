"""Whitespace segmentation pins: synthetic word tuples, no PDFs, no key.

Word tuple: (x0, y0, x1, y1, text, ...). Page height 792.

Run: python -m unittest tests.test_segments -v
"""
from __future__ import annotations

import unittest

from qleric.tables.segments import find_word_tables

H = 792.0


def W(x, y, text, w=30):
    return (float(x), float(y), float(x + w), float(y + 10), text, 0, 0, 0)


def row(y, texts, xs=(72, 200, 300)):
    return [W(x, y, t) for x, t in zip(xs, texts)]


HDR = row(100, ["Description", "Qty", "Amount"])
ITEM = row(120, ["Widget", "2", "$9"])
ITEM2 = row(140, ["Gadget", "1", "$5"])


class TestSegments(unittest.TestCase):
    def test_basic_block(self):
        ts = find_word_tables(HDR + ITEM + ITEM2, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].headers, ["Description", "Qty", "Amount"])
        self.assertEqual(ts[0].rows, [["Widget", "2", "$9"], ["Gadget", "1", "$5"]])
        self.assertEqual(ts[0].page_number, 1)

    def test_no_header_no_table(self):
        words = row(100, ["hello world"]) + row(120, ["foo bar"])
        self.assertEqual(find_word_tables(words, 1, H), [])

    def test_single_group_header_ignored(self):
        words = row(100, ["Invoice"]) + ITEM
        self.assertEqual(find_word_tables(words, 1, H), [])
    def test_wrap_line_dropped(self):
        wrap = [W(72, 130, "continued")]
        ts = find_word_tables(row(100, ["A", "B", "C"]) + row(120, ["1", "2", "3"]) + wrap + row(140, ["4", "5", "6"]), 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(len(ts[0].rows), 2)
    def test_tiled_columns_catch_wide_body(self):
        # Body word past the header's right edge still assigns (midpoint tiling).
        hdr = row(100, ["Qty", "Price"], [200, 300])
        body = [W(200, 120, "2"), W(500, 120, "$10")]
        ts = find_word_tables(hdr + body, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].rows, [["2", "$10"]])
        self.assertEqual(len(ts[0].headers), 2)
    def test_wrap_does_not_break_pitch(self):
        # Dropped wrap still advances last_y: second group joins one block.
        xs4 = (72, 200, 300, 400)
        hdr = row(100, ["Service", "Units", "Price", "Amount"], xs4)
        g1 = row(120, ["A calls", "100", "$0.01", "$1.00"], xs4)
        wrap = [W(72, 132, "extra detail")]
        foot = row(146, ["Subtotal", "", "", "$1.00"], xs4)
        g2 = row(160, ["B GB", "10", "$0.03", "$0.30"], xs4)
        ts = find_word_tables(hdr + g1 + wrap + foot + g2, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(len(ts[0].rows), 3)

    def test_gap_splits_stacked(self):
        t2h = row(300, ["Price", "Total"])
        t2r = row(320, ["Adj", "$3"])
        ts = find_word_tables(HDR + ITEM + t2h + t2r, 1, H)
        self.assertEqual(len(ts), 2)
        self.assertEqual(ts[1].headers, ["Price", "Total"])

    def test_band_rows_ignored(self):
        top = row(10, ["Page", "1", "of 1"])
        ts = find_word_tables(top + HDR + ITEM, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].headers, ["Description", "Qty", "Amount"])

    def test_empty_rows_skipped(self):
        ts = find_word_tables(HDR + ITEM + ITEM2, 1, H)
        self.assertEqual(len(ts[0].rows), 2)

    def test_cells_default_empty(self):
        ts = find_word_tables(HDR + ITEM, 1, H)
        self.assertEqual(ts[0].cells, [])


if __name__ == "__main__":
    unittest.main()
