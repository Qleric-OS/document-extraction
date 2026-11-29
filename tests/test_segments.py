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
    def test_wrap_appends_to_previous(self):
        xs4 = (72, 200, 300, 400)
        hdr = row(100, ["Service", "Units", "Price", "Amount"], xs4)
        g1 = row(120, ["Widget", "2", "$9", "$18"], xs4)
        wrap = [W(72, 130, "extra detail here")]
        g2 = row(146, ["Gadget", "1", "$5", "$5"], xs4)
        ts = find_word_tables(hdr + g1 + wrap + g2, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].rows[0][0], "Widget extra detail here")
        self.assertEqual(len(ts[0].rows), 2)

    def test_leading_wrap_prepends_to_next(self):
        xs4 = (72, 200, 300, 400)
        hdr = row(100, ["Service", "Units", "Price", "Amount"], xs4)
        wrap = [W(72, 112, "product line alpha")]
        g1 = row(120, ["Fee pack", "2", "$9", "$18"], xs4)
        ts = find_word_tables(hdr + wrap + g1, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].rows[0][0], "product line alpha Fee pack")

    def test_wrap_attaches_to_prev_on_split(self):
        # Adjacent wrap belongs to the closing block even across a split.
        xs4 = (72, 200, 300, 400)
        hdr = row(100, ["Service", "Units", "Price", "Amount"], xs4)
        g1 = row(120, ["Widget", "2", "$9", "$18"], xs4)
        wrap = [W(72, 132, "extra detail here")]
        hdr2 = row(300, ["Fee", "Total"], xs4[:2])
        g2 = row(320, ["Late", "$3"], xs4[:2])
        ts = find_word_tables(hdr + g1 + wrap + hdr2 + g2, 1, H)
        self.assertEqual(len(ts), 2)
        self.assertEqual(ts[0].rows[0][0], "Widget extra detail here")
        self.assertEqual(ts[1].headers, ["Fee", "Total"])

    def test_distant_wrap_dropped_on_split(self):
        # Wrap far from the previous row is dropped, not attached, on split.
        xs4 = (72, 200, 300, 400)
        hdr = row(100, ["Service", "Units", "Price", "Amount"], xs4)
        g1 = row(120, ["Widget", "2", "$9", "$18"], xs4)
        wrap = [W(72, 200, "extra detail here")]
        hdr2 = row(300, ["Fee", "Total"], xs4[:2])
        g2 = row(320, ["Late", "$3"], xs4[:2])
        ts = find_word_tables(hdr + g1 + wrap + hdr2 + g2, 1, H)
        self.assertEqual(len(ts), 2)
        self.assertEqual(ts[0].rows[0][0], "Widget")
    def test_rects_column_major_in_rows_out(self):
        from qleric.tables.segments import _rows_from_rects
        # column-major flat input (fitz 1.27 order): 2 cols x 3 rows + header
        flat = [[0, 20 * r, 10, 20 * r + 10] for c in range(2) for r in range(3)]
        rows = _rows_from_rects(flat, 3)
        self.assertEqual(len(rows), 2)  # header stripped
        self.assertEqual([r[0][0] for r in rows], [0, 0])
        self.assertEqual([r[0][1] for r in rows], [20, 40])

    def test_rects_row_major_kept(self):
        from qleric.tables.segments import _rows_from_rects
        flat = [[10 * c, 20 * r, 10 * c + 10, 20 * r + 10] for r in range(3) for c in range(2)]
        rows = _rows_from_rects(flat, 3)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], [0, 20, 10, 30])
        self.assertEqual(rows[0][1], [10, 20, 20, 30])

    def test_rects_no_header_kept(self):
        from qleric.tables.segments import _rows_from_rects
        flat = [[10 * c, 20 * r, 10 * c + 10, 20 * r + 10] for r in range(2) for c in range(2)]
        self.assertEqual(len(_rows_from_rects(flat, 3)), 2)

    def test_rects_mismatch_empty(self):
        from qleric.tables.segments import _rows_from_rects
        flat = [[0, 0, 10, 10], [0, 50, 10, 60], [0, 100, 10, 110]]
        self.assertEqual(_rows_from_rects(flat, 5), [])
        self.assertEqual(_rows_from_rects([], 3), [])
        self.assertEqual(_rows_from_rects([["junk"]], 2), [])

    def test_rects_grouped_and_objects(self):
        from qleric.tables.segments import _rows_from_rects
        class R:
            def __init__(self, x0, y0, x1, y1): self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        grouped = [[R(0, 0, 10, 10), R(10, 0, 20, 10)], [R(0, 20, 10, 30), R(10, 20, 20, 30)]]
        rows = _rows_from_rects(grouped, 2)
        self.assertEqual(len(rows), 1)  # header stripped
        self.assertEqual(rows[0][0][:2], [0, 20])
    def test_wide_pitch_does_not_split(self):
        # Real invoices run ~27-28pt row pitch (Decathlon); the split floor
        # sits above that and below stacked-table gaps (~50pt decoy).
        xs4 = (72, 200, 300, 400)
        words = row(100, ["A", "B", "C", "D"], xs4)
        words += row(128, ["1", "2", "3", "4"], xs4)
        words += row(155, ["5", "6", "7", "8"], xs4)
        ts = find_word_tables(words, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(len(ts[0].rows), 2)

    def test_region_filters_words(self):
        from qleric.tables.segments import find_word_tables_region
        xs4 = (72, 200, 300, 400)
        words = row(100, ["A", "B", "C", "D"], xs4) + row(120, ["1", "2", "3", "4"], xs4)
        words += row(500, ["X", "Y", "Z", "W"], xs4) + row(520, ["9", "8", "7", "6"], xs4)
        ts = find_word_tables_region(words, 90, 200, 1, H)
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0].headers, ["A", "B", "C", "D"])
        self.assertEqual(len(ts[0].rows), 1)
        ts2 = find_word_tables_region(words, 490, 792, 1, H)
        self.assertEqual(len(ts2), 1)
        self.assertEqual(ts2[0].headers, ["X", "Y", "Z", "W"])

    def test_rect_band(self):
        from qleric.tables.segments import _rect_band
        self.assertEqual(_rect_band([[0, 10, 5, 20], [5, 10, 9, 30]]), (10, 30))
        self.assertEqual(_rect_band([]), None)
        self.assertEqual(_rect_band([["x"]]), None)
        self.assertEqual(_rect_band([[(0, 10, 5, 20)], [(5, 0, 9, 5)]]), (0, 20))

if __name__ == "__main__":
    unittest.main()
