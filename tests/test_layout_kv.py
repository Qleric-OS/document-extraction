"""Unit tests for 2D spatial key-value extraction (strategy='kv')."""
from __future__ import annotations

import subprocess
import sys
import unittest

import fitz

from qleric import query
from qleric.ingest.pdf import parse_pdf
from qleric.ingest.types import Document, Page, TextBlock
from qleric.types import validate_fields


class TestLayoutKv(unittest.TestCase):
    def test_stdlib_only(self):
        code = (
            "import sys, qleric.layout.kv; "
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "{'fitz', 'pymupdf', 'docx', 'PIL', 'tesseract', 'rapidfuzz'}]; "
            "assert not bad, bad"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_validate_kv_spec(self):
        validate_fields([
            {"name": "advertiser", "strategy": "kv", "anchors": ["Advertiser"], "directions": ["right", "below"]},
            {"name": "addr", "strategy": "kv", "anchors": ["Billing Address"], "multiline": True, "max_lines": 4},
        ])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "bad", "strategy": "kv", "directions": ["diagonal"]}])

    def test_right_below_inline_and_barrier(self):
        doc = fitz.open()
        pg = doc.new_page(width=792, height=612)
        # Right-of pairs and empty cell barrier (Estimate has no value; Order # sits to its right)
        pg.insert_text((357.6, 56), "Advertiser", fontsize=8)
        pg.insert_text((429.6, 56), "Michael Bloomberg 2020, Inc", fontsize=8)
        pg.insert_text((357.6, 68), "Estimate Number", fontsize=8)
        pg.insert_text((585.6, 68), "Order #", fontsize=8)
        pg.insert_text((657.6, 68), "950658", fontsize=8)
        # Multiline address directly below
        pg.insert_text((76.8, 140), "Billing Address:", fontsize=8)
        pg.insert_text((76.8, 160), "711 Third Avenue", fontsize=9)
        pg.insert_text((76.8, 171), "New York, NY 10017", fontsize=9)
        # Inline pair
        pg.insert_text((76.8, 220), "Reference Code: REF-7721", fontsize=9)
        raw = doc.tobytes()

        parsed = parse_pdf(raw)
        fields = [
            {"name": "advertiser", "strategy": "kv", "anchors": ["Advertiser"]},
            {"name": "estimate", "strategy": "kv", "anchors": ["Estimate Number"], "directions": ["right"]},
            {"name": "order_num", "strategy": "kv", "anchors": ["Order #"]},
            {"name": "billing_addr", "strategy": "kv", "anchors": ["Billing Address"],
             "directions": ["right", "below"], "multiline": True, "max_lines": 3},
            {"name": "ref", "strategy": "kv", "anchors": ["Reference Code"]},
        ]
        res = query(parsed, fields, pdf_data=raw, deep=False)["fields"]
        self.assertEqual(res["advertiser"]["value"], "Michael Bloomberg 2020, Inc")
        self.assertEqual(res["advertiser"]["source"], "kv")
        self.assertTrue(res["advertiser"]["grounded"])
        self.assertTrue(res["advertiser"]["bbox"])

        # Barrier prevents jumping past 'Estimate Number' empty cell into 'Order #'
        self.assertIsNone(res["estimate"]["value"])
        self.assertFalse(res["estimate"]["grounded"])

        self.assertEqual(res["order_num"]["value"], "950658")
        self.assertEqual(res["billing_addr"]["value"], "711 Third Avenue\nNew York, NY 10017")
        self.assertTrue(res["billing_addr"]["grounded"])
        self.assertEqual(res["ref"]["value"], "REF-7721")

    def test_reject_and_txt_fallback(self):
        blocks = (
            TextBlock("Alias", (72, 80, 110, 92), font_size=8, line_no=0),
            TextBlock("N/A", (140, 80, 160, 92), font_size=8, line_no=1),
            TextBlock("Status", (72, 100, 110, 112), font_size=8, line_no=2),
            TextBlock("Active", (140, 100, 170, 112), font_size=8, line_no=3),
        )
        pdf_doc = Document(format="PDF", pages=[Page(number=1, text="Alias\nN/A\nStatus\nActive", blocks=blocks)])
        fields = [
            {"name": "alias", "strategy": "kv", "anchors": ["Alias"], "reject": r"^(?:N/A|none)$"},
            {"name": "status", "strategy": "kv", "anchors": ["Status"]},
        ]
        out = query(pdf_doc, fields, None, deep=False)["fields"]
        self.assertIsNone(out["alias"]["value"])
        self.assertEqual(out["status"]["value"], "Active")

        txt_doc = Document(format="TXT", pages=[Page(number=1, text="Status: Active")])
        out_txt = query(txt_doc, [fields[1]], None, deep=False)["fields"]
        self.assertEqual(out_txt["status"]["value"], "Active")
        self.assertTrue(out_txt["status"]["grounded"])

    def test_sublabel_skip_and_typed_row_scan(self):
        blocks = (
            TextBlock("Agency", (18, 192, 47, 201), font_size=8, line_no=0),
            TextBlock("Name:", (87, 192, 114, 201), font_size=8, line_no=1),
            TextBlock("Amplify Media", (172, 192, 226, 201), font_size=8, line_no=2),
            TextBlock("Totals", (300, 406, 330, 415), font_size=8, line_no=3),
            TextBlock("13", (360, 406, 372, 415), font_size=8, line_no=4),
            TextBlock("$6,070.00", (400, 406, 445, 415), font_size=8, line_no=5),
            TextBlock("Summary", (300, 430, 338, 439), font_size=8, line_no=6),
            TextBlock("10", (360, 430, 372, 439), font_size=8, line_no=7),
            TextBlock("Other Field:", (385, 430, 435, 439), font_size=8, line_no=8),
            TextBlock("$99.00", (450, 430, 480, 439), font_size=8, line_no=9),
        )
        doc = Document(
            format="PDF",
            pages=[Page(number=1, text="Agency\nName:\nAmplify Media\nTotals\n13\n$6,070.00\nSummary\n10\nOther Field:\n$99.00", blocks=blocks)],
        )
        fields = [
            {"name": "agency", "strategy": "kv", "anchors": ["Agency"], "directions": ["right"]},
            {"name": "total", "strategy": "kv", "anchors": ["Totals"], "directions": ["right"],
             "normalize": r"(\$[\d,]+\.\d{2})"},
            {"name": "blocked_sum", "strategy": "kv", "anchors": ["Summary"], "directions": ["right"],
             "normalize": r"(\$[\d,]+\.\d{2})"},
        ]
        out = query(doc, fields, None, deep=False)["fields"]
        self.assertEqual(out["agency"]["value"], "Amplify Media")
        self.assertTrue(out["agency"]["grounded"])
        self.assertEqual(out["total"]["value"], "$6,070.00")
        self.assertTrue(out["total"]["grounded"])
        self.assertIsNone(out["blocked_sum"]["value"])


if __name__ == "__main__":
    unittest.main()
