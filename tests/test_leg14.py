"""Unit tests for Phase 4 Leg 14: RapidOcrEngine plugin, deskew, line splitting, and scanned table hierarchy."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest

from qleric import grounding, table_to_json
from qleric.documents import Document, Page
from qleric.ingest.ocr import OcrEngine, ocr_words_to_tables
from qleric.ingest.ocr_onnx import (
    RapidOcrEngine,
    deskew_words,
    estimate_skew_angle,
    raw_ocr_lines_to_result,
    split_line_box_to_words,
)


def _rot_poly(x0: float, y0: float, x1: float, y1: float, angle_rad: float, cx: float, cy: float):
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    out = []
    for px, py in pts:
        dx, dy = px - cx, py - cy
        out.append([dx * cos_a - dy * sin_a + cx, dx * sin_a + dy * cos_a + cy])
    return out


class TestImportClosureAndOptionalDeps(unittest.TestCase):
    def test_zero_ml_imports_on_ingest_and_ocr_onnx(self):
        # Subprocess guarantees fresh interpreter import state
        code = (
            "import sys\n"
            "import qleric.ingest\n"
            "import qleric.ingest.ocr_onnx\n"
            "bad = [m for m in ('onnxruntime', 'rapidocr_onnxruntime', 'rapidocr', 'cv2', 'PIL', 'fitz') if m in sys.modules]\n"
            "assert not bad, f'leaked imports: {bad}'\n"
            "from qleric.ingest.ocr import OcrEngine\n"
            "from qleric.ingest.ocr_onnx import RapidOcrEngine\n"
            "eng = RapidOcrEngine()\n"
            "assert isinstance(eng, OcrEngine)\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_missing_optional_package_behavior(self):
        eng = RapidOcrEngine()
        if not eng.is_available():
            self.assertEqual(eng.name, "rapidocr-onnx-unavailable")
            res = eng.ocr_image(b"not-used")
            self.assertEqual(res.status, "unavailable")
            with self.assertRaises(ImportError):
                RapidOcrEngine(strict=True)


class TestLineSplittingAndDeskew(unittest.TestCase):
    def test_split_line_box_preserves_column_whitespace_gaps(self):
        words = split_line_box_to_words(
            (40.0, 100.0, 440.0, 114.0),
            "Total Revenue          1,250          1,400",
            0.94,
            line_num=1,
            sx=1.0,
            sy=1.0,
        )
        self.assertEqual([w.text for w in words], ["Total", "Revenue", "1,250", "1,400"])
        gap_in_phrase = words[1].bbox[0] - words[0].bbox[2]
        gap_between_cols = words[2].bbox[0] - words[1].bbox[2]
        self.assertGreater(gap_between_cols, gap_in_phrase * 4.0)

    def test_deskew_restores_5deg_tilted_rows(self):
        ang = math.radians(5.0)
        cx, cy = 300.0, 400.0
        # Two wide multi-word lines + multi-column items rotated 5 degrees in pixel space (sx=sy=1)
        raw_lines = [
            (_rot_poly(50, 100, 260, 112, ang, cx, cy), "Operating Revenues Summary", 0.96),
            (_rot_poly(320, 100, 410, 112, ang, cx, cy), "1,250", 0.95),
            (_rot_poly(50, 124, 260, 136, ang, cx, cy), "Total Operating Expenses", 0.96),
            (_rot_poly(320, 124, 410, 136, ang, cx, cy), "890", 0.95),
            (_rot_poly(50, 148, 260, 160, ang, cx, cy), "Net Operating Income", 0.97),
            (_rot_poly(320, 148, 410, 160, ang, cx, cy), "360", 0.95),
        ]
        res = raw_ocr_lines_to_result(
            raw_lines, page_width=600.0, page_height=800.0, img_width=600, img_height=800,
        )
        self.assertEqual(res.status, "ok")
        # Row 1 words ("Operating" on left vs "1,250" on right) must align horizontally after deskew
        op_w = next(w for w in res.words if w.text == "Operating")
        num_w = next(w for w in res.words if w.text == "1,250")
        y_diff = abs(((op_w.bbox[1] + op_w.bbox[3]) * 0.5) - ((num_w.bbox[1] + num_w.bbox[3]) * 0.5))
        self.assertLess(y_diff, 2.5)
        self.assertGreater(abs(math.degrees(estimate_skew_angle([((50, 100, 260, 112), ang)] * 3)) - 5.0), -0.5)
        self.assertEqual(len(deskew_words(res.words, 0.0, 300.0, 400.0)), len(res.words))

    def test_calibrated_low_quality_rejection(self):
        # Confidence below RapidOcrEngine's 0.55 floor must be rejected as low-quality
        low_lines = [
            ([[10, 10], [100, 10], [100, 24], [10, 24]], "First faint line words", 0.49),
            ([[10, 30], [100, 30], [100, 44], [10, 44]], "Second faint line words", 0.50),
        ]
        res = raw_ocr_lines_to_result(low_lines, page_width=600, page_height=800, img_width=600, img_height=800)
        self.assertEqual(res.status, "low-quality")


class TestOcrScannedTablesAndHierarchy(unittest.TestCase):
    def test_scanned_line_boxes_to_hierarchical_json(self):
        # Simulate PP-OCR line detections on a financial statement image (sx=sy=1)
        raw_lines = [
            ([[40, 60], [220, 60], [220, 72], [40, 72]], "($ in millions)", 0.96),
            ([[260, 88], [480, 88], [480, 100], [260, 100]], "Year Ended Dec 31", 0.97),
            ([[40, 108], [130, 108], [130, 120], [40, 120]], "Line Item", 0.97),
            ([[270, 108], [320, 108], [320, 120], [270, 120]], "2023", 0.98),
            ([[410, 108], [460, 108], [460, 120], [410, 120]], "2022", 0.98),
            ([[40, 130], [165, 130], [165, 142], [40, 142]], "Current Assets", 0.96),
            ([[52, 150], [470, 150], [470, 162], [52, 162]], "Cash                              1,250              1,100", 0.95),
            ([[52, 170], [470, 170], [470, 182], [52, 182]], "Receivables                         450                400", 0.95),
            ([[40, 194], [185, 194], [185, 206], [40, 206]], "Current Liabilities", 0.96),
            ([[52, 214], [470, 214], [470, 226], [52, 226]], "Accounts Payable                    300                280", 0.95),
        ]
        ocr_res = raw_ocr_lines_to_result(
            raw_lines, page_width=520.0, page_height=300.0, img_width=520, img_height=300,
        )
        self.assertEqual(ocr_res.status, "ok")
        tbls = ocr_words_to_tables(ocr_res.words, page_number=1, page_height=300.0)
        self.assertEqual(len(tbls), 1)
        tbl = tbls[0]
        self.assertTrue(tbl.cells)
        fake_doc = Document(format="PNG", pages=[Page(number=1, text=ocr_res.text, ocr=True, blocks=ocr_res.blocks)], tables=tbls)
        tj = table_to_json(tbl, doc=fake_doc)
        # Scale unit + column paths + projected row hierarchy + zero ungrounded cells
        self.assertIsNotNone(tj["scale_unit"])
        self.assertIn(["Year Ended Dec 31", "2023"], tj["column_paths"])
        self.assertIn(["Year Ended Dec 31", "2022"], tj["column_paths"])
        rows_by_lbl = {r["label"]: r for r in tj["rows"]}
        self.assertIn("Current Assets", rows_by_lbl["Cash"]["row_path"][:-1])
        self.assertIn("Current Liabilities", rows_by_lbl["Accounts Payable"]["row_path"][:-1])
        for row in tj["rows"]:
            for k, val in row["values"].items():
                if val:
                    self.assertEqual(len(row["bboxes"].get(k) or []), 4)


class TestNeuralOcrHallucinationGroundingLock(unittest.TestCase):
    def test_hostile_digits_and_negation_blocked_under_ocr(self):
        p_50m = Page(number=1, text="Aggregate cap equals $50,000,000.", ocr=True)
        p_neg = Page(number=1, text="The borrower shall n0t cancel early.", ocr=True)
        p_dig = Page(number=1, text="Aggregate l1ability cap is $5,000,000.", ocr=False)
        self.assertIsNone(grounding.locate("Aggregate cap equals $5,000,000", [p_50m], exact=False, ocr_tolerant=True))
        self.assertIsNone(grounding.locate("The borrower shall cancel early", [p_neg], exact=False, ocr_tolerant=True))
        self.assertIsNone(grounding.locate("Aggregate liability cap is $5,000,000", [p_dig], exact=True, ocr_tolerant=True))
        # Confined alphabetic homoglyph still resolves safely when ocr=True
        p_ok = Page(number=1, text="Aggregate l1ability cap is $5,000,000.", ocr=True)
        self.assertIsNotNone(grounding.locate("Aggregate liability cap is $5,000,000", [p_ok], exact=True, ocr_tolerant=True))


if __name__ == "__main__":
    unittest.main()
