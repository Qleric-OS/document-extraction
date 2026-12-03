"""Unit tests for Page.blocks and hierarchical SectionNode document trees."""
from __future__ import annotations

import subprocess
import sys
import unittest

import fitz

from qleric.ingest.types import Document, Page, TextBlock
from qleric.ingest.pdf import parse_pdf
from qleric.layout.tree import SectionNode, build_tree, find_node_by_id, iter_nodes


class TestDocumentTree(unittest.TestCase):
    def test_stdlib_only(self):
        code = (
            "import sys, qleric.layout.tree; "
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "{'fitz', 'pymupdf', 'docx', 'PIL', 'tesseract', 'rapidfuzz'}]; "
            "assert not bad, bad"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_pdf_blocks_and_two_col_order(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        pg.insert_text((110, 60), "Unified Document Analysis", fontsize=16, fontname="helv")
        pg.insert_text((72, 120), "1. Introduction", fontsize=12, fontname="helv")
        for k in range(6):
            pg.insert_text((72, 140 + k * 14), f"Left column background line {k}.", fontsize=10)
        pg.insert_text((72, 235), "1.1 Scope", fontsize=11, fontname="helv")
        for k in range(5):
            pg.insert_text((72, 255 + k * 14), f"Nested child body line {k} here.", fontsize=10)
        pg.insert_text((330, 120), "2. Experiments", fontsize=12, fontname="helv")
        for k in range(11):
            pg.insert_text((330, 140 + k * 14), f"Right column evaluation line {k}.", fontsize=10)
        raw = doc.tobytes()

        parsed = parse_pdf(raw)
        self.assertEqual(len(parsed.pages), 1)
        blocks = parsed.pages[0].blocks
        self.assertTrue(len(blocks) >= 20)
        self.assertEqual(parsed.meta["ingest"]["reading_order"][0], "columns-2")

        tree = build_tree(parsed)
        self.assertEqual(tree.title, "Unified Document Analysis")
        self.assertEqual([c.id for c in tree.children], ["1", "2"])
        self.assertEqual([c.id for c in tree.children[0].children], ["1.1"])
        self.assertIn("background", tree.children[0].body)
        self.assertIn("Nested child", find_node_by_id(tree, "1.1").body)
        self.assertIn("evaluation line", find_node_by_id(tree, "2").body)

    def test_wrapped_multiline_heading_merged(self):
        b0 = TextBlock("Large Scale Hierarchy Benchmark", (72.0, 50.0, 400.0, 70.0), font_size=16.0, bold=True, line_no=0)
        b1 = TextBlock("Body narrative sentence explaining the overview in detail.", (72.0, 90.0, 480.0, 102.0), font_size=10.0, bold=False, line_no=1)
        b2 = TextBlock("1. Background and", (72.0, 120.0, 220.0, 134.0), font_size=12.0, bold=True, line_no=2)
        b3 = TextBlock("Experimental Design", (72.0, 136.0, 240.0, 150.0), font_size=12.0, bold=True, line_no=3)
        b4 = TextBlock("First content paragraph inside the merged section heading.", (72.0, 160.0, 480.0, 172.0), font_size=10.0, bold=False, line_no=4)
        doc = Document(format="PDF", pages=[Page(number=1, text="doc", blocks=(b0, b1, b2, b3, b4))])
        tree = build_tree(doc)
        self.assertEqual(len(tree.children), 1)
        self.assertEqual(tree.children[0].title, "1. Background and Experimental Design")
        self.assertIn("First content", tree.children[0].body)

    def test_labeled_and_roman_hierarchy(self):
        blocks = (
            TextBlock("Article I General Provisions", (72, 80, 300, 94), font_size=12.0, bold=True, line_no=0),
            TextBlock("Section 1.1 Definitions", (90, 104, 280, 116), font_size=11.0, bold=True, line_no=1),
            TextBlock("All defined expressions apply across all exhibits cleanly.", (90, 122, 480, 134), font_size=10.0, bold=False, line_no=2),
            TextBlock("Section 1.2 Construction", (90, 145, 280, 157), font_size=11.0, bold=True, line_no=3),
            TextBlock("Headings are for convenience only and do not alter scope.", (90, 163, 480, 175), font_size=10.0, bold=False, line_no=4),
        )
        doc = Document(format="PDF", pages=[Page(number=1, text="doc", blocks=blocks)])
        tree = build_tree(doc)
        self.assertEqual([c.id for c in tree.children], ["Article I"])
        self.assertEqual([c.id for c in tree.children[0].children], ["Section 1.1", "Section 1.2"])
        self.assertIsNotNone(find_node_by_id(tree, "1.2"))
        self.assertIn("Section 1.1 Definitions", tree.children[0].full_body())

    def test_txt_fallback_without_blocks(self):
        text = (
            "1. Scope of Services\n"
            "Provider delivers hosted infrastructure.\n"
            "1.1 Service Levels\n"
            "Uptime shall exceed 99.9 percent per month.\n"
            "2. Payment Schedule\n"
            "Invoices are due thirty days after issue.\n"
        )
        doc = Document(format="TXT", pages=[Page(number=1, text=text)])
        tree = build_tree(doc)
        self.assertEqual([c.id for c in tree.children], ["1", "2"])
        self.assertEqual([c.id for c in tree.children[0].children], ["1.1"])
        self.assertIsNone(tree.children[0].bbox)
        self.assertGreaterEqual(len(list(iter_nodes(tree))), 4)

    def test_ieee_letter_subsections_unnumbered_tiers_and_ack_guard(self):
        # 1) IEEE Roman + sentence-case lettered subsections + Ack citation guard + References
        blocks_ieee = (
            TextBlock("I. INTRODUCTION", (72, 80, 220, 92), font_size=10.5, bold=False, line_no=0),
            TextBlock("A. Configuration of the system", (72, 102, 260, 112), font_size=10.0, bold=False, line_no=1),
            TextBlock("First subtopic body paragraph with enough words.", (72, 118, 400, 128), font_size=9.5, bold=False, line_no=2),
            TextBlock("B. Simulation and calibration", (72, 140, 260, 150), font_size=10.0, bold=False, line_no=3),
            TextBlock("Second subtopic body paragraph.", (72, 156, 300, 166), font_size=9.5, bold=False, line_no=4),
            TextBlock("Acknowledgments", (72, 190, 200, 202), font_size=10.5, bold=True, line_no=5),
            TextBlock("We thank colleagues for feedback.", (72, 208, 300, 218), font_size=9.5, bold=False, line_no=6),
            TextBlock("A. Author and B. Author, Phys. Rev. A 81, 012305", (72, 226, 360, 236), font_size=9.5, bold=False, line_no=7),
            TextBlock("References", (72, 255, 160, 267), font_size=10.5, bold=True, line_no=8),
            TextBlock("[1] Another citation entry.", (72, 272, 260, 282), font_size=9.5, bold=False, line_no=9),
        )
        t1 = build_tree(Document(format="PDF", pages=[Page(number=1, text="ieee", blocks=blocks_ieee)]))
        self.assertEqual([c.id for c in t1.children], ["I", "h_1", "h_2"])
        self.assertEqual([c.id for c in t1.children[0].children], ["A", "B"])
        self.assertEqual(len(t1.children[1].children), 0)

        # 2) Unnumbered 3-tier font hierarchy + page-1 author line ignored
        blocks_unnum = (
            TextBlock("Unified Signal Modeling", (100, 50, 420, 68), font_size=16.0, bold=True, line_no=0),
            TextBlock("Alice Smith, Bob Jones", (140, 76, 360, 88), font_size=12.0, bold=True, line_no=1),
            TextBlock("Abstract", (72, 110, 140, 122), font_size=11.0, bold=True, line_no=2),
            TextBlock("Short abstract narrative explaining core scope cleanly.", (72, 128, 450, 138), font_size=9.5, bold=False, line_no=3),
            TextBlock("Model", (72, 170, 120, 184), font_size=14.0, bold=True, line_no=4),
            TextBlock("Architecture details", (72, 195, 220, 207), font_size=12.0, bold=True, line_no=5),
            TextBlock("Contrastive loss", (72, 220, 180, 230), font_size=10.0, bold=True, line_no=6),
            TextBlock("Detailed formulation paragraph of sufficient length for font stats.", (72, 236, 480, 246), font_size=9.5, bold=False, line_no=7),
        )
        t2 = build_tree(Document(format="PDF", pages=[Page(number=1, text="unnum", blocks=blocks_unnum)]))
        titles_top = [c.title for c in t2.children]
        self.assertNotIn("Alice Smith, Bob Jones", titles_top)
        self.assertEqual(titles_top, ["Abstract", "Model"])
        self.assertEqual(t2.children[1].children[0].title, "Architecture details")
        self.assertEqual(t2.children[1].children[0].children[0].title, "Contrastive loss")

    def test_reject_prose_xref_and_plot_unit_labels(self):
        blocks = (
            TextBlock("1 Introduction", (72, 80, 200, 94), font_size=12.0, bold=True, line_no=0),
            TextBlock("Narrative body sentence of normal font size and width.", (72, 100, 480, 112), font_size=10.0, bold=False, line_no=1),
            TextBlock("Section 3.1. In particular, letting x = 0.", (72, 130, 400, 142), font_size=10.0, bold=False, line_no=2),
            TextBlock("15 PWLS", (120, 200, 165, 212), font_size=10.0, bold=False, line_no=3),
            TextBlock("8 V[ms-1]", (120, 240, 175, 250), font_size=8.5, bold=False, line_no=4),
            TextBlock("Radius = 0.0469 R", (120, 280, 230, 293), font_size=11.0, bold=False, line_no=5),
        )
        tree = build_tree(Document(format="PDF", pages=[Page(number=1, text="doc", blocks=blocks)]))
        self.assertEqual([c.id for c in tree.children], ["1"])


if __name__ == "__main__":
    unittest.main()
