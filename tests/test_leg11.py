"""Unit tests for Leg 11: structural 2D retrieval, 1-hop xrefs, lazy PDF ingest, Tier-0 calibration."""
from __future__ import annotations

import fitz
import pytest

from qleric import parse, query
from qleric.core import _span_confidence
from qleric.documents import Document, Page, Table, TextBlock
from qleric.ir import to_ir
from qleric.primitives.period import term_end
from qleric.retrieval.context import _targeted_context
from qleric.retrieval.structural import (
    build_section_units,
    format_stitched_tables,
    resolve_cross_refs,
)
from qleric.span.scoring import score
from qleric.tables.stitch import stitch_tables


def _make_pdf(pages_specs) -> bytes:
    """Build an in-memory multi-page PDF with PyMuPDF for lazy/eager parity tests."""
    doc = fitz.open()
    for items in pages_specs:
        page = doc.new_page(width=612, height=792)
        for kind, args, kwargs in items:
            if kind == "text":
                page.insert_text(*args, **kwargs)
            elif kind == "line":
                page.draw_line(*args, **kwargs)
            elif kind == "rect":
                page.draw_rect(*args, **kwargs)
    return doc.tobytes()


class TestStructuralRetrieval:
    def test_section_chunking_and_xref_budget_dedup(self) -> None:
        p1 = Page(
            number=1,
            text="1. Services and Fees\nThe Client pays fees as set forth in Section 2.1 and Exhibit A.",
            blocks=(
                TextBlock("1. Services and Fees", (50, 50, 300, 68), font_size=14.0, bold=True, line_no=0),
                TextBlock(
                    "The Client pays fees as set forth in Section 2.1 and Exhibit A.",
                    (50, 76, 540, 92),
                    font_size=10.5,
                    bold=False,
                    line_no=1,
                ),
            ),
        )
        p2 = Page(
            number=2,
            text=(
                "2.1 Payment Schedule\nInvoices are due within 45 days net from receipt.\n"
                "Exhibit A - Pricing\nAnnual platform fee is $25,000 per year.\n"
                "Exhibit A - Duplicate\nOther exhibit that makes Exhibit A ambiguous."
            ),
            blocks=(
                TextBlock("2.1 Payment Schedule", (50, 50, 300, 66), font_size=13.0, bold=True, line_no=0),
                TextBlock("Invoices are due within 45 days net from receipt.", (50, 74, 520, 88), font_size=10.5, bold=False, line_no=1),
                TextBlock("Exhibit A - Pricing", (50, 120, 300, 136), font_size=13.0, bold=True, line_no=2),
                TextBlock("Annual platform fee is $25,000 per year.", (50, 144, 520, 158), font_size=10.5, bold=False, line_no=3),
                TextBlock("Exhibit A - Duplicate", (50, 200, 300, 216), font_size=13.0, bold=True, line_no=4),
                TextBlock("Other exhibit that makes Exhibit A ambiguous.", (50, 224, 520, 238), font_size=10.5, bold=False, line_no=5),
            ),
        )
        doc = Document(format="PDF", pages=[p1, p2])
        import re
        tree, units = build_section_units(doc, lambda s: s, toc_re=re.compile(r"\.{5,}"), max_chunk_chars=300)
        assert units
        selected = [u for u in units if "Section 2.1" in u[3]]
        assert len(selected) == 1
        extras = resolve_cross_refs(
            [selected[0][3]],
            tree,
            {selected[0][1].lower()},
            clean=lambda s: s,
            max_hop_chars=500,
        )
        joined = "\n".join(txt for _, txt in extras)
        assert "45 days net" in joined
        # Ambiguous duplicate Exhibit A must be skipped safely
        assert "Duplicate" not in joined
        assert sum(len(txt) for _, txt in extras) <= 500 + 20

    def test_oversized_table_header_preserving_slicing(self) -> None:
        rows = [[f"Item {i}", f"${100 + i}"] for i in range(1, 50)]
        rows[35] = ["Renewal Cap Fee", "$9,999"]
        tbl = Table(page_number=3, headers=["Item", "Amount"], rows=rows)
        doc = Document(format="PDF", pages=[Page(number=3, text="See schedule below.")], tables=[tbl])
        out = format_stitched_tables(doc, lambda s: s, {"renewal_cap": ["Renewal Cap Fee"]}, budget=450)
        assert "renewal_cap" in out
        rendered = out["renewal_cap"][0]
        assert "[Page 3 Table]" in rendered
        assert "Item | Amount" in rendered
        assert "Renewal Cap Fee | $9,999" in rendered
        assert len(rendered) <= 460

    def test_targeted_context_structural_with_xref_budget(self) -> None:
        p1 = Page(
            number=1,
            text="Section 1. Fees\nClient shall pay all fees described in Section 2.",
            blocks=(
                TextBlock("Section 1. Fees", (50, 50, 250, 66), font_size=13.0, bold=True, line_no=0),
                TextBlock("Client shall pay all fees described in Section 2.", (50, 74, 520, 88), font_size=10.5, bold=False, line_no=1),
            ),
        )
        p2 = Page(
            number=2,
            text="Section 2. Compensation Details\nBase fee is fifty thousand dollars ($50,000) annually.",
            blocks=(
                TextBlock("Section 2. Compensation Details", (50, 50, 320, 66), font_size=13.0, bold=True, line_no=0),
                TextBlock("Base fee is fifty thousand dollars ($50,000) annually.", (50, 74, 540, 88), font_size=10.5, bold=False, line_no=1),
            ),
        )
        doc = Document(format="PDF", pages=[p1, p2])
        field = {"name": "fees", "strategy": "llm", "retrieve": ["pay all fees"]}
        ctx, _ = _targeted_context(doc, [field], scorer=score, snap=True, budget=600, fair=True)
        assert "Client shall pay all fees" in ctx
        assert "$50,000" in ctx
        assert len(ctx) <= 650


class TestLazyPDFParity:
    def test_lazy_vs_eager_parity_multi_strategy_and_multicol(self) -> None:
        pdf_bytes = _make_pdf([
            [
                ("text", ((50, 60), "MASTER SERVICE AGREEMENT"), {"fontsize": 14}),
                ("text", ((50, 90), "Effective Date: March 15, 2024"), {"fontsize": 11}),
                ("text", ((50, 120), "Vendor: Acme Systems Inc."), {"fontsize": 11}),
            ],
            [
                # Two-column layout page
                ("text", ((50, 60), "Left Column Heading"), {"fontsize": 12}),
                ("text", ((50, 80), "Governing Law."), {"fontsize": 11}),
                ("text", ((50, 98), "This agreement shall be"), {"fontsize": 11}),
                ("text", ((50, 116), "governed by the laws of"), {"fontsize": 11}),
                ("text", ((50, 134), "the State of Delaware."), {"fontsize": 11}),
                ("text", ((330, 60), "Right Column Heading"), {"fontsize": 12}),
                ("text", ((330, 80), "Unrelated notice text in right column"), {"fontsize": 11}),
                ("text", ((330, 98), "addressed to Wilmington office."), {"fontsize": 11}),
                ("text", ((330, 116), "Further provisions apply here."), {"fontsize": 11}),
                ("text", ((330, 134), "All notices must be written."), {"fontsize": 11}),
            ],
            [
                ("text", ((50, 60), "3. Limitation of Liability"), {"fontsize": 12}),
                ("text", ((50, 82), "Aggregate liability shall not exceed $500,000."), {"fontsize": 11}),
                # Simple ruled table
                ("rect", (fitz.Rect(50, 120, 450, 180),), {}),
                ("line", ((250, 120), (250, 180)), {}),
                ("line", ((50, 150), (450, 150)), {}),
                ("text", ((60, 140), "Item"), {"fontsize": 10}),
                ("text", ((260, 140), "Amount"), {"fontsize": 10}),
                ("text", ((60, 170), "Setup Fee"), {"fontsize": 10}),
                ("text", ((260, 170), "$12,500"), {"fontsize": 10}),
            ],
        ])
        fields = [
            {
                "name": "vendor",
                "strategy": "kv",
                "anchors": ["Vendor"],
                "normalize": None,
            },
            {
                "name": "effective_date",
                "strategy": "local",
                "anchors": ["effective date"],
                "normalize": r"(\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4}\b)",
                "value_first": True,
            },
            {
                "name": "governing_law",
                "strategy": "local",
                "anchors": ["governing law", "governed by"],
                "normalize": r"State\s+of\s+([A-Z][a-z]+)",
                "value_first": True,
            },
            {
                "name": "fees_table",
                "strategy": "table",
                "columns": ["item", "amount"],
            },
        ]
        eager_doc = parse(pdf_bytes, "pdf", lazy=False)
        lazy_doc = parse(pdf_bytes, "pdf", lazy=True)
        res_eager = query(eager_doc, fields, pdf_bytes, deep=False)["fields"]
        res_lazy = query(lazy_doc, fields, pdf_bytes, deep=False)["fields"]
        for name in ("vendor", "effective_date", "governing_law", "fees_table"):
            for key in ("value", "verbatim", "page_number", "bbox"):
                assert res_lazy[name].get(key) == res_eager[name].get(key)

        # Fresh lazy docs materialize transparently inside stitch_tables and to_ir
        lazy_doc2 = parse(pdf_bytes, "pdf", lazy=True)
        assert stitch_tables(lazy_doc2) == stitch_tables(eager_doc)
        lazy_doc3 = parse(pdf_bytes, "pdf", lazy=True)
        assert to_ir(lazy_doc3) == to_ir(eager_doc)


class TestTier0Calibration:
    def test_span_confidence_proximity_and_length(self) -> None:
        f = {"name": "effective_date", "anchors": ["effective date", "commencement date"]}
        short_good = "The Effective Date of this Agreement is March 15, 2024."
        assert _span_confidence(short_good, f, {"value_first"}, 58.0, value="March 15, 2024") == "high"
        # Same span >320 chars must downgrade to low
        long_noisy = "Effective Date " + ("x " * 170) + "March 15, 2024."
        assert _span_confidence(long_noisy, f, {"value_first"}, 58.0, value="March 15, 2024") == "low"
        # Anchor >85 chars away from matched value inside shorter span must downgrade to low
        far_anchor = "Effective Date notice provision: " + ("word " * 15) + "signed March 15, 2024."
        assert _span_confidence(far_anchor, f, {"value_first"}, 58.0, value="March 15, 2024") == "low"

    def test_term_end_start_conf_and_sent_veto(self) -> None:
        txt = "The initial term of this Agreement shall be two (2) years."
        got_hi = term_end(txt, "March 1, 2020", return_tier=True, start_conf="high")
        assert got_hi is not None and got_hi[0] == "3/1/2022" and got_hi[2] == "high"
        got_lo = term_end(txt, "March 1, 2020", return_tier=True, start_conf="low")
        assert got_lo is not None and got_lo[0] == "3/1/2022" and got_lo[2] == "low"

        # Stated end inside sentence is independent of external start_conf
        stated_txt = "The initial term of this Agreement shall be two (2) years ending on June 30, 2022."
        got_st = term_end(stated_txt, "March 1, 2020", return_tier=True, start_conf="low")
        assert got_st is not None and got_st[0] == "6/30/2022" and got_st[2] == "high"

        # Vetoed clauses and non-term definitions must not produce false term_end hits
        vetoed = (
            'Calendar Quarter means a period of three (3) months. '
            'Consultant shall maintain insurance for a period of five (5) years thereafter. '
            'Upon the termination or expiration of the term of this Agreement for two (2) years, return data.'
        )
        assert term_end(vetoed, "March 1, 2020", return_tier=True) is None
