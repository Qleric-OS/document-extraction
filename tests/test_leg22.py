"""Hermetic $0 tests for Phase 7 Leg 22: unified resolve() + restated table reconciliation."""
from __future__ import annotations

import fitz

from qleric import (
    build_corpus_graph,
    grounding,
    parse,
    reconcile_table_prose,
    reconcile_tables,
)
from qleric.documents import Document, Page
from qleric.resolve import resolve


def _doc(pages_text: list[str], fmt: str = "PDF") -> Document:
    return Document(
        format=fmt,
        pages=[Page(number=i + 1, text=t) for i, t in enumerate(pages_text)],
    )


def _pdf_with_table(
    preamble_lines: list[str],
    headers: list[str],
    rows: list[list[str]],
    *,
    col_widths: list[int] | None = None,
) -> Document:
    d = fitz.open()
    p = d.new_page()
    y = 50
    for ln in preamble_lines:
        p.insert_text((50, y), ln, fontsize=11)
        y += 18
    widths = col_widths or [170] + [130] * (len(headers) - 1)
    row_h = 22
    all_rows = [headers, *rows]
    ry = y + 8
    for r_i, row in enumerate(all_rows):
        cx = 50
        cy = ry + r_i * row_h
        for c_i, cell in enumerate(row):
            w = widths[c_i] if c_i < len(widths) else 120
            p.draw_rect(fitz.Rect(cx, cy, cx + w, cy + row_h), color=(0, 0, 0), width=0.8)
            p.insert_text((cx + 5, cy + 15), cell, fontsize=9.5)
            cx += w
    raw = d.tobytes()
    d.close()
    return parse(raw, "pdf")


def _html_with_table(preamble: str, headers: list[str], rows: list[list[str]]) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = (
        "<!doctype html><html><body>"
        f"{preamble}"
        f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"
        "</body></html>"
    )
    return parse(html.encode("utf-8"), "html")


FEE_FIELD = {
    "name": "monthly_fee",
    "strategy": "local",
    "anchors": ["Monthly Fee"],
    "normalize": r"Monthly Fee:\s*(\$[0-9,.]+)",
}

CAP_PROSE_FIELD = {
    "name": "cap_limit",
    "strategy": "local",
    "anchors": ["Credit Facility Cap", "Total Revenue Note"],
    "normalize": r"(\$[0-9,.]+(?:\s*(?:million|billion|thousand))?)",
}


class TestUnifiedResolve:
    def test_base_and_amendment_full_coverage_verified(self):
        base = _doc([
            "Master Service Instrument\nDated January 10, 2024\n"
            "1. Pricing\nMonthly Fee: $1,200.00\n",
        ])
        amd = _doc([
            "FIRST AMENDMENT\nDated June 15, 2024\n"
            "1. Pricing\nMonthly Fee: $1,450.00\n",
        ])
        res = resolve(
            [base, amd],
            FEE_FIELD,
            doc_ids=["msa.pdf", "amd1.pdf"],
            coverage="full",
            reconcile=True,
        )
        assert res["grounded"] is True
        assert res["value"] == "$1,450.00"
        assert res["decision"] == "VERIFIED"
        assert res["doc_id"] == "amd1.pdf"
        assert res["role"] == "amend"
        assert res["order_index"] == 1
        assert res["page_number"] == 1
        assert res["superseded"] == ["$1,200.00"]
        assert res["coverage"]["all_complete"] is True
        assert len(res["chain"]) == 2
        assert [c["doc_id"] for c in res["chain"]] == ["msa.pdf", "amd1.pdf"]

    def test_coequal_peer_conflict_abstains_needs_review(self):
        doc_a = _doc(["Notice Letter A\nMonthly Fee: $1,200.00"])
        doc_b = _doc(["Notice Letter B\nMonthly Fee: $1,500.00"])
        res = resolve(
            [doc_a, doc_b],
            FEE_FIELD,
            doc_ids=["letter_a.pdf", "letter_b.pdf"],
            coverage="full",
            reconcile=True,
        )
        assert res["grounded"] is False
        assert res["value"] is None
        assert res["contradiction"] is True
        assert res["decision"] == "NEEDS_REVIEW"
        assert len(res["alternatives"]) == 2
        assert {a["doc_id"] for a in res["alternatives"]} == {"letter_a.pdf", "letter_b.pdf"}

    def test_corpus_graph_attachment_fallback_and_incomplete_abstain_guard(self):
        base = _doc(["1. Fees\nMonthly rate is stated on Schedule B."])
        sched = _doc(["SCHEDULE B\nMonthly Fee: $2,100.00"])
        cg = build_corpus_graph({"base.pdf": base, "sched_b.pdf": sched})

        res = resolve(
            [base],
            FEE_FIELD,
            doc_ids=["base.pdf"],
            coverage="full",
            reconcile=True,
            corpus_graph=cg,
        )
        assert res["grounded"] is True
        assert res["value"] == "$2,100.00"
        assert res["doc_id"] == "sched_b.pdf"
        assert res["role"] == "attachment"
        assert res["decision"] == "VERIFIED"

        # Sparse page OR unresolved CORPUS_EXTERNAL_GAP must NEVER return ABSTAIN_CERTIFIED
        base_missing = _doc(
            ["1. Missing Exhibit\nDetails are attached in Exhibit Z.", ""],
        )
        base_missing_pages = Document(
            format="PDF",
            pages=[Page(number=1, text="1. Missing Exhibit\nDetails appear in Exhibit Z.", sparse=True)],
        )
        cg_miss = build_corpus_graph({"m.pdf": base_missing_pages})
        res_miss = resolve(
            [base_missing_pages],
            FEE_FIELD,
            doc_ids=["m.pdf"],
            coverage="full",
            reconcile=True,
            corpus_graph=cg_miss,
        )
        assert res_miss["decision"] == "NEEDS_REVIEW"

        # Clean absence across full non-sparse docs with zero gaps -> ABSTAIN_CERTIFIED
        clean_base = _doc(["1. Scope\nGeneral operational delivery terms only."])
        res_abs = resolve(
            [clean_base],
            FEE_FIELD,
            doc_ids=["clean.pdf"],
            coverage="full",
            reconcile=True,
        )
        assert res_abs["decision"] == "ABSTAIN_CERTIFIED"


class TestRestatedTablesReconciliation:
    def test_restated_pdf_and_html_and_scale_normalization(self):
        orig_pdf = _pdf_with_table(
            ["Consolidated Income Summary ($ in millions)", "Year Ended December 31, 2024"],
            ["Line Item", "2024", "2023"],
            [
                ["Total Revenue", "$1,250", "$1,100"],
                ["Operating Income", "$300", "$250"],
            ],
        )
        restated_pdf = _pdf_with_table(
            [
                "Note 2 - Restatement of Previously Issued Financial Statements",
                "Consolidated Income Summary ($ in millions)",
            ],
            ["Line Item", "2024 (As Restated)", "2023"],
            [
                ["Total Revenue", "$1,180", "$1,100"],
                ["Operating Income", "$230", "$250"],
            ],
        )
        rec = reconcile_tables([("orig.pdf", orig_pdf, "base"), ("amend.pdf", restated_pdf, "amend")])
        assert rec["decision"] == "VERIFIED"
        assert rec["drift_count"] == 0
        assert rec["baseline_mismatch_count"] == 0
        assert rec["restated_count"] >= 2

        rev = rec["by_key"][("total revenue", "2024")]
        assert rev["status"] == "RESTATED"
        assert rev["decision"] == "VERIFIED"
        assert rev["value"] == 1_180_000_000.0
        assert rev["superseded"] == [1_250_000_000.0]
        assert rev["doc_id"] == "amend.pdf"
        assert rev["bbox"]  # real PyMuPDF bbox captured
        assert grounding.locate(rev["verbatim"], restated_pdf.pages, exact=True)

        # Unchanged line across millions vs thousands scale units -> UNCHANGED (0 FP drift!)
        html_m = _html_with_table(
            "<p>Results ($ in millions)</p>",
            ["Line Item", "FY 2024"],
            [["Total Revenue", "$1,250"]],
        )
        html_k = _html_with_table(
            "<p>Results ($ in thousands)</p>",
            ["Line Item", "Year Ended December 31, 2024"],
            [["Total Revenue", "$1,250,000"]],
        )
        rec_scale = reconcile_tables([("m.html", html_m), ("k.html", html_k)])
        assert rec_scale["decision"] == "VERIFIED"
        assert rec_scale["unchanged_count"] == 1
        assert rec_scale["restated_count"] == 0
        assert rec_scale["drift_count"] == 0

    def test_unmotivated_drift_and_prior_baseline_mismatch_flagged(self):
        f1 = _html_with_table(
            "<p>Annual Statements ($ in millions)</p>",
            ["Line Item", "2024"],
            [["Total Revenue", "$900"]],
        )
        f2_drift = _html_with_table(
            "<p>Annual Statements ($ in millions)</p>",
            ["Line Item", "2024"],
            [["Total Revenue", "$840"]],
        )
        rec_drift = reconcile_tables([("f1.html", f1, "base"), ("f2.html", f2_drift, "peer")])
        assert rec_drift["decision"] == "NEEDS_REVIEW"
        assert rec_drift["drift_count"] == 1
        it = rec_drift["by_key"][("total revenue", "2024")]
        assert it["status"] == "UNMOTIVATED_DRIFT"
        assert it["decision"] == "NEEDS_REVIEW"
        assert it["value"] is None and it["grounded"] is False
        assert len(it["alternatives"]) == 2
        assert grounding.locate(it["alternatives"][0]["verbatim"], f1.pages, exact=True)
        assert grounding.locate(it["alternatives"][1]["verbatim"], f2_drift.pages, exact=True)

        # Default role when no explicit roles passed must also fail closed on unmotivated drift
        rec_default_drift = reconcile_tables([f1, f2_drift])
        assert rec_default_drift["decision"] == "NEEDS_REVIEW"
        assert rec_default_drift["by_key"][("total revenue", "2024")]["status"] == "UNMOTIVATED_DRIFT"

        # Side-by-side As Previously Reported disagrees with prior filing -> PRIOR_BASELINE_MISMATCH
        f2_bad_base = _html_with_table(
            "<p>Note 2 - Restatement ($ in millions)</p>",
            ["Line Item", "2024 (As Previously Reported)", "2024 (As Restated)"],
            [["Total Revenue", "$950", "$840"]],
        )
        rec_mm = reconcile_tables([("f1.html", f1, "base"), ("f2.html", f2_bad_base, "amend")])
        assert rec_mm["decision"] == "NEEDS_REVIEW"
        assert rec_mm["baseline_mismatch_count"] == 1
        assert rec_mm["by_key"][("total revenue", "2024")]["status"] == "PRIOR_BASELINE_MISMATCH"

    def test_table_to_prose_and_balance_sheet_arithmetic(self):
        bs_html = _html_with_table(
            "<p>Note 2 - Restatement Consolidated Balance Sheet ($ in millions)</p>"
            "<p>Footnote 4 Total Revenue Note: $1.25 billion aggregate recognized across segments.</p>"
            "<p>Credit Facility Cap: $600 million authorized limit.</p>",
            ["Line Item", "2024 (As Restated)"],
            [
                ["Cash and Equivalents", "$400"],
                ["Accounts Receivable", "$850"],
                ["Total Current Assets", "$1,250"],
                ["Total Revenue", "$1,250"],
                ["Revolving Debt Drawn", "$500"],
            ],
        )
        ok_out = reconcile_table_prose(
            [("filing.html", bs_html, "amend")],
            rules=[
                ("table_prose_eq", "Total Revenue", "2024", "cap_limit_rev"),
                ("table_prose_le", "Revolving Debt Drawn", "2024", "cap_limit_debt"),
                ("table_sum_eq", ["Cash and Equivalents", "Accounts Receivable"], "Total Current Assets", "2024"),
            ],
            fields=[
                {"name": "cap_limit_rev", "strategy": "local", "anchors": ["total revenue note"], "normalize": r"Total Revenue Note:\s*(\$[0-9,.]+\s*(?:million|billion))", "match_first": True},
                {"name": "cap_limit_debt", "strategy": "local", "anchors": ["credit facility cap"], "normalize": r"Credit Facility Cap:\s*(\$[0-9,.]+\s*(?:million|billion))", "match_first": True},
            ],
            coverage="full",
        )
        assert ok_out["decision"] == "VERIFIED"
        assert ok_out["violations"] == []

        # Introduce arithmetic mismatch between footnote breakdown parts & restated table line
        bad_bs = _html_with_table(
            "<p>Note 2 - Restatement Consolidated Balance Sheet ($ in millions)</p>"
            "<p>Footnote Segment A: $400 million.</p>"
            "<p>Footnote Segment B: $700 million.</p>",
            ["Line Item", "2024 (As Restated)"],
            [["Total Revenue", "$1,250"]],
        )
        bad_out = reconcile_table_prose(
            [("bad.html", bad_bs, "amend")],
            rules=[("table_prose_sum_eq", "Total Revenue", "2024", ["seg_a", "seg_b"])],
            fields=[
                {"name": "seg_a", "strategy": "local", "anchors": ["footnote segment a"], "normalize": r"Footnote Segment A:\s*(\$[0-9,.]+\s*million)", "match_first": True},
                {"name": "seg_b", "strategy": "local", "anchors": ["footnote segment b"], "normalize": r"Footnote Segment B:\s*(\$[0-9,.]+\s*million)", "match_first": True},
            ],
        )
        assert bad_out["decision"] == "NEEDS_REVIEW"
        assert len(bad_out["violations"]) == 1
