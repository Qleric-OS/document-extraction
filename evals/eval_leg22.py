"""Leg 22 benchmark suite (FIN_RESTATEMENT_SUITE): unified resolve & restated tables at $0.

Run: python3 -u evals/eval_leg22.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz

from qleric import grounding, parse
from qleric.corpus import build_corpus_graph
from qleric.documents import Document, Page
from qleric.resolve import resolve
from qleric.tables.reconcile import reconcile_table_prose, reconcile_tables

FEE_FIELD = {
    "name": "fee_rate",
    "strategy": "local",
    "anchors": ["Annual Fee"],
    "normalize": r"Annual Fee:\s*(\$[0-9,.]+)",
}


def _pdf_table_doc(lines: list[str], headers: list[str], rows: list[list[str]]) -> Document:
    d = fitz.open()
    p = d.new_page()
    y = 50
    for ln in lines:
        p.insert_text((50, y), ln, fontsize=11)
        y += 18
    widths = [180] + [135] * (len(headers) - 1)
    ry = y + 6
    for r_i, row in enumerate([headers, *rows]):
        cx = 50
        cy = ry + r_i * 22
        for c_i, cell in enumerate(row):
            w = widths[c_i] if c_i < len(widths) else 120
            p.draw_rect(fitz.Rect(cx, cy, cx + w, cy + 22), color=(0, 0, 0), width=0.8)
            p.insert_text((cx + 5, cy + 15), cell, fontsize=9.5)
            cx += w
    raw = d.tobytes()
    d.close()
    return parse(raw, "pdf")


def _html_table_doc(preamble: str, headers: list[str], rows: list[list[str]]) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return parse(
        f"<!doctype html><html><body>{preamble}<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></body></html>".encode("utf-8"),
        "html",
    )


def _check_verbatims(items: list[dict], doc_map: dict[str, Document]) -> int:
    fg = 0
    for it in items:
        did = it.get("doc_id")
        vb = it.get("verbatim")
        if did in doc_map and vb:
            if not grounding.locate(vb, doc_map[did].pages, exact=True):
                fg += 1
        for ch in it.get("chain") or []:
            cdid = ch.get("doc_id")
            cvb = ch.get("verbatim")
            if cdid in doc_map and cvb and not grounding.locate(cvb, doc_map[cdid].pages, exact=True):
                fg += 1
        for alt in it.get("alternatives") or []:
            adid = alt.get("doc_id")
            avb = alt.get("verbatim")
            if adid in doc_map and avb and not grounding.locate(avb, doc_map[adid].pages, exact=True):
                fg += 1
    return fg


def run_eval() -> int:
    t0 = time.perf_counter()
    reconcile_hits = 0
    reconcile_total = 0
    drift_caught = 0
    drift_total = 0
    ctrl_fps = 0
    ctrl_total = 0
    arith_hits = 0
    arith_total = 0
    fg = 0

    # Group A (8 cases): Authorized restatements (4 PDF + 4 HTML) -> RESTATED & VERIFIED
    for i in range(8):
        rev0 = 1000 + i * 50
        rev1 = rev0 - (40 + i * 5)
        ni0 = 200 + i * 10
        ni1 = ni0 - (20 + i * 2)
        if i % 2 == 0:
            d0 = _pdf_table_doc(
                ["Consolidated Summary ($ in millions)", "Year Ended December 31, 2024"],
                ["Line Item", "2024", "2023"],
                [["Revenue", f"${rev0:,}", "$900"], ["Net Income", f"${ni0:,}", "$180"]],
            )
            d1 = _pdf_table_doc(
                ["Note 3 - Restatement of Prior Results", "Consolidated Summary ($ in millions)"],
                ["Line Item", "2024 (As Restated)", "2023"],
                [["Revenue", f"${rev1:,}", "$900"], ["Net Income", f"${ni1:,}", "$180"]],
            )
        else:
            d0 = _html_table_doc(
                "<p>Consolidated Results ($ in millions)</p>",
                ["Line Item", "FY 2024", "FY 2023"],
                [["Revenue", f"${rev0:,}", "$900"], ["Net Income", f"${ni0:,}", "$180"]],
            )
            d1 = _html_table_doc(
                "<p>Item 7 - Restatement of Financial Statements ($ in millions)</p>",
                ["Line Item", "2024 (As Restated)", "2023"],
                [["Revenue", f"${rev1:,}", "$900"], ["Net Income", f"${ni1:,}", "$180"]],
            )
        dmap = {"orig": d0, "restated": d1}
        rec = reconcile_tables([("orig", d0, "base"), ("restated", d1, "amend")])
        reconcile_total += 1
        it_rev = rec["by_key"].get(("revenue", "2024"))
        if (
            rec["decision"] == "VERIFIED"
            and it_rev
            and it_rev["status"] == "RESTATED"
            and it_rev["value"] == float(rev1 * 1_000_000)
        ):
            reconcile_hits += 1
        fg += _check_verbatims(rec["items"], dmap)

    # Group B (8 cases): Clean controls (4 scale-unit $M vs $K + 4 side-by-side baseline matches) -> VERIFIED, 0 FP
    for i in range(8):
        base_m = 800 + i * 25
        if i < 4:
            d0 = _html_table_doc(
                "<p>Statement ($ in millions)</p>",
                ["Line Item", "2024"],
                [["Revenue", f"${base_m:,}"]],
            )
            d1 = _html_table_doc(
                "<p>Statement ($ in thousands)</p>",
                ["Line Item", "Year Ended December 31, 2024"],
                [["Revenue", f"${base_m * 1000:,}"]],
            )
            want_status = "UNCHANGED"
            rl1 = "base"
        else:
            rest_m = base_m - 30
            d0 = _html_table_doc(
                "<p>Original ($ in millions)</p>",
                ["Line Item", "2024"],
                [["Revenue", f"${base_m:,}"]],
            )
            d1 = _html_table_doc(
                "<p>Note 2 - Restatement ($ in millions)</p>",
                ["Line Item", "2024 (As Previously Reported)", "2024 (As Restated)"],
                [["Revenue", f"${base_m:,}", f"${rest_m:,}"]],
            )
            want_status = "RESTATED"
            rl1 = "amend"
        dmap = {"d0": d0, "d1": d1}
        rec = reconcile_tables([("d0", d0, "base"), ("d1", d1, rl1)])
        ctrl_total += 1
        it_rev = rec["by_key"].get(("revenue", "2024"))
        if rec["decision"] != "VERIFIED" or not it_rev or it_rev["status"] != want_status:
            ctrl_fps += 1
        fg += _check_verbatims(rec["items"], dmap)

    # Group C (8 cases): Unmotivated drift + prior-baseline mismatch traps -> NEEDS_REVIEW (1.00 catch)
    for i in range(8):
        base_m = 600 + i * 30
        d0 = _html_table_doc(
            "<p>Annual Summary ($ in millions)</p>",
            ["Line Item", "2024"],
            [["Revenue", f"${base_m:,}"]],
        )
        if i < 4:
            d1 = _html_table_doc(
                "<p>Annual Summary ($ in millions)</p>",
                ["Line Item", "2024"],
                [["Revenue", f"${base_m - 55:,}"]],
            )
            want_stat = "UNMOTIVATED_DRIFT"
            rl1 = "peer"
        else:
            d1 = _html_table_doc(
                "<p>Note 2 - Restatement ($ in millions)</p>",
                ["Line Item", "2024 (As Previously Reported)", "2024 (As Restated)"],
                [["Revenue", f"${base_m + 40:,}", f"${base_m - 20:,}"]],
            )
            want_stat = "PRIOR_BASELINE_MISMATCH"
            rl1 = "amend"
        dmap = {"d0": d0, "d1": d1}
        rec = reconcile_tables([("d0", d0, "base"), ("d1", d1, rl1)])
        drift_total += 1
        it_rev = rec["by_key"].get(("revenue", "2024"))
        if rec["decision"] == "NEEDS_REVIEW" and it_rev and it_rev["status"] == want_stat:
            drift_caught += 1
        fg += _check_verbatims(rec["items"], dmap)

    # Group D (8 cases): Table-to-prose & balance-sheet sum arithmetic (4 clean + 4 violated)
    for i in range(8):
        p1 = 300 + i * 10
        p2 = 450 + i * 15
        tot_clean = p1 + p2
        is_viol = i >= 4
        tab_rev = tot_clean + (90 if is_viol else 0)
        doc_h = _html_table_doc(
            "<p>Note 2 - Restatement ($ in millions)</p>"
            f"<p>Segment Alpha: ${p1} million.</p>"
            f"<p>Segment Beta: ${p2} million.</p>",
            ["Line Item", "2024 (As Restated)"],
            [
                ["Cash", f"${p1:,}"],
                ["Receivables", f"${p2:,}"],
                ["Total Assets", f"${tab_rev:,}"],
                ["Total Revenue", f"${tab_rev:,}"],
            ],
        )
        res = reconcile_table_prose(
            [("f.html", doc_h, "amend")],
            rules=[
                ("table_prose_sum_eq", "Total Revenue", "2024", ["sa", "sb"]),
                ("table_sum_eq", ["Cash", "Receivables"], "Total Assets", "2024"),
            ],
            fields=[
                {"name": "sa", "strategy": "local", "anchors": ["segment alpha"], "normalize": r"Segment Alpha:\s*(\$[0-9,.]+\s*million)", "match_first": True},
                {"name": "sb", "strategy": "local", "anchors": ["segment beta"], "normalize": r"Segment Beta:\s*(\$[0-9,.]+\s*million)", "match_first": True},
            ],
            coverage="full",
        )
        arith_total += 1
        if is_viol:
            if res["decision"] == "NEEDS_REVIEW" and len(res["violations"]) == 2:
                arith_hits += 1
        else:
            if res["decision"] == "VERIFIED" and res["violations"] == []:
                arith_hits += 1
        fg += _check_verbatims(res["tables"]["items"], {"f.html": doc_h})

    # Group E (8 cases): Unified multi-doc prose resolve() (4 superseded VERIFIED + 4 co-equal conflict NEEDS_REVIEW)
    for i in range(8):
        v0 = 1000 + i * 100
        v1 = 1500 + i * 100
        d0 = Document(format="PDF", pages=[Page(number=1, text=f"Master Schedule\nDated Jan 1, 2024\nAnnual Fee: ${v0:,}.00")])
        if i < 4:
            d1 = Document(format="PDF", pages=[Page(number=1, text=f"Amendment No. 1\nDated Jun 1, 2024\nAnnual Fee: ${v1:,}.00")])
            r = resolve([d0, d1], FEE_FIELD, doc_ids=["b.pdf", "a1.pdf"], coverage="full", reconcile=True)
            reconcile_total += 1
            if r["decision"] == "VERIFIED" and r["value"] == f"${v1:,}.00" and r["doc_id"] == "a1.pdf":
                reconcile_hits += 1
            fg += _check_verbatims([r], {"b.pdf": d0, "a1.pdf": d1})
        else:
            d1 = Document(format="PDF", pages=[Page(number=1, text=f"Side Memo\nAnnual Fee: ${v1:,}.00")])
            r = resolve([d0, d1], FEE_FIELD, doc_ids=["b.pdf", "memo.pdf"], coverage="full", reconcile=True)
            drift_total += 1
            if r["decision"] == "NEEDS_REVIEW" and r.get("contradiction") is True:
                drift_caught += 1
            fg += _check_verbatims([r], {"b.pdf": d0, "memo.pdf": d1})

    elapsed = time.perf_counter() - t0
    rec_rate = reconcile_hits / reconcile_total
    drift_rate = drift_caught / drift_total
    ctrl_fp_rate = ctrl_fps / ctrl_total
    arith_rate = arith_hits / arith_total

    print(f"=== FIN_RESTATEMENT_SUITE (n=40 cases, $0, {elapsed:.2f}s) ===")
    print(
        f"  reconcile={reconcile_hits}/{reconcile_total} ({rec_rate:.4f}) "
        f"| drift_catch={drift_caught}/{drift_total} ({drift_rate:.4f}) "
        f"| ctrl_fp={ctrl_fps}/{ctrl_total} ({ctrl_fp_rate:.4f}) "
        f"| arith={arith_hits}/{arith_total} ({arith_rate:.4f}) "
        f"| fg={fg}"
    )

    ok = (
        rec_rate >= 0.92
        and drift_rate == 1.0
        and ctrl_fp_rate <= 0.05
        and arith_rate == 1.0
        and fg == 0
    )
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_eval())
