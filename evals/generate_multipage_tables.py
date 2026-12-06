"""Deterministic born-digital benchmark generator for Leg 10 (`samples/multipage_tables/`).

Creates:
  - 36 multi-page stitching PDFs (24 positive continuations across 6 topologies,
    12 negative barrier pairs across 4 barrier classes)
  - 50 complex financial hierarchy / compound / scale-unit / footnote PDFs
  - manifest.jsonl with complete exact ground truth for scoring at $0.

Usage:
  python3 evals/generate_multipage_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path
import random

import fitz

OUT_DIR = Path("samples/multipage_tables")


def _draw_ruled(
    page,
    *,
    y0: float,
    col_widths: list[float],
    rows: list[list[str]],
    x0: float = 48.0,
    row_h: float = 19.0,
    bold_rows: set[int] | None = None,
    indents: dict[int, float] | None = None,
    spans: list[tuple[int, int, int, str]] | None = None,
    superscripts: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> float:
    """Draw a ruled grid supporting horizontal spanning headers and cell superscripts."""
    bold_rows = bold_rows or set()
    indents = indents or {}
    spans = spans or []
    superscripts = superscripts or {}
    ncol = len(col_widths)
    xs = [x0]
    for w in col_widths:
        xs.append(xs[-1] + w)

    span_map: dict[tuple[int, int], tuple[int, str]] = {}
    covered: set[tuple[int, int]] = set()
    for r, c0, c1, txt in spans:
        span_map[(r, c0)] = (c1, txt)
        for c in range(c0 + 1, c1 + 1):
            covered.add((r, c))

    sh = page.new_shape()
    cur_y = y0
    for ri in range(len(rows)):
        for j in range(ncol):
            if (ri, j) in covered:
                continue
            if (ri, j) in span_map:
                c1, _ = span_map[(ri, j)]
                sh.draw_rect(fitz.Rect(xs[j], cur_y, xs[c1 + 1], cur_y + row_h))
            else:
                sh.draw_rect(fitz.Rect(xs[j], cur_y, xs[j + 1], cur_y + row_h))
        cur_y += row_h
    sh.finish(width=0.6)
    sh.commit()

    cur_y = y0
    for ri, row in enumerate(rows):
        font = "hebo" if ri in bold_rows else "helv"
        for j, cell in enumerate(row):
            if (ri, j) in covered:
                continue
            if (ri, j) in span_map:
                c1, stxt = span_map[(ri, j)]
                box_w = xs[c1 + 1] - xs[j]
                tw = fitz.get_text_length(stxt, fontname=font, fontsize=8.5)
                tx = xs[j] + max(4.0, (box_w - tw) / 2.0)
                page.insert_text((tx, cur_y + 13.0), stxt, fontsize=8.5, fontname=font)
            elif (ri, j) in superscripts:
                main_t, sup_t = superscripts[(ri, j)]
                tx = xs[j] + 4.0 + (indents.get(ri, 0.0) if j == 0 else 0.0)
                page.insert_text((tx, cur_y + 13.0), main_t, fontsize=8.5, fontname=font)
                mw = fitz.get_text_length(main_t, fontname=font, fontsize=8.5)
                page.insert_text((tx + mw + 1.5, cur_y + 8.5), sup_t, fontsize=5.2, fontname="helv")
            elif cell:
                tx = xs[j] + 4.0 + (indents.get(ri, 0.0) if j == 0 else 0.0)
                page.insert_text((tx, cur_y + 13.0), cell, fontsize=8.5, fontname=font)
        cur_y += row_h
    return cur_y


def _add_running_furniture(page, page_num: int, total_pages: int) -> None:
    page.insert_text((48, 22), "ACME HOLDINGS INC. — FINANCIAL SCHEDULES", fontsize=7.5)
    page.insert_text((260, 772), f"Page {page_num} of {total_pages}", fontsize=7.5)


def _gen_stitching_cases(out_dir: Path) -> list[dict]:
    records: list[dict] = []
    cols = [230.0, 90.0, 90.0, 90.0]

    # 24 Positive continuations: 6 topologies x 4 seeds
    pos_topos = [
        "repeat_single",
        "repeat_multi",
        "continued_caption",
        "headerless",
        "midrow_wrap",
        "three_page_chain",
    ]
    for topo in pos_topos:
        for seed in range(4):
            cid = f"stitch_pos_{topo}_{seed}"
            pdf_path = out_dir / f"{cid}.pdf"
            doc = fitz.open()
            hdr = ["Line Item", f"FY{2022+seed}", f"FY{2023+seed}", f"FY{2024+seed}"]
            if topo == "repeat_single":
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 2)
                p1.insert_text((48, 60), f"Schedule {seed+1}: Segment Summary", fontsize=11, fontname="hebo")
                _draw_ruled(p1, y0=80, col_widths=cols, rows=[
                    hdr,
                    ["North America Revenue", f"${100+seed}0", f"${110+seed}0", f"${120+seed}0"],
                    ["EMEA Revenue", f"${45+seed}0", f"${48+seed}0", f"${52+seed}0"],
                ], bold_rows={0})
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 2)
                _draw_ruled(p2, y0=55, col_widths=cols, rows=[
                    hdr,
                    ["APAC Revenue", f"${30+seed}0", f"${34+seed}0", f"${39+seed}0"],
                    ["Total Segment Revenue", f"${175+3*seed}0", f"${192+3*seed}0", f"${211+3*seed}0"],
                ], bold_rows={0, 2})
                exp_rows = 4
                exp_groups = [[1, 2]]
                exp_labels = ["North America Revenue", "EMEA Revenue", "APAC Revenue", "Total Segment Revenue"]
            elif topo == "repeat_multi":
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 2)
                p1.insert_text((48, 60), f"Note {seed+2} — Lease Commitments", fontsize=11, fontname="hebo")
                _draw_ruled(p1, y0=80, col_widths=cols, rows=[
                    ["Commitment", "FY 2024", "FY 2024", "FY 2024"],
                    ["Category", "Operating", "Finance", "Total"],
                    ["Within 1 year", "$120", "$40", "$160"],
                    ["Years 2 to 3", "$210", "$70", "$280"],
                ], bold_rows={0, 1}, spans=[(0, 1, 3, "FY 2024")])
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 2)
                _draw_ruled(p2, y0=55, col_widths=cols, rows=[
                    ["Commitment", "FY 2024", "FY 2024", "FY 2024"],
                    ["Category", "Operating", "Finance", "Total"],
                    ["Years 4 to 5", "$140", "$50", "$190"],
                    ["Thereafter", "$95", "$25", "$120"],
                ], bold_rows={0, 1}, spans=[(0, 1, 3, "FY 2024")])
                exp_rows = 4
                exp_groups = [[1, 2]]
                exp_labels = ["Within 1 year", "Years 2 to 3", "Years 4 to 5", "Thereafter"]
            elif topo == "continued_caption":
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 2)
                y1 = _draw_ruled(p1, y0=80, col_widths=cols, rows=[
                    hdr,
                    ["Cash & Equivalents", f"${200+seed}", f"${210+seed}", f"${230+seed}"],
                    ["Short-Term Investments", "$85", "$90", "$95"],
                ], bold_rows={0})
                p1.insert_text((48, y1 + 14), "(1) Held in money-market funds.", fontsize=7.5)
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 2)
                p2.insert_text((48, 48), f"Table {seed+1} (continued)", fontsize=10, fontname="hebo")
                _draw_ruled(p2, y0=64, col_widths=cols, rows=[
                    hdr,
                    ["Accounts Receivable", "$145", "$155", "$168"],
                    ["Total Liquid Assets", f"${430+seed}", f"${455+seed}", f"${493+seed}"],
                ], bold_rows={0, 2})
                exp_rows = 4
                exp_groups = [[1, 2]]
                exp_labels = ["Cash & Equivalents", "Short-Term Investments", "Accounts Receivable", "Total Liquid Assets"]
            elif topo == "headerless":
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 2)
                _draw_ruled(p1, y0=650, col_widths=cols, rows=[
                    hdr,
                    ["Senior Credit Facility", f"${500+seed}", f"${480+seed}", f"${450+seed}"],
                    ["Equipment Notes", "$110", "$105", "$98"],
                ], bold_rows={0})
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 2)
                _draw_ruled(p2, y0=55, col_widths=cols, rows=[
                    ["Commercial Paper", "$75", "$80", "$85"],
                    ["Total Debt Principal", f"${685+seed}", f"${665+seed}", f"${633+seed}"],
                ], bold_rows={1})
                exp_rows = 4
                exp_groups = [[1, 2]]
                exp_labels = ["Senior Credit Facility", "Equipment Notes", "Commercial Paper", "Total Debt Principal"]
            elif topo == "midrow_wrap":
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 2)
                _draw_ruled(p1, y0=640, col_widths=cols, rows=[
                    hdr,
                    ["Operating Lease Liabilities", f"${80+seed}", f"${85+seed}", f"${90+seed}"],
                    ["General and administrative", "$120", "$125", "$130"],
                ], bold_rows={0})
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 2)
                _draw_ruled(p2, y0=55, col_widths=cols, rows=[
                    ["shared support costs", "", "", ""],
                    ["Research and Development", "$190", "$205", "$220"],
                ])
                exp_rows = 3
                exp_groups = [[1, 2]]
                exp_labels = [
                    "Operating Lease Liabilities",
                    "General and administrative shared support costs",
                    "Research and Development",
                ]
            else:  # three_page_chain
                p1 = doc.new_page()
                _add_running_furniture(p1, 1, 3)
                _draw_ruled(p1, y0=80, col_widths=cols, rows=[
                    hdr,
                    [f"Facility A-{seed}", "$100", "$110", "$120"],
                    [f"Facility B-{seed}", "$90", "$95", "$100"],
                ], bold_rows={0})
                p2 = doc.new_page()
                _add_running_furniture(p2, 2, 3)
                _draw_ruled(p2, y0=55, col_widths=cols, rows=[
                    hdr,
                    [f"Facility C-{seed}", "$70", "$75", "$80"],
                ], bold_rows={0})
                p3 = doc.new_page()
                _add_running_furniture(p3, 3, 3)
                _draw_ruled(p3, y0=55, col_widths=cols, rows=[
                    hdr,
                    [f"Total Facilities-{seed}", "$260", "$280", "$300"],
                ], bold_rows={0, 1})
                exp_rows = 4
                exp_groups = [[1, 2, 3]]
                exp_labels = [f"Facility A-{seed}", f"Facility B-{seed}", f"Facility C-{seed}", f"Total Facilities-{seed}"]

            doc.save(str(pdf_path))
            doc.close()
            records.append({
                "id": cid,
                "kind": "stitch",
                "positive": True,
                "topology": topo,
                "pdf": str(pdf_path),
                "expected_stitched_count": 1,
                "expected_page_groups": exp_groups,
                "expected_row_count": exp_rows,
                "expected_labels": exp_labels,
                "header_sentinel": hdr[0],
            })

    # 12 Negative Barrier Pairs: 4 barrier classes x 3 seeds
    neg_barriers = ["section_heading", "prose_sentences", "column_divergence", "distinct_headers"]
    for barrier in neg_barriers:
        for seed in range(3):
            cid = f"stitch_neg_{barrier}_{seed}"
            pdf_path = out_dir / f"{cid}.pdf"
            doc = fitz.open()
            hdr1 = ["Asset Class", f"FY{2022+seed}", f"FY{2023+seed}", f"FY{2024+seed}"]
            p1 = doc.new_page()
            _add_running_furniture(p1, 1, 2)
            y1 = _draw_ruled(p1, y0=100, col_widths=cols, rows=[
                hdr1,
                ["Cash", "$100", "$110", "$120"],
                ["Receivables", "$60", "$65", "$70"],
            ], bold_rows={0})
            if barrier == "section_heading":
                p1.insert_text((48, y1 + 42), f"{seed+2}. Deferred Tax Liabilities", fontsize=12, fontname="hebo")
            elif barrier == "prose_sentences":
                p1.insert_text((48, y1 + 32), "The asset breakdown above summarizes domestic liquidity reserves held at quarter close.", fontsize=9.5)
                p1.insert_text((48, y1 + 48), "In contrast, the table on the following page sets forth unrelated international lease obligations.", fontsize=9.5)

            p2 = doc.new_page()
            _add_running_furniture(p2, 2, 2)

            if barrier in ("section_heading", "prose_sentences"):
                rows2 = (
                    [hdr1, ["Federal Deferred Tax", "$40", "$42", "$45"]]
                    if barrier == "section_heading"
                    else [hdr1, ["International Leases", "$55", "$60", "$62"]]
                )
                _draw_ruled(p2, y0=75, col_widths=cols, rows=rows2, bold_rows={0})
            elif barrier == "column_divergence":
                _draw_ruled(p2, y0=75, col_widths=[180.0, 140.0], rows=[
                    ["Jurisdiction", "Tax Rate"],
                    ["United States", "21.0%"],
                    ["United Kingdom", "25.0%"],
                ], bold_rows={0})
            else:  # distinct_headers
                _draw_ruled(p2, y0=75, col_widths=cols, rows=[
                    ["Subsidiary", "Country", "Employees", "Ownership"],
                    ["Acme UK Ltd", "UK", "450", "100%"],
                    ["Acme GmbH", "Germany", "310", "100%"],
                ], bold_rows={0})

            doc.save(str(pdf_path))
            doc.close()
            records.append({
                "id": cid,
                "kind": "stitch",
                "positive": False,
                "topology": barrier,
                "pdf": str(pdf_path),
                "expected_stitched_count": 2,
                "expected_page_groups": [[1], [2]],
                "header_sentinel": hdr1[0],
            })

    return records


def _gen_hierarchy_cases(out_dir: Path, n: int = 50) -> list[dict]:
    rng = random.Random(20261205)
    records: list[dict] = []
    unit_specs = [
        ("($ in millions)", "$", "millions", 1_000_000),
        ("(in thousands, except per share data)", None, "thousands", 1_000),
        ("Amounts in EUR millions", "EUR", "millions", 1_000_000),
        ("(USD thousands)", "USD", "thousands", 1_000),
        ("($ in billions)", "$", "billions", 1_000_000_000),
        ("(% of revenue)", "%", "%", 0.01),
    ]
    cols = [245.0, 90.0, 90.0, 90.0]

    for idx in range(n):
        cid = f"hier_{idx:02d}"
        pdf_path = out_dir / f"{cid}.pdf"
        doc = fitz.open()
        page = doc.new_page(height=880)

        # Unit caption vs negative control (10 cases have NO unit caption, only inline "$5 million" prose)
        is_neg_unit = (idx % 5 == 4)
        u_raw, u_cur, u_unit, u_mult = unit_specs[idx % len(unit_specs)]
        if is_neg_unit:
            page.insert_text((48, 42), "Management invested $5 million in core facilities during the fiscal year.", fontsize=9.5)
            exp_unit = None
        else:
            if idx % 2 == 0:
                page.insert_text((48, 46), f"Financial Summary Schedule {u_raw}", fontsize=10, fontname="hebo")
            else:
                page.insert_text((48, 46), u_raw, fontsize=9.5, fontname="helv")
            exp_unit = {"raw": u_raw, "currency": u_cur, "unit": u_unit, "multiplier": u_mult}

        yr = 2022 + (idx % 3)
        sub_a_label = f"Operating Assets {idx}"
        sub_b_label = f"Current Portion {idx}"
        leaf_1 = f"Cash and equivalents"
        leaf_2 = f"Marketable securities"
        wrap_a = f"Accounts receivable and"
        wrap_b = f"unbilled customer balances"
        sub_a_tot = f"Total {sub_a_label}"
        adj_row = f"Valuation adjustments"
        neg_row = f"Unrealized FX loss"

        # Alternate between 2-level column header with span vs 1-level header
        use_multi_hdr = (idx % 2 == 0)
        is_compound_panel = (idx % 3 == 0)
        is_compound_band = (idx % 3 == 1)

        rows: list[list[str]] = []
        spans: list[tuple[int, int, int, str]] = []
        bold_rows: set[int] = set()
        indents: dict[int, float] = {}
        superscripts: dict[tuple[int, int], tuple[str, str]] = {}

        if use_multi_hdr:
            rows.append(["Account Description", f"Fiscal {yr}", f"Fiscal {yr}", f"Fiscal {yr}"])
            rows.append(["", "Q1", "Q2", "Full Year"])
            spans.append((0, 1, 3, f"Fiscal {yr}"))
            bold_rows.update({0, 1})
            exp_col_paths = [
                ["Account Description"],
                [f"Fiscal {yr}", "Q1"],
                [f"Fiscal {yr}", "Q2"],
                [f"Fiscal {yr}", "Full Year"],
            ]
        else:
            rows.append(["Account Description", f"{yr} Actual", f"{yr} Plan", "Variance"])
            bold_rows.add(0)
            exp_col_paths = [
                ["Account Description"],
                [f"{yr} Actual"],
                [f"{yr} Plan"],
                ["Variance"],
            ]

        r_sec_a = len(rows)
        rows.append([sub_a_label, "", "", ""])
        bold_rows.add(r_sec_a)
        indents[r_sec_a] = 0.0

        r_sub_b = len(rows)
        rows.append([sub_b_label, f"${100+idx}", f"${110+idx}", f"${210+2*idx}"])
        indents[r_sub_b] = 11.0

        r_leaf1 = len(rows)
        rows.append([leaf_1, "$60", "$65", "$125"])
        indents[r_leaf1] = 22.0

        r_leaf2 = len(rows)
        rows.append([leaf_2, "$40", "$45", "$85"])
        indents[r_leaf2] = 22.0

        r_wrap1 = len(rows)
        rows.append([wrap_a, "$25", "$30", "$55"])
        indents[r_wrap1] = 11.0
        r_wrap2 = len(rows)
        rows.append([wrap_b, "", "", ""])
        indents[r_wrap2] = 11.0

        r_tot = len(rows)
        rows.append([sub_a_tot, f"${125+idx}", f"${140+idx}", f"${265+2*idx}"])
        bold_rows.add(r_tot)
        indents[r_tot] = 0.0

        # Accounting negative traps & footnotes
        r_adj = len(rows)
        rows.append([adj_row, "(1,250)", "(42.0)", "(3.5%)"])
        indents[r_adj] = 0.0

        r_neg = len(rows)
        rows.append([neg_row, "$(500)", "(12)", "(1)"])
        indents[r_neg] = 0.0

        # Footnote anchors attached to two real cells
        use_sup_mode = (idx % 2 == 0)
        if use_sup_mode:
            superscripts[(r_leaf1, 0)] = (leaf_1, "1")
            superscripts[(r_sub_b, 1)] = (f"${100+idx}", "(a)")
        else:
            rows[r_leaf1][0] = f"{leaf_1} (1)"
            rows[r_sub_b][1] = f"${100+idx} [a]"

        exp_row_parents: dict[str, list[str]] = {
            sub_a_label: [sub_a_label],
            sub_b_label: [sub_a_label, sub_b_label],
            leaf_1: [sub_a_label, sub_b_label, leaf_1],
            leaf_2: [sub_a_label, sub_b_label, leaf_2],
            f"{wrap_a} {wrap_b}": [sub_a_label, f"{wrap_a} {wrap_b}"],
            sub_a_tot: [sub_a_tot],
            adj_row: [adj_row],
            neg_row: [neg_row],
        }

        # Compound subtable B
        exp_subtable_count = 1
        panel_child = f"Senior Notes {idx}"
        if is_compound_panel:
            exp_subtable_count = 2
            r_pan = len(rows)
            rows.append(["Panel B: Capitalization", "", "", ""])
            bold_rows.add(r_pan)
            indents[r_pan] = 0.0
            r_pc = len(rows)
            rows.append([panel_child, "$300", "$320", "$620"])
            indents[r_pc] = 11.0
            exp_row_parents[panel_child] = [panel_child]
        elif is_compound_band:
            exp_subtable_count = 2
            r_bh = len(rows)
            rows.append(["Geographic Region", "2024 Mix", "2023 Mix", "Delta"])
            bold_rows.add(r_bh)
            r_pc = len(rows)
            rows.append([panel_child, "54%", "51%", "+3%"])
            indents[r_pc] = 0.0
            exp_row_parents[panel_child] = [panel_child]

        y_end = _draw_ruled(
            page,
            y0=62,
            col_widths=cols,
            rows=rows,
            bold_rows=bold_rows,
            indents=indents,
            spans=spans,
            superscripts=superscripts,
        )

        # Footnote definitions below table (including 1 orphan decoy footnote "(2)" never referenced by cells)
        page.insert_text((48, y_end + 18), "(1) Held at domestic custodian banks.", fontsize=7.8)
        page.insert_text((48, y_end + 31), "(a) Subject to compensating balance covenant.", fontsize=7.8)
        if idx % 3 == 0:
            page.insert_text((48, y_end + 44), "(2) Unused disclosure note not linked to any cell.", fontsize=7.8)

        doc.save(str(pdf_path))
        doc.close()

        records.append({
            "id": cid,
            "kind": "hierarchy",
            "pdf": str(pdf_path),
            "expected_column_paths": exp_col_paths,
            "expected_row_paths": exp_row_parents,
            "expected_subtable_count": exp_subtable_count,
            "expected_unit": exp_unit,
            "expected_footnotes": {
                leaf_1: ["1"],
                sub_b_label: ["a"],
                adj_row: [],
                neg_row: [],
            },
            "expected_fn_keys": ["1", "a"],
        })
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recs = _gen_stitching_cases(OUT_DIR) + _gen_hierarchy_cases(OUT_DIR, n=50)
    manifest = OUT_DIR / "manifest.jsonl"
    with manifest.open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"Generated {len(recs)} PDFs in {OUT_DIR}/ ({sum(1 for r in recs if r['kind']=='stitch')} stitch, {sum(1 for r in recs if r['kind']=='hierarchy')} hierarchy)")


if __name__ == "__main__":
    main()
