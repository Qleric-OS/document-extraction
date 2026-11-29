"""Seeded invoice-table corpus for branch 6 (tables/statements).

8 shapes x 3 seeds = 24 docs in samples/table_corpus/. Grids are REAL ruled
tables (vector rects: find_tables is drawings-gated, text-only PDFs detect
nothing). Truth per doc: tables (headers/rows/is_item/footer_rows) + expected
items. Money is arithmetically consistent (qty x price = amount).

Shapes: ruled-clean | synonym-headers | footer-rows | decoy-terms-table |
borderless (expect detection miss: ingest cliff, recorded not gated) |
multipage | merged-header | messy-cells.

Deterministic: fixed seed + fixed PDF metadata (regen is byte-identical).
Usage: PYTHONPATH=. python3 evals/generate_tables.py
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import fitz

rng = random.Random(20261126)
OUT = Path("samples/table_corpus")
OUT.mkdir(parents=True, exist_ok=True)

VENDOR = ["Acme Corp", "Globex Ltd", "Initech", "Hooli"]
DESC = ["Widget A", "Service B", "Gadget C", "Support D", "License E", "Part F"]
PRICE = [100.00, 1040.00, 25.50, 310.00, 899.99, 12.75]

HDR_STD = ["Description", "Qty", "Unit Price", "Amount"]
HDR_VARS = [
    ["Description", "Qty", "Unit Price", "Amount"],
    ["Item", "Quantity", "Rate", "Total"],
    ["Details", "Qty", "Price", "Amt"],
]

MONEY = ["${:,.2f}", "EUR {:,.2f}", "GBP {:,.2f}"]


def money(v: float, fmt: int) -> str:
    return MONEY[fmt % 3].format(v)

def draw_grid(page, x0: float, y0: float, widths: list[float], nrows: int,
              rh: float = 20.0, merge_head: int = 0) -> list[float]:
    """Draw outer rect + row/col rulings. merge_head: span first k cols in row 0."""
    total = sum(widths)
    lines_y = [y0 + i * rh for i in range(nrows + 1)]
    page.draw_rect(fitz.Rect(x0, y0, x0 + total, lines_y[-1]), color=(0, 0, 0), width=1)
    for y in lines_y[1:-1]:
        page.draw_line(fitz.Point(x0, y), fitz.Point(x0 + total, y), color=(0, 0, 0), width=1)
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w)
    for r in range(nrows):
        top, bot = lines_y[r], lines_y[r + 1]
        skip_below = xs[merge_head] if (r == 0 and merge_head) else -1
        for xi in xs[1:-1]:
            if xi <= skip_below:
                continue  # spanned by merged header: no inner vertical
            page.draw_line(fitz.Point(xi, top), fitz.Point(xi, bot), color=(0, 0, 0), width=1)
    return xs


def put_row(page, xs: list[float], y: float, cells: list[str], rh: float = 20.0) -> None:
    for i, c in enumerate(cells):
        if i < len(xs) - 1 and c:
            page.insert_text((xs[i] + 4, y + 14), c, fontsize=10)


def item_rows(n: int, fmt: int) -> list[list[str]]:
    rows = []
    for k in range(n):
        d = DESC[(n + k) % len(DESC)]
        q = 1 + (n * 3 + k * 7) % 9
        p = PRICE[(n + k * 2) % len(PRICE)]
        rows.append([d, str(q), money(p, fmt), money(round(q * p, 2), fmt)])
    return rows


def save_doc(doc: fitz.Document, name: str) -> str:
    doc.set_metadata({"producer": "qleric-gen", "creationDate": "D:20261126000000Z",
                      "modDate": "D:20261126000000Z"})
    path = str(OUT / name)
    doc.save(path)
    return path


def header_lines(page, vendor: str, inv: str) -> None:
    page.insert_text((72, 72), vendor, fontsize=12)
    page.insert_text((72, 92), f"Invoice Number: {inv}", fontsize=10)
    page.insert_text((72, 108), "Invoice Date: 2026-03-04", fontsize=10)


W = [230, 60, 90, 90]


def gen(shape: str, seed_i: int) -> dict:
    doc = fitz.open()
    vendor = VENDOR[seed_i % len(VENDOR)]
    inv = f"INV-{1000 + seed_i * 37}"
    fmt = seed_i % 3
    tables_truth: list[dict] = []
    exp: list[list[str]] = []

    if shape == "borderless":
        page = doc.new_page()
        header_lines(page, vendor, inv)
        heads = HDR_VARS[seed_i % 3]
        rows = item_rows(3, fmt)
        xs = [72, 340, 405, 475, 560]
        y = 150
        for i, h in enumerate(heads):
            page.insert_text((xs[i] + 4, y + 14), h, fontsize=10)
        for r in rows:
            y += 18
            for i, c in enumerate(r):
                page.insert_text((xs[i] + 4, y + 14), c, fontsize=10)
        tables_truth.append({"page": 1, "headers": heads, "rows": rows,
                             "is_item": True, "footer_rows": [], "ruled": False})
        exp = [list(r) for r in rows]
    elif shape == "multipage":
        rows = item_rows(6, fmt)
        for p, chunk in enumerate([rows[:3], rows[3:]]):
            page = doc.new_page()
            header_lines(page, vendor, inv)
            xs = draw_grid(page, 72, 150, W, len(chunk) + 1)
            put_row(page, xs, 150, HDR_STD)
            for k, r in enumerate(chunk):
                put_row(page, xs, 150 + (k + 1) * 20, r)
            tables_truth.append({"page": p + 1, "headers": HDR_STD, "rows": chunk,
                                 "is_item": True, "footer_rows": [], "ruled": True})
        exp = [list(r) for r in rows]
    elif shape == "decoy":
        page = doc.new_page()
        header_lines(page, vendor, inv)
        rows = item_rows(2, fmt)
        xs = draw_grid(page, 72, 150, W, len(rows) + 1)
        put_row(page, xs, 150, HDR_STD)
        for k, r in enumerate(rows):
            put_row(page, xs, 150 + (k + 1) * 20, r)
        tables_truth.append({"page": 1, "headers": HDR_STD, "rows": rows,
                             "is_item": True, "footer_rows": [], "ruled": True})
        exp = [list(r) for r in rows]
        dh, dr = ["Price Adjustment", "Deposit Total"], [["Fuel +2%", "$18.00"]]
        xs2 = draw_grid(page, 72, 150 + (len(rows) + 1) * 20 + 30, [300, 170], 2)
        put_row(page, xs2, 150 + (len(rows) + 1) * 20 + 30, dh)
        put_row(page, xs2, 150 + (len(rows) + 1) * 20 + 50, dr[0])
        tables_truth.append({"page": 1, "headers": dh, "rows": dr,
                             "is_item": False, "footer_rows": [], "ruled": True})
    elif shape == "usage":
        page = doc.new_page()
        header_lines(page, vendor, inv)
        heads = ["Service", "Units", "Unit price", "Tax rate", "Amount"]
        W5 = [190, 70, 90, 70, 90]
        q1, p1, q2, p2 = 100 + seed_i * 7, 0.01 + seed_i * 0.002, 10 + seed_i, 0.03
        a1, a2 = round(q1 * p1, 2), round(q2 * p2, 2)
        rows = [[DESC[seed_i % len(DESC)] + " calls", str(q1), money(p1, fmt), "0.0%", money(a1, fmt)],
                [DESC[(seed_i + 3) % len(DESC)] + " GB", str(q2), money(p2, fmt), "0.0%", money(a2, fmt)],
                ["Subtotal", "", "", "", money(round(a1 + a2, 2), fmt)]]
        xs = draw_grid(page, 72, 150, W5, len(rows) + 1)
        put_row(page, xs, 150, heads)
        for k, r in enumerate(rows):
            put_row(page, xs, 150 + (k + 1) * 20, r)
        tables_truth.append({"page": 1, "headers": heads, "rows": rows,
                             "is_item": True, "footer_rows": [2], "ruled": True})
        exp = [[None, r[1], r[2], r[4]] for r in rows[:2]]
    elif shape == "merged":
        page = doc.new_page()
        header_lines(page, vendor, inv)
        rows = item_rows(2, fmt)
        heads = ["Description", "Qty / Price", "Amount"]
        xs = draw_grid(page, 72, 150, [230, 150, 90], len(rows) + 1, merge_head=2)
        put_row(page, [72, 302, 452, 542], 150, heads)
        for k, r in enumerate(rows):
            put_row(page, [72, 302, 452, 542], 150 + (k + 1) * 20,
                    [r[0], f"{r[1]} @ {r[2]}", r[3]])
        tables_truth.append({"page": 1, "headers": heads,
                             "rows": [[r[0], f"{r[1]} @ {r[2]}", r[3]] for r in rows],
                             "is_item": True, "footer_rows": [], "ruled": True})
        exp = [list(r) for r in rows]
    elif shape == "orphan":
        # Ruled header only, whitespace body below: exercises header-only fallthrough.
        page = doc.new_page()
        header_lines(page, vendor, inv)
        heads = HDR_STD
        W2 = [200, 60, 90, 60, 80]
        xs = draw_grid(page, 72, 150, W2, 1)
        put_row(page, xs, 150, heads)
        rows = item_rows(2, fmt)
        xb = [72]
        for w in W2:
            xb.append(xb[-1] + w)
        y = 150 + 20
        for r in rows:
            y += 18
            for i, c in enumerate(r):
                page.insert_text((xb[i] + 4, y + 14), c, fontsize=10)
        tables_truth.append({"page": 1, "headers": heads, "rows": rows,
                             "is_item": True, "footer_rows": [], "ruled": False})
        exp = [list(r) for r in rows]
    else:
        page = doc.new_page()
        header_lines(page, vendor, inv)
        heads = HDR_STD if shape in ("ruled", "footer", "messy") else HDR_VARS[seed_i % 3]
        rows = item_rows(3 if shape != "footer" else 2, fmt)
        foot: list[int] = []
        if shape == "footer":
            tot = sum(float(r[3].replace("$", "").replace("EUR ", "").replace("GBP ", "").replace(",", "")) for r in rows)
            rows = rows + [["Subtotal", "", "", money(round(tot, 2), fmt)],
                           ["Tax (8%)", "", "", money(round(tot * 0.08, 2), fmt)],
                           ["Total Due", "", "", money(round(tot * 1.08, 2), fmt)]]
            foot = [2, 3, 4]
        if shape == "messy":
            rows[1] = ["", "", "", ""]
            rows.append([DESC[seed_i % len(DESC)], str(1 + seed_i), money(9.99, (fmt + 1) % 3),
                         money(9.99 * (1 + seed_i), (fmt + 1) % 3)])
        xs = draw_grid(page, 72, 150, W, len(rows) + 1)
        put_row(page, xs, 150, heads)
        for k, r in enumerate(rows):
            put_row(page, xs, 150 + (k + 1) * 20, r)
        tables_truth.append({"page": 1, "headers": heads, "rows": rows,
                             "is_item": True, "footer_rows": foot, "ruled": True})
        exp = [list(r) for k, r in enumerate(rows) if k not in foot and any(c.strip() for c in r)]
    name = f"tab_{shape}_{seed_i}.pdf"
    path = save_doc(doc, name)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    return {"id": f"tab_{shape}_{seed_i}", "pack": "invoice", "shape": shape,
            "pdf": path, "expected": {"line_items": exp}, "tables": tables_truth, "sha": h}


def main() -> None:
    shapes = ["ruled", "synonym", "footer", "decoy", "borderless", "multipage", "merged", "messy", "usage", "orphan"]
    cases = [gen(s, i) for s in shapes for i in range(3)]
    with open(OUT / "table_corpus.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(cases)} docs to {OUT}/")


if __name__ == "__main__":
    main()
