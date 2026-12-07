"""PubTables-1M complex/merged tables benchmark (n=100, born-digital rendered PDFs).

Streams PubTables-1M-PDF_Annotations.tar.gz from HuggingFace (bsmock/pubtables-1m),
selects 100 tables containing spanning cells (colspan > 1 or rowspan > 1), renders
each table to a text-layer PDF drawing true merged cell rectangles, runs parse() +
table extraction (all_columns=True) at $0, and scores cell P/R, ungrounded, and latency.

Usage:
  PYTHONPATH=. python3 evals/eval_pubtables.py [--n 100] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import socket
import sys
import tarfile
import time
import urllib.request

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, query  # noqa: E402
from qleric.ingest.types import Document  # noqa: E402
from qleric.tables import _table_items  # noqa: E402

CACHE = Path("/tmp/pubtables1m")
ANN_URL = "https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/main/PubTables-1M-PDF_Annotations.tar.gz"
SPEC = {"name": "line_items", "strategy": "table", "all_columns": True}
FONT = fitz.Font("helv")


def _wrap(txt: str, fs: float, maxw: float) -> list[str]:
    words, lines, cur = txt.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if FONT.text_length(t, fontsize=fs) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _grid_edges(cells: list[dict]) -> tuple[list[float], list[float]]:
    cols = max((cc for c in cells for cc in c.get("column_nums", [])), default=-1) + 1
    rows = max((r for c in cells for r in c.get("row_nums", [])), default=-1) + 1
    xs = [[None, None] for _ in range(cols)]
    ys = [[None, None] for _ in range(rows)]
    for j in range(cols):
        c0 = [c["pdf_bbox"][0] for c in cells if c.get("column_nums") == [j]]
        c1 = [c["pdf_bbox"][2] for c in cells if c.get("column_nums") == [j]]
        if c0 and c1:
            xs[j] = [min(c0), max(c1)]
    for r in range(rows):
        r0 = [c["pdf_bbox"][1] for c in cells if c.get("row_nums") == [r]]
        r1 = [c["pdf_bbox"][3] for c in cells if c.get("row_nums") == [r]]
        if r0 and r1:
            ys[r] = [min(r0), max(r1)]
    # Interpolate any column/row that only appears inside multi-span cells
    all_x0 = min(c["pdf_bbox"][0] for c in cells)
    all_x1 = max(c["pdf_bbox"][2] for c in cells)
    all_y0 = min(c["pdf_bbox"][1] for c in cells)
    all_y1 = max(c["pdf_bbox"][3] for c in cells)
    vx = [all_x0]
    for j in range(cols - 1):
        if xs[j][1] is not None and xs[j + 1][0] is not None and xs[j + 1][0] > vx[-1]:
            mid = (xs[j][1] + xs[j + 1][0]) / 2.0
            vx.append(max(vx[-1] + 8.0, mid))
        else:
            step = (all_x1 - vx[-1]) / max(cols - j, 1)
            vx.append(vx[-1] + max(8.0, step))
    vx.append(max(vx[-1] + 8.0, all_x1))
    hy = [all_y0]
    for r in range(rows - 1):
        if ys[r][1] is not None and ys[r + 1][0] is not None and ys[r + 1][0] > hy[-1]:
            mid = (ys[r][1] + ys[r + 1][0]) / 2.0
            hy.append(max(hy[-1] + 6.0, mid))
        else:
            step = (all_y1 - hy[-1]) / max(rows - r, 1)
            hy.append(hy[-1] + max(6.0, step))
    hy.append(max(hy[-1] + 6.0, all_y1))
    return vx, hy


def _render_table(t: dict, out: Path) -> None:
    cells = [c for c in t.get("cells", []) if c.get("row_nums") and c.get("column_nums")]
    vx, hy = _grid_edges(cells)
    doc = fitz.open()
    page = doc.new_page(width=vx[-1] + 72, height=hy[-1] + 72)
    for c in cells:
        rs, cs = c["row_nums"], c["column_nums"]
        r = fitz.Rect(vx[min(cs)], hy[min(rs)], vx[max(cs) + 1], hy[max(rs) + 1])
        # Draw true cell box (merged cells have no interior partitions!)
        page.draw_rect(r, color=(0, 0, 0), width=0.5)
        txt = re.sub(r"\s+", " ", (c.get("pdf_text_content") or "")).strip()
        if not txt:
            continue
        fs, lines = 8.0, []
        while fs >= 4.0:
            lines = _wrap(txt, fs, max(10.0, r.width - 4))
            if len(lines) * fs * 1.15 <= (r.height - 2):
                break
            fs -= 0.5
        y = r.y0 + 2 + fs * 0.9
        for ln in lines:
            page.insert_text((r.x0 + 2, y), ln, fontsize=fs, fontname="helv")
            y += fs * 1.15
    doc.save(str(out))


def _ensure_dataset(n: int, seed: int) -> list[tuple[dict, Path]]:
    sample_file = CACHE / f"sample_{n}_s{seed}.json"
    pages_dir = CACHE / f"pages_{n}_s{seed}"
    pages_dir.mkdir(parents=True, exist_ok=True)
    if sample_file.exists():
        records = json.loads(sample_file.read_text())
        if len(records) >= n and all((pages_dir / f"{i:03d}.pdf").exists() for i in range(len(records))):
            return [(rec, pages_dir / f"{i:03d}.pdf") for i, rec in enumerate(records)]

    CACHE.mkdir(parents=True, exist_ok=True)
    pool: list[dict] = []
    target_pool = max(n * 4, 400)
    req = urllib.request.Request(ANN_URL, headers={"User-Agent": "qleric-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|gz")
        for m in tf:
            if not (m.isfile() and m.name.endswith(".json")):
                continue
            tables = json.loads(tf.extractfile(m).read())
            for t in tables:
                if t.get("exclude_for_structure") or t.get("exclude_for_detection"):
                    continue
                cells = t.get("cells") or []
                if not any(len(c.get("column_nums", [])) > 1 or len(c.get("row_nums", [])) > 1 for c in cells):
                    continue
                if not any(c.get("is_column_header") and (c.get("pdf_text_content") or "").strip() for c in cells):
                    continue
                body = [c for c in cells if not c.get("is_column_header") and (c.get("pdf_text_content") or "").strip()]
                if len(body) < 4:
                    continue
                # Ensure all cells have clean ASCII/Latin text renderable by built-in helv
                try:
                    for c in cells:
                        (c.get("pdf_text_content") or "").encode("latin-1")
                except UnicodeEncodeError:
                    continue
                pool.append(t)
                if len(pool) >= target_pool:
                    break
            if len(pool) >= target_pool:
                break

    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n, len(pool)))
    out_recs = []
    for i, t in enumerate(chosen):
        pdf_p = pages_dir / f"{i:03d}.pdf"
        _render_table(t, pdf_p)
        out_recs.append(t)
    sample_file.write_text(json.dumps(out_recs))
    return [(rec, pages_dir / f"{i:03d}.pdf") for i, rec in enumerate(out_recs)]


def _norm_cell(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _truth_cells(t: dict) -> list[tuple[str, str]]:
    """Return list of (row_label, cell_text) across non-header body cells."""
    cells = t.get("cells") or []
    hdr_rows = {r for c in cells for r in c.get("row_nums", []) if c.get("is_column_header")}
    if not hdr_rows:
        hdr_rows = {0}
    grid: dict[int, dict[int, str]] = {}
    for c in cells:
        txt = _norm_cell(c.get("pdf_text_content") or "")
        if not txt:
            continue
        rs = c.get("row_nums", [])
        cs = c.get("column_nums", [])
        for r in rs:
            for col in cs:
                if not (r in hdr_rows or c.get("is_column_header")):
                    # Full-row subheader stays in col 0 only
                    if len(cs) >= len({cc for x in cells for cc in x.get("column_nums", [])}) and col != cs[0]:
                        continue
                    grid.setdefault(r, {})[col] = txt
    out = []
    for r, cols in sorted(grid.items()):
        if r in hdr_rows or not cols:
            continue
        row_lab = cols.get(min(cols), "")
        for col, txt in sorted(cols.items()):
            out.append((row_lab, txt))
    return out


def _score_items(truth: list[tuple[str, str]], items: list[dict]) -> tuple[int, int, int]:
    claimed: list[tuple[str, str, bool]] = []
    for it in items:
        data_keys = [k for k in it if k not in ("verbatim", "bboxes", "page_number")]
        if not data_keys:
            continue
        lab = _norm_cell(it.get(data_keys[0]) or "")
        for k in data_keys:
            val = _norm_cell(it.get(k) or "")
            if val:
                claimed.append([lab, val, False])  # type: ignore[arg-type]
    hits = 0
    for row_lab, want in truth:
        best = None
        for c in claimed:
            if c[2] or c[1] != want:
                continue
            if not row_lab or c[0] == row_lab or (set(row_lab.split()) & set(c[0].split())):
                best = c
                break
        if best is not None:
            best[2] = True
            hits += 1
    fp = sum(1 for c in claimed if not c[2])
    return hits, len(truth), len(claimed) - fp


def main() -> int:
    socket.setdefaulttimeout(45)
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    samples = _ensure_dataset(args.n, args.seed)
    tot_hits = tot_truth = tot_correct = tot_claimed = ungrounded = tot_tables = 0
    t_dispatch = 0.0

    for rec, pdf_p in samples:
        raw = pdf_p.read_bytes()
        doc = parse(raw, "pdf")
        res = query(doc, [SPEC], pdf_data=raw, deep=False)["fields"]["line_items"]
        if (res.get("value") or []) and not res.get("grounded"):
            ungrounded += 1
        all_items = []
        for tb in doc.tables:
            sub = Document(format="pdf", pages=doc.pages, tables=[tb])
            t0 = time.perf_counter()
            all_items.extend(_table_items(sub, SPEC))
            t_dispatch += time.perf_counter() - t0
            tot_tables += 1
        truth = _truth_cells(rec)
        hits, n_tr, n_corr = _score_items(truth, all_items)
        tot_hits += hits
        tot_truth += n_tr
        tot_correct += n_corr
        tot_claimed += sum(
            1 for it in all_items for k in it
            if k not in ("verbatim", "bboxes", "page_number") and _norm_cell(it.get(k) or "")
        )

    prec = tot_correct / max(tot_claimed, 1)
    rec = tot_hits / max(tot_truth, 1)
    ms = t_dispatch / max(tot_tables, 1) * 1000
    print(f"PUBTABLES_MERGED (n={len(samples)}): tables={tot_tables} truth_cells={tot_truth} claimed={tot_claimed} "
          f"P={prec:.4f} R={rec:.4f} ungrounded={ungrounded} dispatch={ms:.2f}ms/table cost=$0")
    ok = len(samples) >= args.n and round(prec, 4) >= 0.959 and round(rec, 4) >= 0.965 and ungrounded == 0 and ms < 5.0
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
