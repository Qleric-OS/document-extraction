"""Synth renderer: text-layer PDFs from FinTabNet.c cell annotations.

Same geometry the 10-page spike used (true grid lines from single-span
cells, ruled rects drawn, cell text wrapped to fit). Caveat logged at the
gate: NO page furniture, so headers/footnotes outside annotated tables are
absent by construction.
"""
from __future__ import annotations

import fitz

FONT = fitz.Font("helv")


def wrap(txt, fs, maxw):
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


def grid_of(cells):
    cols = max((cc for c in cells for cc in c.get("column_nums", [])), default=-1) + 1
    rows = max((r for c in cells for r in c.get("row_nums", [])), default=-1) + 1
    xs, ys = [], []
    for j in range(cols):
        xs0 = [c["pdf_bbox"][0] for c in cells if c.get("column_nums") == [j]]
        xs1 = [c["pdf_bbox"][2] for c in cells if c.get("column_nums") == [j]]
        xs.append((min(xs0) if xs0 else None, max(xs1) if xs1 else None))
    for r in range(rows):
        ys0 = [c["pdf_bbox"][1] for c in cells if c.get("row_nums") == [r]]
        ys1 = [c["pdf_bbox"][3] for c in cells if c.get("row_nums") == [r]]
        ys.append((min(ys0) if ys0 else None, max(ys1) if ys1 else None))
    for j in range(cols):
        if xs[j][0] is None:
            cand0 = [c["pdf_bbox"][0] for c in cells if j in c.get("column_nums", [])]
            cand1 = [c["pdf_bbox"][2] for c in cells if j in c.get("column_nums", [])]
            xs[j] = (min(cand0), max(cand1))
    for r in range(rows):
        if ys[r][0] is None:
            cand0 = [c["pdf_bbox"][1] for c in cells if r in c.get("row_nums", [])]
            cand1 = [c["pdf_bbox"][3] for c in cells if r in c.get("row_nums", [])]
            ys[r] = (min(cand0), max(cand1))
    vx = [xs[0][0]]
    for j in range(cols - 1):
        vx.append((xs[j][1] + xs[j + 1][0]) / 2)
    vx.append(xs[-1][1])
    hy = [ys[0][0]]
    for r in range(rows - 1):
        hy.append((ys[r][1] + ys[r + 1][0]) / 2)
    hy.append(ys[-1][1])
    return vx, hy


def render(tables, out: str) -> None:
    doc = fitz.open()
    allx = [c["pdf_bbox"][2] for t in tables for c in t["cells"]]
    ally = [c["pdf_bbox"][3] for t in tables for c in t["cells"]]
    page = doc.new_page(width=max(allx) + 72, height=max(ally) + 72)
    for t in tables:
        vx, hy = grid_of(t["cells"])
        for x in vx:
            page.draw_line(fitz.Point(x, hy[0]), fitz.Point(x, hy[-1]), color=(0, 0, 0), width=0.5)
        for y in hy:
            page.draw_line(fitz.Point(vx[0], y), fitz.Point(vx[-1], y), color=(0, 0, 0), width=0.5)
        for c in t["cells"]:
            rs, cs = c.get("row_nums", []), c.get("column_nums", [])
            if not rs or not cs:
                continue
            r = fitz.Rect(vx[min(cs)], hy[min(rs)], vx[max(cs) + 1], hy[max(rs) + 1])
            txt = (c.get("pdf_text_content") or "").strip()
            if not txt:
                continue
            fs, lines = 8.0, []
            while fs >= 4.0:
                lines = []
                for para in txt.split("\n"):
                    lines.extend(wrap(para, fs, max(10.0, r.width - 4)))
                if len(lines) * fs * 1.2 <= (r.height - 2):
                    break
                fs -= 0.5
            y = r.y0 + 2 + fs * 0.9
            for ln in lines:
                page.insert_text((r.x0 + 2, y), ln, fontsize=fs, fontname="helv")
                y += fs * 1.2
    doc.save(out)
