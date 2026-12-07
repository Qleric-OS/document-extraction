"""Scanned OCR word-bbox to Table adapter with multi-row header & projected-row support.

Pure stdlib + internal ingest types only: zero fitz, zero LLM, zero domain vocabulary.
Normalizes neural/legacy OcrWord streams (with optional line-box splitting) into
bbox-grounded Table objects consumable directly by ``table_to_json``.
"""
from __future__ import annotations

import re as _re
from statistics import median
from typing import Sequence

from ..ingest.types import Table

_DIGIT_RE = _re.compile(r"\d")


def _cluster_visual_rows(words: Sequence, med_h: float) -> list[list]:
    """Cluster OCR words into horizontal visual rows tolerant of small scan jitter."""
    y_tol = max(3.0, 0.48 * med_h)
    sorted_w = sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) * 0.5, w.bbox[0]))
    rows: list[list] = []
    cur: list = []
    cur_y_sum = 0.0
    for w in sorted_w:
        cy = (w.bbox[1] + w.bbox[3]) * 0.5
        if not cur:
            cur = [w]
            cur_y_sum = cy
            continue
        cur_cy = cur_y_sum / len(cur)
        if abs(cy - cur_cy) <= y_tol:
            cur.append(w)
            cur_y_sum += cy
        else:
            rows.append(sorted(cur, key=lambda item: item.bbox[0]))
            cur = [w]
            cur_y_sum = cy
    if cur:
        rows.append(sorted(cur, key=lambda item: item.bbox[0]))
    return rows


def _row_xgroups(row: list, x_gap: float) -> list[list]:
    """Split a visual row into horizontal whitespace-separated word groups."""
    groups: list[list] = []
    cur: list = []
    prev_x1: float | None = None
    for w in row:
        if prev_x1 is not None and (w.bbox[0] - prev_x1) > x_gap:
            if cur:
                groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
        prev_x1 = max(prev_x1, w.bbox[2]) if prev_x1 is not None else w.bbox[2]
    if cur:
        groups.append(cur)
    return groups


def _group_box(grp: list) -> tuple[float, float, float, float, str]:
    x0 = min(w.bbox[0] for w in grp)
    y0 = min(w.bbox[1] for w in grp)
    x1 = max(w.bbox[2] for w in grp)
    y1 = max(w.bbox[3] for w in grp)
    txt = " ".join((w.text or "").strip() for w in grp if (w.text or "").strip()).strip()
    return x0, y0, x1, y1, txt


def _merge_x_intervals(intervals: list[tuple[float, float]], merge_gap: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda it: (it[0], it[1]))
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + merge_gap:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(iv[0], iv[1]) for iv in merged]


def _build_column_bounds(row_groups: list[list[tuple[float, float, float, float, str]]], med_h: float) -> list[tuple[float, float]]:
    """Infer global column X-bounds across a table block without letting super-headers merge columns."""
    max_g = max((len(gs) for gs in row_groups), default=0)
    if max_g < 2:
        return []
    digit_rows = [
        gs for gs in row_groups
        if len(gs) >= 2 and any(_DIGIT_RE.search(g[4]) for g in gs)
    ]
    dense_rows = [gs for gs in row_groups if len(gs) >= max(2, max_g - 1)]
    seed_rows = digit_rows if len(digit_rows) >= 2 else dense_rows
    if not seed_rows:
        seed_rows = [gs for gs in row_groups if len(gs) >= 2]
    if not seed_rows:
        return []

    # First pass from narrowest/densest rows gives anchor column clusters
    anchor_rows = sorted(row_groups, key=lambda gs: len(gs), reverse=True)[: max(2, len(seed_rows) // 2)]
    anchor_ivs: list[tuple[float, float]] = [(g[0], g[2]) for gs in anchor_rows for g in gs]
    anchor_clusters = _merge_x_intervals(anchor_ivs, merge_gap=max(2.0, 0.25 * med_h))

    # Filter out horizontal spanning groups that cover >= 2 anchor clusters before final clustering
    filtered_ivs: list[tuple[float, float]] = []
    for gs in seed_rows:
        for gx0, _gy0, gx1, _gy1, _txt in gs:
            covered = sum(1 for cx0, cx1 in anchor_clusters if min(gx1, cx1) - max(gx0, cx0) > 1.0)
            if covered >= 2 and len(anchor_clusters) >= 2:
                continue
            filtered_ivs.append((gx0, gx1))

    if not filtered_ivs:
        filtered_ivs = anchor_ivs
    clusters = _merge_x_intervals(filtered_ivs, merge_gap=max(2.0, 0.25 * med_h))
    if len(clusters) < 2:
        clusters = anchor_clusters
    if len(clusters) < 2:
        return []

    mids = [(clusters[i][1] + clusters[i + 1][0]) * 0.5 for i in range(len(clusters) - 1)]
    edges = [0.0] + mids + [float("inf")]
    return list(zip(edges, edges[1:]))


def _looks_like_row_header(row_groups: list[tuple[float, float, float, float, str]], col0_bound: tuple[float, float]) -> bool:
    """True when a 1-group row acts as a left-aligned projected row header/divider."""
    if len(row_groups) != 1:
        return False
    gx0, _gy0, gx1, _gy1, txt = row_groups[0]
    if not txt or len(txt) > 90 or len(txt.split()) > 10:
        return False
    if txt.rstrip().endswith("."):
        return False
    cx = (gx0 + gx1) * 0.5
    # Must start or center within the left stub column region
    return gx0 <= col0_bound[1] + 12.0 and cx <= col0_bound[1] + 45.0


def build_ocr_tables(
    words: Sequence,
    page_number: int,
    page_height: float,
) -> list[Table]:
    """Build bbox-grounded Table objects from word-level OCR boxes (line-split safe)."""
    valid = [w for w in (words or ()) if (getattr(w, "text", "") or "").strip() and len(getattr(w, "bbox", ())) == 4]
    if len(valid) < 6:
        return []

    heights = sorted(max(1.0, float(w.bbox[3] - w.bbox[1])) for w in valid)
    med_h = float(median(heights)) if heights else 10.0
    x_gap = max(7.0, 1.25 * med_h)

    rows = _cluster_visual_rows(valid, med_h)
    if not rows:
        return []

    # Trim edge running header/footer bands only on full-page scans, never on cropped table images
    if page_height > 400.0 and len(rows) > 8:
        lo_y = 0.03 * page_height
        hi_y = 0.97 * page_height
        rows = [r for r in rows if lo_y <= (r[0].bbox[1] + r[0].bbox[3]) * 0.5 <= hi_y]
    if len(rows) < 3:
        return []

    row_ys = [sum((w.bbox[1] + w.bbox[3]) * 0.5 for w in r) / len(r) for r in rows]
    row_groups = [[_group_box(g) for g in _row_xgroups(r, x_gap)] for r in rows]

    # Segment rows into candidate multi-column blocks split by large vertical gaps
    pitches = [
        row_ys[i] - row_ys[i - 1]
        for i in range(1, len(row_ys))
        if len(row_groups[i]) >= 2 and len(row_groups[i - 1]) >= 2 and (row_ys[i] - row_ys[i - 1]) > 0
    ]
    med_pitch = float(median(pitches)) if pitches else max(12.0, 1.5 * med_h)
    split_gap = max(36.0, 2.5 * med_pitch)

    blocks: list[list[int]] = []
    cur_blk: list[int] = []
    for idx, gs in enumerate(row_groups):
        y = row_ys[idx]
        if cur_blk:
            gap = y - row_ys[cur_blk[-1]]
            if gap > split_gap:
                blocks.append(cur_blk)
                cur_blk = []
        if len(gs) >= 2:
            cur_blk.append(idx)
        elif cur_blk:
            # Keep compact 1-col rows inside active block as potential projected row headers
            if (y - row_ys[cur_blk[-1]]) <= split_gap and len(gs[0][4].split()) <= 10:
                cur_blk.append(idx)
            else:
                blocks.append(cur_blk)
                cur_blk = []
    if cur_blk:
        blocks.append(cur_blk)

    tables: list[Table] = []
    used_rows: set[int] = set()
    for r_idxs in blocks:
        multi_cnt = sum(1 for i in r_idxs if len(row_groups[i]) >= 2)
        if multi_cnt < 2 or len(r_idxs) < 2:
            continue
        blk_groups = [row_groups[i] for i in r_idxs]
        col_bounds = _build_column_bounds(blk_groups, med_h)
        if len(col_bounds) < 2:
            continue
        ncols = len(col_bounds)

        # Pull an immediately preceding 1-group spanning super-header over value columns (>= col 1)
        r_idxs = list(r_idxs)
        while r_idxs[0] > 0:
            prev_i = r_idxs[0] - 1
            if prev_i in used_rows or len(row_groups[prev_i]) != 1:
                break
            gap_prev = row_ys[r_idxs[0]] - row_ys[prev_i]
            if gap_prev > split_gap:
                break
            pgx0, _pgy0, pgx1, _pgy1, ptxt = row_groups[prev_i][0]
            if not ptxt or len(ptxt.split()) > 10:
                break
            if pgx1 > col_bounds[1][0] + 2.0 and pgx0 >= col_bounds[0][0] + 10.0:
                r_idxs.insert(0, prev_i)
                continue
            break
        used_rows.update(r_idxs)
        blk_groups = [row_groups[i] for i in r_idxs]

        # Find first numeric/value data row to separate header band from body rows
        first_data_pos = len(r_idxs)
        for pos, gs in enumerate(blk_groups):
            if pos >= 1 and len(gs) >= 2 and any(_DIGIT_RE.search(g[4]) for g in gs[1:]):
                first_data_pos = pos
                break
        if first_data_pos >= len(r_idxs):
            first_data_pos = 1

        # Trim leading/trailing non-table prose 1-col rows outside col0 stub region (keep spanning super-headers in header band)
        kept_positions: list[int] = []
        for pos, r_i in enumerate(r_idxs):
            gs = row_groups[r_i]
            if len(gs) >= 2:
                kept_positions.append(pos)
            elif pos < first_data_pos and len(gs) == 1 and gs[0][2] > col_bounds[1][0] + 2.0:
                kept_positions.append(pos)
            elif pos > 0 and pos < len(r_idxs) - 1 and _looks_like_row_header(gs, col_bounds[0]):
                kept_positions.append(pos)
        if len(kept_positions) < 3:
            continue

        grid: list[list[str]] = []
        bbox_grid: list[list[list[float]]] = []
        for pos in kept_positions:
            r_i = r_idxs[pos]
            raw_row = rows[r_i]
            gs = row_groups[r_i]
            row_txt = [""] * ncols
            row_bb: list[list[float]] = [[] for _ in range(ncols)]
            is_header_band = pos < first_data_pos

            if len(gs) == 1 and not (is_header_band and gs[0][2] > col_bounds[1][0] + 2.0):
                gx0, gy0, gx1, gy1, gtxt = gs[0]
                row_txt[0] = gtxt
                row_bb[0] = [round(gx0, 2), round(gy0, 2), round(gx1, 2), round(gy1, 2)]
                grid.append(row_txt)
                bbox_grid.append(row_bb)
                continue

            # Map word-by-word unless in header band with clear multi-column span
            handled_spanning = False
            if is_header_band:
                col_spans: list[tuple[tuple[float, float, float, float, str], list[int]]] = []
                for g in gs:
                    gx0, gy0, gx1, gy1, gtxt = g
                    hit_cols = [
                        ci for ci, (bx0, bx1) in enumerate(col_bounds)
                        if (ci > 0 and bx0 < gx1 - 1.0 and min(bx1, float("inf")) > gx0 + 1.0)
                        or (ci == 0 and gx0 <= bx1 - 1.0 and gx1 > bx0)
                    ]
                    if len(hit_cols) >= 2:
                        # Only treat as spanning header if group covers horizontal centers of >=2 dense col clusters
                        covered_centers = [
                            ci for ci in hit_cols
                            if col_bounds[ci][0] <= gx1 - 1.0 and (col_bounds[ci][1] == float("inf") or col_bounds[ci][1] >= gx0 + 1.0)
                        ]
                        col_spans.append((g, covered_centers or hit_cols[:1]))
                    else:
                        col_spans.append((g, hit_cols[:1] if hit_cols else []))
                if any(len(cs) >= 2 for _, cs in col_spans):
                    handled_spanning = True
                    for g, cols_hit in col_spans:
                        gx0, gy0, gx1, gy1, gtxt = g
                        bb = [round(gx0, 2), round(gy0, 2), round(gx1, 2), round(gy1, 2)]
                        for ci in cols_hit:
                            row_txt[ci] = f"{row_txt[ci]} {gtxt}".strip() if row_txt[ci] else gtxt
                            if row_bb[ci]:
                                row_bb[ci] = [
                                    min(row_bb[ci][0], bb[0]),
                                    min(row_bb[ci][1], bb[1]),
                                    max(row_bb[ci][2], bb[2]),
                                    max(row_bb[ci][3], bb[3]),
                                ]
                            else:
                                row_bb[ci] = list(bb)

            if not handled_spanning:
                per_col_words: list[list] = [[] for _ in range(ncols)]
                for w in raw_row:
                    cx = (w.bbox[0] + w.bbox[2]) * 0.5
                    for ci, (bx0, bx1) in enumerate(col_bounds):
                        if bx0 - 2.0 <= cx <= bx1 + 2.0:
                            per_col_words[ci].append(w)
                            break
                for ci, ws in enumerate(per_col_words):
                    if not ws:
                        continue
                    row_txt[ci] = " ".join((w.text or "").strip() for w in ws if (w.text or "").strip()).strip()
                    if row_txt[ci]:
                        row_bb[ci] = [
                            round(min(w.bbox[0] for w in ws), 2),
                            round(min(w.bbox[1] for w in ws), 2),
                            round(max(w.bbox[2] for w in ws), 2),
                            round(max(w.bbox[3] for w in ws), 2),
                        ]

            if any(row_txt):
                grid.append(row_txt)
                bbox_grid.append(row_bb)

        if len(grid) < 3:
            continue
        has_digits_in_body = any(_DIGIT_RE.search(c) for r in grid[1:] for c in r)
        if not (has_digits_in_body or (len(grid) >= 4 and multi_cnt >= 4)):
            continue
        tables.append(
            Table(
                page_number=page_number,
                headers=grid[0],
                rows=grid[1:],
                cells=bbox_grid[1:],
                header_cells=bbox_grid[0],
            )
        )
    return tables
