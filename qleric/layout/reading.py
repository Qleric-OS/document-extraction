"""Recursive 2D XY-Cut reading-order engine over spatial TextBlocks.

Stdlib only, zero PyMuPDF/ML dependencies, zero domain vocabularies.
Reconstructs reading order across symmetric columns, 3+ column sheets,
asymmetric sidebars, spanning-band sandwiches, and table-excluded layouts
while preserving single-column prose and sparse row-major forms intact.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from ..ingest.types import TextBlock

_BBox = tuple[float, float, float, float]


def block_in_rects(
    bbox: _BBox,
    rects: Sequence[_BBox],
    threshold: float = 0.60,
) -> bool:
    """True when at least ``threshold`` of ``bbox`` area lies inside ``rects``."""
    if not rects:
        return False
    x0, y0, x1, y1 = bbox
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0.0:
        return False
    ov = 0.0
    for r in rects:
        ix = max(0.0, min(x1, r[2]) - max(x0, r[0]))
        iy = max(0.0, min(y1, r[3]) - max(y0, r[1]))
        ov += ix * iy
    return ov >= threshold * area


def _body_font_size(blocks: Sequence[TextBlock]) -> float:
    weights: Counter[float] = Counter()
    fallback: Counter[float] = Counter()
    for b in blocks:
        fs = round(float(b.font_size or 0.0), 1)
        if fs <= 0.0:
            continue
        n = len(b.text)
        fallback[fs] += n
        if n >= 25 and not b.bold:
            weights[fs] += n
    src = weights or fallback
    return src.most_common(1)[0][0] if src else 10.0


def _sort_leaf(blocks: Sequence[TextBlock]) -> list[TextBlock]:
    return sorted(blocks, key=lambda b: (round(b.bbox[1] / 2.0), b.bbox[0], b.line_no))


def _row_clusters(blocks: Sequence[TextBlock], tol: float = 3.5) -> list[list[TextBlock]]:
    if not blocks:
        return []
    ordered = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
    rows: list[tuple[float, list[TextBlock]]] = []
    for b in ordered:
        if rows and abs(b.bbox[1] - rows[-1][0]) <= tol:
            rows[-1][1].append(b)
        else:
            rows.append((b.bbox[1], [b]))
    return [ws for _, ws in rows]


def _side_neighbor_indices(group: Sequence[TextBlock]) -> set[int]:
    """Sweep-line set of block indices having a horizontal same-row sibling."""
    n = len(group)
    if n < 2:
        return set()
    items = sorted(
        (
            (
                b.bbox[1],
                b.bbox[3],
                b.bbox[0],
                b.bbox[2],
                max(b.bbox[3] - b.bbox[1], 1.0),
                i,
            )
            for i, b in enumerate(group)
        ),
        key=lambda t: t[0],
    )
    has_side: set[int] = set()
    active: list[tuple[float, float, float, float, float, int]] = []
    for cur in items:
        y0, y1, x0, x1, bh, idx = cur
        if active:
            active = [a for a in active if a[1] > y0]
            for oy0, oy1, ox0, ox1, oh, oidx in active:
                v_ov = (y1 if y1 < oy1 else oy1) - y0
                if v_ov >= 0.35 * (bh if bh < oh else oh):
                    if ox1 <= x0 + 2.0 or ox0 >= x1 - 2.0:
                        has_side.add(idx)
                        has_side.add(oidx)
        active.append(cur)
    return has_side


def _spanning_y_bands(
    group: Sequence[TextBlock],
    gw: float,
    span_rects: Sequence[_BBox] | None = None,
    side_ids: set[int] | None = None,
) -> list[tuple[float, float]]:
    """Find contiguous vertical bands occupied by page/group-wide spanning elements."""
    gy0 = min(b.bbox[1] for b in group)
    gy1 = max(b.bbox[3] for b in group)
    if side_ids is None:
        side_ids = _side_neighbor_indices(group)
    intervals: list[tuple[float, float]] = []
    for i, b in enumerate(group):
        if (b.bbox[2] - b.bbox[0]) >= 0.56 * gw and i not in side_ids:
            intervals.append((b.bbox[1] - 1.5, b.bbox[3] + 1.5))
    if span_rects:
        for r in span_rects:
            if (r[2] - r[0]) >= 0.52 * gw and r[3] >= gy0 and r[1] <= gy1:
                intervals.append((r[1] - 1.5, r[3] + 1.5))
    if not intervals:
        return []
    intervals.sort()
    merged: list[tuple[float, float]] = []
    for y0, y1 in intervals:
        if merged and y0 <= merged[-1][1] + 2.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y1))
        else:
            merged.append((y0, y1))
    return merged


def _split_horizontal_bands(
    group: Sequence[TextBlock],
    gw: float,
    span_rects: Sequence[_BBox] | None = None,
) -> list[list[TextBlock]] | None:
    """Slice ``group`` into horizontal bands separated by wide spanning blocks."""
    side_ids = _side_neighbor_indices(group)
    sbands = _spanning_y_bands(group, gw, span_rects=span_rects, side_ids=side_ids)
    if not sbands:
        return None
    narrow = [
        b for i, b in enumerate(group)
        if (b.bbox[2] - b.bbox[0]) < 0.52 * gw or i in side_ids
    ]
    if len(narrow) < 4:
        return None

    # Assign each block to: above span_0, inside span_k, between span_k..span_{k+1}, below last span.
    slots: list[list[TextBlock]] = [[] for _ in range(2 * len(sbands) + 1)]
    for b in group:
        cy = (b.bbox[1] + b.bbox[3]) / 2.0
        placed = False
        for k, (sy0, sy1) in enumerate(sbands):
            if cy < sy0:
                slots[2 * k].append(b)
                placed = True
                break
            if cy <= sy1:
                slots[2 * k + 1].append(b)
                placed = True
                break
        if not placed:
            slots[2 * len(sbands)].append(b)

    non_empty = [s for s in slots if s]
    if len(non_empty) < 2:
        return None
    # Only accept Y-band split if at least one non-spanning slot carries a multi-block column candidate
    has_narrow_band = any(
        len([b for b in slots[idx] if (b.bbox[2] - b.bbox[0]) < 0.52 * gw]) >= 4
        for idx in range(0, len(slots), 2)
    )
    if not has_narrow_band:
        return None
    return non_empty


def _best_vertical_gutter(
    group: Sequence[TextBlock],
    gx0: float,
    gx1: float,
    body_fs: float,
) -> tuple[float, float, int] | None:
    """Locate strongest valid vertical gutter ``(cut_x, median_gap, n_crossings)``."""
    gw = gx1 - gx0
    if len(group) < 6 or gw <= 1.0:
        return None

    # Candidate x cuts: empty horizontal valleys + midpoints inside [x_lo, x_hi]
    x_lo = gx0 + 0.16 * gw
    x_hi = gx0 + 0.84 * gw
    mids: list[float] = []
    # Check empty valleys first (preserving endpoints outside [x_lo, x_hi])
    x_iv = sorted((b.bbox[0], b.bbox[2]) for b in group)
    merged_x: list[tuple[float, float]] = []
    for a, b_x in x_iv:
        if merged_x and a <= merged_x[-1][1]:
            merged_x[-1] = (merged_x[-1][0], max(merged_x[-1][1], b_x))
        else:
            merged_x.append((a, b_x))
    for i in range(len(merged_x) - 1):
        v0, v1 = merged_x[i][1], merged_x[i + 1][0]
        mid_v = (v0 + v1) / 2.0
        if x_lo <= mid_v <= x_hi:
            mids.append(mid_v)
    # Also include boundary midpoints inside [x_lo, x_hi] for 1-crossing-block cases
    xs = sorted({x for b in group for x in (b.bbox[0], b.bbox[2]) if x_lo <= x <= x_hi})
    mids.extend((xs[i] + xs[i + 1]) / 2.0 for i in range(len(xs) - 1) if xs[i + 1] - xs[i] >= 1.0)
    if not mids:
        mids = [(x_lo + x_hi) / 2.0]

    min_gutter = max(10.0, 1.35 * body_fs)
    rows = _row_clusters(group, tol=3.5)
    n_rows = len(rows)
    if n_rows < 3:
        return None

    best: tuple[tuple[int, float, int, float], float, float, int] | None = None
    # Sample deduplicated candidate cuts rounded to 1pt
    seen_cuts: set[int] = set()
    for cut_x in mids:
        ck = int(round(cut_x))
        if ck in seen_cuts:
            continue
        seen_cuts.add(ck)

        crossing = [b for b in group if b.bbox[0] < cut_x - 3.0 and b.bbox[2] > cut_x + 3.0]
        if len(crossing) > 2 or (crossing and len(crossing) > 0.08 * len(group)):
            continue

        left_blks = [b for b in group if b not in crossing and (b.bbox[0] + b.bbox[2]) / 2.0 < cut_x]
        right_blks = [b for b in group if b not in crossing and (b.bbox[0] + b.bbox[2]) / 2.0 >= cut_x]
        if len(left_blks) < 3 or len(right_blks) < 3:
            continue

        l_words = sum(len(b.text.split()) for b in left_blks)
        r_words = sum(len(b.text.split()) for b in right_blks)
        if l_words < 10 or r_words < 10:
            avg_l = l_words / len(left_blks)
            avg_r = r_words / len(right_blks)
            if max(avg_l, avg_r) < 3.5 or min(l_words, r_words) < 6:
                continue

        dual_gaps: list[float] = []
        row_crossings = 0
        for rws in rows:
            if any(b.bbox[0] < cut_x - 3.0 and b.bbox[2] > cut_x + 3.0 for b in rws):
                row_crossings += 1
            l_row = [b for b in rws if b not in crossing and (b.bbox[0] + b.bbox[2]) / 2.0 < cut_x]
            r_row = [b for b in rws if b not in crossing and (b.bbox[0] + b.bbox[2]) / 2.0 >= cut_x]
            if l_row and r_row:
                gap = min(b.bbox[0] for b in r_row) - max(b.bbox[2] for b in l_row)
                dual_gaps.append(gap)

        if len(dual_gaps) < 3:
            continue
        if (n_rows - row_crossings) / n_rows < 0.70:
            continue
        dual_gaps.sort()
        med_gap = dual_gaps[len(dual_gaps) // 2]
        if med_gap < min_gutter:
            continue

        balance = min(len(left_blks), len(right_blks)) / max(len(left_blks), len(right_blks))
        score_key = (
            1 if not crossing else 0,
            round(med_gap, 1),
            len(dual_gaps),
            balance,
        )
        if best is None or score_key > best[0]:
            best = (score_key, cut_x, med_gap, len(crossing))

    if best is None:
        return None
    return best[1], best[2], best[3]


def _xy_cut(
    group: Sequence[TextBlock],
    page_x0: float,
    page_x1: float,
    body_fs: float,
    depth: int = 0,
    span_rects: Sequence[_BBox] | None = None,
) -> tuple[list[TextBlock], bool]:
    """Recursively order ``group`` via spanning Y-bands then vertical X-gutters."""
    if len(group) < 6 or depth >= 8:
        return _sort_leaf(group), False

    gx0 = min(b.bbox[0] for b in group)
    gx1 = max(b.bbox[2] for b in group)
    gw = gx1 - gx0
    page_w = max(page_x1 - page_x0, gw, 1.0)
    if gw <= 1.0:
        return _sort_leaf(group), False

    # Step A: split around wide horizontal spanning blocks/tables first
    bands = _split_horizontal_bands(group, gw, span_rects=span_rects)
    if bands is not None:
        out: list[TextBlock] = []
        any_xcut = False
        for band in bands:
            # Avoid re-splitting the exact inside of a spanning table band
            sub_spans = None if len(bands) > 1 and any(r[1] <= band[0].bbox[1] and band[-1].bbox[3] <= r[3] for r in (span_rects or ())) else span_rects
            sub_ord, sub_x = _xy_cut(band, page_x0, page_x1, body_fs, depth + 1, span_rects=sub_spans)
            out.extend(sub_ord)
            any_xcut = any_xcut or sub_x
        return out, any_xcut

    # Step B: find valid vertical column gutter
    gutter = _best_vertical_gutter(group, gx0, gx1, body_fs)
    if gutter is None:
        return _sort_leaf(group), False

    cut_x, _, n_cross = gutter
    crossing = [b for b in group if b.bbox[0] < cut_x - 3.0 and b.bbox[2] > cut_x + 3.0] if n_cross else []
    if crossing:
        # Promote gutter-crossing blocks into explicit horizontal separators and re-band
        cy_sorted = sorted(crossing, key=lambda b: (b.bbox[1], b.bbox[0]))
        sbands: list[tuple[float, float]] = []
        for b in cy_sorted:
            y0, y1 = b.bbox[1] - 1.5, b.bbox[3] + 1.5
            if sbands and y0 <= sbands[-1][1] + 2.0:
                sbands[-1] = (sbands[-1][0], max(sbands[-1][1], y1))
            else:
                sbands.append((y0, y1))
        slots: list[list[TextBlock]] = [[] for _ in range(2 * len(sbands) + 1)]
        for b in group:
            cy = (b.bbox[1] + b.bbox[3]) / 2.0
            placed = False
            for k, (sy0, sy1) in enumerate(sbands):
                if cy < sy0:
                    slots[2 * k].append(b)
                    placed = True
                    break
                if cy <= sy1:
                    slots[2 * k + 1].append(b)
                    placed = True
                    break
            if not placed:
                slots[2 * len(sbands)].append(b)
        non_empty = [s for s in slots if s]
        if len(non_empty) >= 2:
            out_bands: list[TextBlock] = []
            any_x = False
            for slot in non_empty:
                sub_ord, sub_x = _xy_cut(slot, page_x0, page_x1, body_fs, depth + 1)
                out_bands.extend(sub_ord)
                any_x = any_x or sub_x
            return out_bands, any_x

    left = [b for b in group if (b.bbox[0] + b.bbox[2]) / 2.0 < cut_x]
    right = [b for b in group if (b.bbox[0] + b.bbox[2]) / 2.0 >= cut_x]
    left_ord, _ = _xy_cut(left, page_x0, page_x1, body_fs, depth + 1)
    right_ord, right_has_xcut = _xy_cut(right, page_x0, page_x1, body_fs, depth + 1)

    # Asymmetric left margin sidebar: main body (>=45% width, no further splits) precedes narrow sidebar (<35%)
    left_w = (max(b.bbox[2] for b in left) - min(b.bbox[0] for b in left)) if left else 0.0
    right_w = (max(b.bbox[2] for b in right) - min(b.bbox[0] for b in right)) if right else 0.0
    l_words = sum(len(b.text.split()) for b in left)
    r_words = sum(len(b.text.split()) for b in right)
    if (
        not right_has_xcut
        and left_w < 0.35 * page_w
        and right_w >= 0.45 * page_w
        and l_words < 0.55 * max(r_words, 1)
    ):
        return right_ord + left_ord, True

    return left_ord + right_ord, True


def order_blocks(
    blocks: Sequence[TextBlock],
    *,
    page_width: float | None = None,
    page_height: float | None = None,
    table_rects: Sequence[_BBox] | None = None,
    exclude_tables: bool = False,
    span_rects: Sequence[_BBox] | None = None,
) -> list[TextBlock]:
    """Reconstruct 2D reading order across ``blocks`` using recursive XY-Cut."""
    blks = list(blocks)
    if exclude_tables and table_rects:
        blks = [b for b in blks if not block_in_rects(b.bbox, table_rects, threshold=0.60)]
    if len(blks) <= 1:
        return blks

    eff_spans = span_rects if span_rects is not None else (table_rects if not exclude_tables else None)
    min_x = min(b.bbox[0] for b in blks)
    max_x = max(b.bbox[2] for b in blks)
    page_x0 = 0.0 if page_width else min_x
    page_x1 = float(page_width) if page_width else max_x
    body_fs = _body_font_size(blks)

    # Trim extreme running page headers/footers when page_height is provided so they frame bands cleanly
    if page_height and page_height > 0:
        top_y = 0.05 * page_height
        bot_y = 0.95 * page_height
        top_b = [b for b in blks if b.bbox[3] <= top_y]
        bot_b = [b for b in blks if b.bbox[1] >= bot_y]
        mid_b = [b for b in blks if b.bbox[3] > top_y and b.bbox[1] < bot_y]
        if mid_b and (top_b or bot_b):
            mid_ord, _ = _xy_cut(mid_b, page_x0, page_x1, body_fs, depth=0, span_rects=eff_spans)
            return _sort_leaf(top_b) + mid_ord + _sort_leaf(bot_b)

    ordered, _ = _xy_cut(blks, page_x0, page_x1, body_fs, depth=0, span_rects=eff_spans)
    return ordered


def classify_layout(
    blocks: Sequence[TextBlock],
    *,
    page_width: float | None = None,
    page_height: float | None = None,
) -> str:
    """Classify a page's spatial layout geometry without domain heuristics."""
    if len(blocks) < 6:
        return "single"
    min_x = min(b.bbox[0] for b in blocks)
    max_x = max(b.bbox[2] for b in blocks)
    pw = float(page_width) if page_width else max(max_x - min_x, 1.0)
    body_fs = _body_font_size(blocks)
    mid = blocks
    if page_height and page_height > 0:
        top_y, bot_y = 0.05 * page_height, 0.95 * page_height
        trimmed = [b for b in blocks if b.bbox[3] > top_y and b.bbox[1] < bot_y]
        if len(trimmed) >= 6:
            mid = trimmed
    bands = _split_horizontal_bands(mid, max(max_x - min_x, 1.0))
    groups = bands if bands is not None else [list(mid)]

    max_cols = 1
    saw_sidebar = False
    for grp in groups:
        if len(grp) < 6:
            continue
        gx0 = min(b.bbox[0] for b in grp)
        gx1 = max(b.bbox[2] for b in grp)
        gut = _best_vertical_gutter(grp, gx0, gx1, body_fs)
        if gut is None:
            continue
        cut_x, _, _ = gut
        left = [b for b in grp if (b.bbox[0] + b.bbox[2]) / 2.0 < cut_x]
        right = [b for b in grp if (b.bbox[0] + b.bbox[2]) / 2.0 >= cut_x]
        lw = (max(b.bbox[2] for b in left) - min(b.bbox[0] for b in left)) if left else 0.0
        rw = (max(b.bbox[2] for b in right) - min(b.bbox[0] for b in right)) if right else 0.0
        r_gut = _best_vertical_gutter(right, min(b.bbox[0] for b in right), max(b.bbox[2] for b in right), body_fs) if len(right) >= 6 else None
        l_gut = _best_vertical_gutter(left, min(b.bbox[0] for b in left), max(b.bbox[2] for b in left), body_fs) if len(left) >= 6 else None
        cols = 1 + (2 if r_gut else 1) + (1 if l_gut else 0)
        max_cols = max(max_cols, cols)
        if not r_gut and not l_gut and ((lw < 0.35 * pw and rw >= 0.45 * pw) or (rw < 0.35 * pw and lw >= 0.45 * pw)):
            saw_sidebar = True

    if bands is not None and max_cols >= 2:
        return f"banded-{max_cols}col"
    if saw_sidebar:
        return "sidebar"
    if max_cols >= 3:
        return f"columns-{max_cols}"
    if max_cols == 2:
        return "columns-2"
    return "single"
