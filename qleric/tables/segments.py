"""Whitespace table segmentation from word positions. Pure: no fitz import.

Takes (x0, y0, x1, y1, text, ...) word tuples, returns Table objects with
headers/rows and no cell rects (bboxes unavailable without rulings).
Columns tile the row width at header-group midpoints, so wide body text
still assigns. A block opens at a header-quality row (2+ gap-separated
groups); a wide y-gap splits stacked tables. A col0 single-column line with
3+ words buffers as a wrap and adopts into the nearest body row's
description (previous wins ties; never across a split without adjacency).
Shorter 1-col lines are dropped. Top/bottom 5% bands never join. Empty
rows are skipped, never ending a block."""
from __future__ import annotations

from statistics import median

from ..ingest.types import Table

_Y_GAP = 3.0  # new visual row past this baseline gap (mirrors columns._lines)
_X_GAP = 12.0  # new column past this horizontal gap (inter-word gaps stay < font size)
_BAND = 0.05  # page top/bottom fraction excluded as furniture (mirrors columns._BAND)
_GAP_FLOOR = 40.0  # gap-split floor before pitch history exists: above the
  # widest observed in-table gap (38pt orphan header-to-body) and below the
  # narrowest stacked-table gap (50pt decoy corpus). Decathlon rows run 27-28.
_GAP_MULT = 1.8  # split past this multiple of the running median pitch


def _word_rows(words: list[tuple]) -> list[list[tuple]]:
    """Group words into visual rows by baseline gap; words x-sorted per row."""
    rows, cur, cy = [], [], None
    for wd in sorted(words, key=lambda wd: (wd[1], wd[0])):
        if cy is None or wd[1] - cy > _Y_GAP:
            if cur:
                rows.append(sorted(cur, key=lambda w: w[0]))
            cur, cy = [wd], wd[1]
        else:
            cur.append(wd)
    if cur:
        rows.append(sorted(cur, key=lambda w: w[0]))
    return rows


def _xgroups(row: list[tuple]) -> list[list[tuple]]:
    """Split a row into gap-separated word groups."""
    groups, cur, px = [], [], None
    for wd in row:
        if px is None or wd[0] - px > _X_GAP:
            if cur:
                groups.append(cur)
            cur = [wd]
        else:
            cur.append(wd)
        px = wd[2]
    if cur:
        groups.append(cur)
    return groups


def _tile(groups: list[list[tuple]]) -> list[tuple[float, float]]:
    """Partition the row width at group midpoints: every word lands somewhere."""
    mids = [(groups[i][-1][2] + groups[i + 1][0][0]) / 2 for i in range(len(groups) - 1)]
    bounds = [0.0] + mids + [float("inf")]
    return list(zip(bounds, bounds[1:]))


def find_word_tables_region(words: list[tuple], top: float, bottom: float,
                            page_number: int, page_height: float) -> list["Table"]:
    """Whitespace tables within a y-band: filter words, delegate to blocks."""
    inband = [w for w in words if top <= w[1] < bottom]
    return find_word_tables(inband, page_number, page_height)


def _rect_band(flat) -> tuple[float, float] | None:
    """Y-extent of flat cell rects: (min y0, max y1). None if unparseable."""
    items: list = []
    for c in flat or []:
        if (isinstance(c, (list, tuple)) and (len(c) != 4 or not all(isinstance(v, (int, float)) for v in c))):
            items.extend(c)  # grouped row: flatten one level
        else:
            items.append(c)
    ys = []
    for c in items:
        try:
            v = [c.x0, c.y0, c.x1, c.y1] if hasattr(c, "x0") else [float(x) for x in c]
        except Exception:
            continue
        if len(v) == 4:
            ys += [v[1], v[3]]
    return (min(ys), max(ys)) if ys else None


def _rows_from_rects(flat: list, n_data: int) -> list[list[list[float]]]:
    """Group flat cell rects into per-row rects, header stripped.

    Order-agnostic: fitz yields column-major here (row-major or grouped
    elsewhere), so cluster by y-band instead of trusting incoming order.
    n_data counts header + body rows from the extracted text grid.
    Returns [] when the count doesn't reconcile: absent boxes beat wrong ones.
    """
    items: list = []
    for c in flat or []:
        if (isinstance(c, (list, tuple)) and (len(c) != 4 or not all(isinstance(v, (int, float)) for v in c))):
            items.extend(c)  # grouped row: flatten one level
        else:
            items.append(c)
    rs = []
    for c in items:
        try:
            r = [c.x0, c.y0, c.x1, c.y1] if hasattr(c, "x0") else [float(v) for v in c]
        except Exception:
            continue
        if len(r) == 4:
            rs.append(r)
    if not rs or n_data < 1:
        return []
    rs.sort(key=lambda r: (r[1], r[0]))
    rows, cur, cy = [], [], None
    for r in rs:
        if cy is None or r[1] - cy > _Y_GAP:
            if cur:
                rows.append(sorted(cur, key=lambda q: q[0]))
            cur, cy = [r], r[1]
        else:
            cur.append(r)
    if cur:
        rows.append(sorted(cur, key=lambda q: q[0]))
    if len(rows) == n_data and n_data > 1:
        return rows[1:]  # header row present: strip it
    if len(rows) == n_data - 1:
        return rows  # no header row present
    return []


def _assign(words: list[tuple], cols: list[tuple[float, float]]) -> list[str]:
    """Place each word in its column by x-center overlap; join per column."""
    cells = [[] for _ in cols]
    for wd in words:
        cx = (wd[0] + wd[2]) / 2
        for i, (x0, x1) in enumerate(cols):
            if x0 - 2.0 <= cx <= x1 + 2.0:
                cells[i].append(wd[4])
                break
    return [" ".join(c) for c in cells]


def find_word_tables(words: list[tuple], page_number: int, page_height: float) -> list[Table]:
    """Segment whitespace tables: header-anchored blocks from word positions."""
    lo, hi = _BAND * page_height, (1.0 - _BAND) * page_height
    tables: list[Table] = []
    cols: list[tuple[float, float]] | None = None
    head: list[str] = []
    body: list[list[str]] = []
    pitches: list[float] = []
    last_y: float | None = None
    last_body_y: float | None = None
    pending: list[str] = []  # buffered col0 wrap words awaiting a body row
    pending_y: float | None = None

    def close() -> None:
        if cols is not None and body:
            tables.append(Table(page_number=page_number, headers=head, rows=body))
        pending.clear()

    def pitch_limit() -> float:
        if len(pitches) < 2:
            return _GAP_FLOOR
        return max(_GAP_FLOOR, _GAP_MULT * median(pitches))

    for row in _word_rows(words):
        if not row:
            continue  # empty line: skip, never ends
        y = row[0][1]
        if y < lo or y > hi:
            continue  # bands: skip, never end
        groups = _xgroups(row)
        if cols is None:
            if len(groups) >= 2:
                cols = _tile(groups)
                head = [" ".join(wd[4] for wd in g) for g in groups]
                body, pitches, last_y = [], [], y
            continue
        gap = y - last_y if last_y is not None else 0.0
        if gap > pitch_limit() and len(groups) >= 2:
            if pending and len(pending) > 2 and body and (pending_y - last_body_y) <= pitch_limit():
                body[-1][0] = (body[-1][0] + " " + " ".join(pending)).strip()
            close()  # stacked table: split, row re-opens below
            cols = _tile(groups)
            head = [" ".join(wd[4] for wd in g) for g in groups]
            body, pitches, last_y = [], [], y
            pending.clear()
            pending_y = None
            continue
        cells = _assign(row, cols)
        filled = [i for i, c in enumerate(cells) if c]
        if len(filled) == 1:
            last_y = y
            if filled[0] == 0:
                pending.extend(cells[0].split())  # col0 wrap: buffer for adoption
                pending_y = y
            continue
        if pending and len(pending) > 2:
            d_prev = pending_y - last_body_y if last_body_y is not None else float("inf")
            d_next = y - pending_y if pending_y is not None else float("inf")
            if min(d_prev, d_next) <= pitch_limit():
                text = " ".join(pending)
                if d_prev <= d_next and body:
                    body[-1][0] = (body[-1][0] + " " + text).strip()
                else:
                    cells[0] = (text + " " + cells[0]).strip()
        pending.clear()
        pending_y = None
        if last_y is not None:
            pitches.append(y - last_y)
        last_y = y
        last_body_y = y
        body.append(cells)
    close()
    return tables
