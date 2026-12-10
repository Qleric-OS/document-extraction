"""Pure-vector drawing inventory, struck-span detection, and region clustering.

Stdlib only at import time. ``fitz`` stays quarantined inside the ``page_*``
and ``detect_*`` helpers (lazy import per call) so ``import qleric.ingest``
never pulls vector work in and normal ingest pays zero overhead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

STRIKE_TOP_FRAC = 0.30
STRIKE_BOT_FRAC = 0.72
STRIKE_COVERAGE = 0.75
UNDERLINE_ABOVE_PT = 1.5
UNDERLINE_BELOW_PT = 3.0
MAX_DRAWINGS_PER_PAGE = 2500
CLUSTER_EPS_PT = 14.0
CHECKBOX_MIN_PT = 6.0
CHECKBOX_MAX_PT = 28.0
SIGNATURE_MIN_LEN_PT = 80.0
SIGNATURE_MAX_THICK_PT = 24.0
CHART_MIN_DRAWINGS = 4
CHART_MIN_W_PT = 80.0
CHART_MIN_H_PT = 50.0


@dataclass(frozen=True)
class VisualRegion:
    """One non-table vector cluster worth a surgical VLM crop."""

    page_number: int
    bbox: tuple[float, float, float, float]
    kind: str  # checkbox | signature | chart | vector
    drawing_count: int = 1
    source: str = "vector"
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": int(self.page_number),
            "bbox": [float(v) for v in self.bbox],
            "kind": str(self.kind),
            "drawing_count": int(self.drawing_count),
            "source": str(self.source),
            "score": float(self.score),
        }


def _pt_xy(p: Any) -> tuple[float, float] | None:
    try:
        if hasattr(p, "x") and hasattr(p, "y"):
            return float(p.x), float(p.y)
    except Exception:
        return None
    try:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return float(p[0]), float(p[1])
    except Exception:
        return None
    return None


def _rect_xy(r: Any) -> tuple[float, float, float, float] | None:
    try:
        if hasattr(r, "x0") and hasattr(r, "y0"):
            return float(r.x0), float(r.y0), float(r.x1), float(r.y1)
    except Exception:
        pass
    try:
        if hasattr(r, "rect"):
            return _rect_xy(r.rect)
    except Exception:
        pass
    try:
        if isinstance(r, (list, tuple)) and len(r) >= 4:
            return float(r[0]), float(r[1]), float(r[2]), float(r[3])
    except Exception:
        return None
    return None


def _drawing_bbox(d: Any) -> tuple[float, float, float, float] | None:
    if isinstance(d, dict):
        for key in ("rect", "bbox", "box"):
            if key in d:
                box = _rect_xy(d.get(key))
                if box is not None:
                    return box
        # Fall back to union of line/rect items.
        xs: list[float] = []
        ys: list[float] = []
        for it in d.get("items", ()) or ():
            if not isinstance(it, (list, tuple)) or not it:
                continue
            op = str(it[0]).lower() if len(it) > 0 else ""
            if op == "l" and len(it) >= 3:
                a, b = _pt_xy(it[1]), _pt_xy(it[2])
                if a and b:
                    xs += [a[0], b[0]]
                    ys += [a[1], b[1]]
            elif op in ("re", "qu") and len(it) >= 2:
                box = _rect_xy(it[1])
                if box is not None:
                    xs += [box[0], box[2]]
                    ys += [box[1], box[3]]
        if xs and ys:
            return (min(xs), min(ys), max(xs), max(ys))
        return None
    return _rect_xy(d)


def _drawing_width(d: Any) -> float:
    if isinstance(d, dict):
        try:
            w = float(d.get("width", 1.0) or 1.0)
            return w if w > 0 else 1.0
        except Exception:
            return 1.0
    return 1.0


def extract_hstrokes(drawings: Sequence[Any]) -> list[dict[str, Any]]:
    """Flatten raw drawings into horizontal stroke segments for strike tests.

    Accepts fitz drawing dicts as well as plain test doubles
    (``{"x0","x1","y"}`` passthrough, ``{"items":[("l",(x0,y0),(x1,y1))]}``).
    """
    strokes: list[dict[str, Any]] = []
    for d in drawings or ():
        if isinstance(d, dict) and {"x0", "x1", "y"} <= set(d.keys()):
            try:
                x0, x1, y = float(d["x0"]), float(d["x1"]), float(d["y"])
            except Exception:
                continue
            if x1 < x0:
                x0, x1 = x1, x0
            try:
                th = float(d.get("thickness", d.get("width", 1.0)) or 1.0)
            except Exception:
                th = 1.0
            strokes.append({"x0": x0, "x1": x1, "y": y,
                            "thickness": th if th > 0 else 1.0,
                            "bbox": [x0, y - th / 2.0, x1, y + th / 2.0],
                            "kind": str(d.get("kind", "line"))})
            continue
        if not isinstance(d, dict):
            continue
        width = _drawing_width(d)
        for it in d.get("items", ()) or ():
            if not isinstance(it, (list, tuple)) or not it:
                continue
            op = str(it[0]).lower() if len(it) > 0 else ""
            if op == "l" and len(it) >= 3:
                a, b = _pt_xy(it[1]), _pt_xy(it[2])
                if a is None or b is None:
                    continue
                dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
                if dx <= 0.5:
                    continue
                if dy > max(1.5, width + 0.75):
                    continue
                x0, x1 = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
                y = 0.5 * (a[1] + b[1])
                strokes.append({"x0": float(x0), "x1": float(x1), "y": float(y),
                                "thickness": float(width),
                                "bbox": [float(x0), float(y - width / 2.0),
                                         float(x1), float(y + width / 2.0)],
                                "kind": "line"})
            elif op == "re" and len(it) >= 2:
                box = _rect_xy(it[1])
                if box is None:
                    continue
                rx0, ry0, rx1, ry1 = box
                w, h = abs(rx1 - rx0), abs(ry1 - ry0)
                if w <= 0.5:
                    continue
                # Thin horizontal rectangle (strike/underline rule).
                if h <= max(3.5, width * 2.0 + 1.0):
                    y = 0.5 * (ry0 + ry1)
                    strokes.append({"x0": float(min(rx0, rx1)), "x1": float(max(rx0, rx1)),
                                    "y": float(y), "thickness": float(max(h, width)),
                                    "bbox": [float(min(rx0, rx1)), float(min(ry0, ry1)),
                                             float(max(rx0, rx1)), float(max(ry0, ry1))],
                                    "kind": "rect"})
            elif op == "qu" and len(it) >= 2:
                box = _rect_xy(it[1])
                if box is None:
                    continue
                rx0, ry0, rx1, ry1 = box
                w, h = abs(rx1 - rx0), abs(ry1 - ry0)
                if w > 0.5 and h <= max(3.5, width * 2.0 + 1.0):
                    y = 0.5 * (ry0 + ry1)
                    strokes.append({"x0": float(min(rx0, rx1)), "x1": float(max(rx0, rx1)),
                                    "y": float(y), "thickness": float(max(h, width)),
                                    "bbox": [float(min(rx0, rx1)), float(min(ry0, ry1)),
                                             float(max(rx0, rx1)), float(max(ry0, ry1))],
                                    "kind": "quad"})
    return strokes


def _word_box(w: Any) -> tuple[float, float, float, float] | None:
    if hasattr(w, "bbox"):
        try:
            bb = w.bbox  # TextBlock
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                return float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        except Exception:
            return None
    if isinstance(w, dict):
        for key in ("bbox", "box", "rect"):
            if key in w:
                box = _rect_xy(w.get(key))
                if box is not None:
                    return box
        if {"x0", "y0", "x1", "y1"} <= set(w.keys()):
            try:
                return float(w["x0"]), float(w["y0"]), float(w["x1"]), float(w["y1"])
            except Exception:
                return None
        return None
    if isinstance(w, (list, tuple)) and len(w) >= 4:
        try:
            return float(w[0]), float(w[1]), float(w[2]), float(w[3])
        except Exception:
            return None
    return None


def _word_text(w: Any) -> str:
    if hasattr(w, "text"):
        try:
            return str(w.text or "")
        except Exception:
            return ""
    if isinstance(w, dict):
        for key in ("text", "word", "value"):
            if key in w and w[key] is not None:
                return str(w[key])
        return ""
    if isinstance(w, (list, tuple)) and len(w) >= 5 and isinstance(w[4], str):
        return w[4]
    return ""


def _union_coverage(word_x0: float, word_x1: float, intervals: list[tuple[float, float]]) -> float:
    if word_x1 <= word_x0 or not intervals:
        return 0.0
    clipped = sorted((max(a, word_x0), min(b, word_x1)) for a, b in intervals
                     if min(b, word_x1) > max(a, word_x0))
    if not clipped:
        return 0.0
    total = 0.0
    cur0, cur1 = clipped[0]
    for a, b in clipped[1:]:
        if a <= cur1:
            cur1 = max(cur1, b)
        else:
            total += cur1 - cur0
            cur0, cur1 = a, b
    total += cur1 - cur0
    return total / (word_x1 - word_x0)


def struck_coverage(word_bbox: Sequence[float], strokes: Sequence[dict[str, Any]],
                    *, top_frac: float = STRIKE_TOP_FRAC,
                    bot_frac: float = STRIKE_BOT_FRAC) -> float:
    """Union horizontal coverage of mid-band strokes over one word box."""
    try:
        x0, y0, x1, y1 = float(word_bbox[0]), float(word_bbox[1]), float(word_bbox[2]), float(word_bbox[3])
    except Exception:
        return 0.0
    h = y1 - y0
    if h <= 0 or x1 <= x0:
        return 0.0
    band_top = y0 + top_frac * h
    band_bot = y0 + bot_frac * h
    intervals: list[tuple[float, float]] = []
    for s in strokes or ():
        try:
            sx0, sx1, sy = float(s["x0"]), float(s["x1"]), float(s["y"])
            th = float(s.get("thickness", 1.0) or 1.0)
        except Exception:
            continue
        if sx1 < sx0:
            sx0, sx1 = sx1, sx0
        seg_top, seg_bot = sy - th / 2.0, sy + th / 2.0
        if seg_bot < band_top or seg_top > band_bot:
            continue
        intervals.append((sx0, sx1))
    return _union_coverage(x0, x1, intervals)


def is_struck(word_bbox: Sequence[float], strokes: Sequence[dict[str, Any]],
              *, coverage: float = STRIKE_COVERAGE,
              top_frac: float = STRIKE_TOP_FRAC,
              bot_frac: float = STRIKE_BOT_FRAC) -> bool:
    """True when mid-band stroke coverage reaches ``coverage`` of word width."""
    return struck_coverage(word_bbox, strokes, top_frac=top_frac, bot_frac=bot_frac) >= coverage


def is_word_struck(word_bbox: Sequence[float], strokes: Sequence[dict[str, Any]],
                   **kw: Any) -> bool:
    return is_struck(word_bbox, strokes, **kw)


def underline_coverage(word_bbox: Sequence[float], strokes: Sequence[dict[str, Any]],
                       *, above_pt: float = UNDERLINE_ABOVE_PT,
                       below_pt: float = UNDERLINE_BELOW_PT) -> float:
    """Union horizontal coverage of baseline-rule strokes under one word box."""
    try:
        x0, _y0, x1, y1 = float(word_bbox[0]), float(word_bbox[1]), float(word_bbox[2]), float(word_bbox[3])
    except Exception:
        return 0.0
    if x1 <= x0:
        return 0.0
    band_top = y1 - above_pt
    band_bot = y1 + below_pt
    intervals: list[tuple[float, float]] = []
    for s in strokes or ():
        try:
            sx0, sx1, sy = float(s["x0"]), float(s["x1"]), float(s["y"])
            th = float(s.get("thickness", 1.0) or 1.0)
        except Exception:
            continue
        if sx1 < sx0:
            sx0, sx1 = sx1, sx0
        seg_top, seg_bot = sy - th / 2.0, sy + th / 2.0
        if seg_bot < band_top or seg_top > band_bot:
            continue
        intervals.append((sx0, sx1))
    return _union_coverage(x0, x1, intervals)


def is_underline(word_bbox: Sequence[float], strokes: Sequence[dict[str, Any]],
                 *, coverage: float = 0.5) -> bool:
    return underline_coverage(word_bbox, strokes) >= coverage


def detect_struck_words(words: Sequence[Any], drawings_or_strokes: Sequence[Any],
                        *, coverage: float = STRIKE_COVERAGE,
                        top_frac: float = STRIKE_TOP_FRAC,
                        bot_frac: float = STRIKE_BOT_FRAC) -> list[dict[str, Any]]:
    """Flag struck words. Returns [{index, bbox, text, coverage}] for hits."""
    strokes = (list(drawings_or_strokes) if drawings_or_strokes and isinstance(drawings_or_strokes[0], dict)
               and {"x0", "x1", "y"} <= set(drawings_or_strokes[0].keys())
               else extract_hstrokes(drawings_or_strokes))
    out: list[dict[str, Any]] = []
    for idx, w in enumerate(words or ()):
        box = _word_box(w)
        if box is None:
            continue
        cov = struck_coverage(box, strokes, top_frac=top_frac, bot_frac=bot_frac)
        if cov >= coverage:
            out.append({"index": idx, "bbox": [float(v) for v in box],
                        "text": _word_text(w), "coverage": round(float(cov), 4)})
    return out


def find_struck_words(words: Sequence[Any], drawings_or_strokes: Sequence[Any],
                      **kw: Any) -> list[dict[str, Any]]:
    return detect_struck_words(words, drawings_or_strokes, **kw)


def detect_struck_blocks(blocks: Sequence[Any], drawings_or_strokes: Sequence[Any],
                         **kw: Any) -> list[dict[str, Any]]:
    return detect_struck_words(blocks, drawings_or_strokes, **kw)


def find_struck_blocks(blocks: Sequence[Any], drawings_or_strokes: Sequence[Any],
                       **kw: Any) -> list[dict[str, Any]]:
    return detect_struck_words(blocks, drawings_or_strokes, **kw)


def struck_word_indices(words: Sequence[Any], drawings_or_strokes: Sequence[Any],
                        **kw: Any) -> set[int]:
    return {hit["index"] for hit in detect_struck_words(words, drawings_or_strokes, **kw)}


# --- region clustering ------------------------------------------------------


def _boxes_overlap(a: Sequence[float], b: Sequence[float], eps: float) -> bool:
    return not (a[2] + eps < b[0] or b[2] + eps < a[0] or a[3] + eps < b[1] or b[3] + eps < a[1])


def _center_inside(box: Sequence[float], outer: Sequence[float], pad: float = 2.0) -> bool:
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def cluster_drawings(drawings: Sequence[Any], *,
                     eps: float = CLUSTER_EPS_PT,
                     table_rects: Sequence[Sequence[float]] | None = None,
                     page_rect: Sequence[float] | None = None) -> list[list[int]]:
    """Union-find spatial clusters over drawing bboxes (table + border filtered)."""
    raw_boxes: list[tuple[float, float, float, float] | None] = [_drawing_bbox(d) for d in (drawings or ())]
    boxes: list[tuple[float, float, float, float] | None] = []
    for d, box in zip((drawings or ()), raw_boxes):
        if box is None:
            boxes.append(None)
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except Exception:
            boxes.append(None)
            continue
        # Horizontal/vertical rules report zero-height/width rects; inflate by
        # stroke width so they cluster and classify instead of vanishing.
        try:
            w0 = _drawing_width(d)
        except Exception:
            w0 = 1.0
        pad = max(0.6, float(w0) / 2.0 + 0.25)
        if x1 <= x0:
            x0, x1 = x0 - pad, x0 + pad
        if y1 <= y0:
            y0, y1 = y0 - pad, y0 + pad
        boxes.append((x0, y0, x1, y1))
    page_area = 0.0
    if page_rect is not None and len(page_rect) == 4:
        try:
            page_area = max(0.0, float(page_rect[2]) - float(page_rect[0])) * max(0.0, float(page_rect[3]) - float(page_rect[1]))
        except Exception:
            page_area = 0.0
    keep: list[int] = []
    for i, box in enumerate(boxes):
        if box is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 <= x0 or y1 <= y0:
            continue
        w, h = x1 - x0, y1 - y0
        if w < 1.0 and h < 1.0:
            continue
        if page_area > 0 and (w * h) / page_area > 0.85 and w > 200 and h > 200:
            continue  # full-page border wash
        if table_rects:
            skip = False
            for tr in table_rects:
                try:
                    if len(tr) == 4 and _center_inside((x0, y0, x1, y1), tr):
                        skip = True
                        break
                except Exception:
                    continue
            if skip:
                continue
        keep.append(i)
    parent = {i: i for i in keep}

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for ii, a in enumerate(keep):
        ba = boxes[a]
        assert ba is not None
        for b in keep[ii + 1:]:
            bb = boxes[b]
            assert bb is not None
            if _boxes_overlap(ba, bb, eps):
                _union(a, b)
    groups: dict[int, list[int]] = {}
    for i in keep:
        groups.setdefault(_find(i), []).append(i)
    return list(groups.values())


def classify_cluster(cluster_bbox: Sequence[float], members: Sequence[Any],
                     drawings: Sequence[Any] | None = None) -> str:
    """Kind label for one drawing cluster: checkbox | signature | chart | vector."""
    try:
        x0, y0, x1, y1 = (float(v) for v in cluster_bbox)
    except Exception:
        return "vector"
    w, h = x1 - x0, y1 - y0
    # Thin rules inflate to ~1pt during clustering; treat sub-pt as thin, not empty.
    if w <= 0:
        return "vector"
    if h <= 0:
        h = 1.0
    n = len(members)
    aspect = w / h if h > 0 else 99.0
    # Small square path box (optionally with a tick inside).
    if (CHECKBOX_MIN_PT <= w <= 34.0 and CHECKBOX_MIN_PT <= h <= 34.0
            and 0.60 <= aspect <= 1.67 and n <= 6):
        return "checkbox"
    # Baseline rule stroke: long thin horizontal run.
    if w >= SIGNATURE_MIN_LEN_PT and h <= SIGNATURE_MAX_THICK_PT and n <= 4:
        return "signature"
    # Dense multi-bar / axis cluster.
    if n >= CHART_MIN_DRAWINGS and w >= CHART_MIN_W_PT and h >= CHART_MIN_H_PT:
        return "chart"
    if n >= 7 and w >= 60.0 and h >= 40.0:
        return "chart"
    return "vector"


def vector_regions_for_drawings(drawings: Sequence[Any], page_number: int, *,
                                page_rect: Sequence[float] | None = None,
                                table_rects: Sequence[Sequence[float]] | None = None,
                                words: Sequence[Any] | None = None,
                                min_side_pt: float = 6.0) -> list[dict[str, Any]]:
    """Cluster non-table drawings into VisualRegion dicts (strike rules excluded)."""
    if drawings is None or len(drawings) == 0:
        return []
    if len(drawings) > MAX_DRAWINGS_PER_PAGE:
        return []
    # Exclude text strike/underline rules from region clustering when words known.
    excluded: set[int] = set()
    if words:
        strokes = extract_hstrokes(drawings)
        if strokes:
            boxes = [_word_box(w) for w in words]
            boxes = [b for b in boxes if b is not None]
            if boxes:
                # Map each stroke back to drawings that produced it via bbox overlap.
                for di, d in enumerate(drawings):
                    db = _drawing_bbox(d)
                    if db is None:
                        continue
                    dw = abs(db[2] - db[0])
                    dh = abs(db[3] - db[1])
                    if dw <= 0.5 or dh > 6.0:
                        continue  # only thin horizontal rules can be text rules
                    cy = 0.5 * (db[1] + db[3])
                    hits = 0
                    max_ww = 0.0
                    for wb in boxes:
                        try:
                            wx0, wy0, wx1, wy1 = (float(v) for v in wb)  # type: ignore[union-attr]
                        except Exception:
                            continue
                        wh = wy1 - wy0
                        if wh <= 0:
                            continue
                        strike_top, strike_bot = wy0 + STRIKE_TOP_FRAC * wh, wy0 + STRIKE_BOT_FRAC * wh
                        under_top, under_bot = wy1 - UNDERLINE_ABOVE_PT, wy1 + UNDERLINE_BELOW_PT
                        if not ((strike_top - 1.0 <= cy <= strike_bot + 1.0)
                                or (under_top - 1.0 <= cy <= under_bot + 1.0)):
                            continue
                        ww = max(1.0, wx1 - wx0)
                        ov = min(db[2], wx1) - max(db[0], wx0)
                        if ov >= 0.5 * ww:
                            hits += 1
                            max_ww = max(max_ww, ww)
                    # Short rules matching a word are text ink; very long rules
                    # spanning a chart axis are not, unless they cross a whole
                    # struck phrase (>=3 words on the band).
                    if hits >= 1 and (dw <= 4.0 * max_ww + 30.0 or hits >= 3):
                        excluded.add(di)
    kept = [d for i, d in enumerate(drawings) if i not in excluded]
    if not kept:
        return []
    # Remap table_rects filter + clustering on kept drawings.
    clusters = cluster_drawings(kept, table_rects=table_rects, page_rect=page_rect)
    out: list[dict[str, Any]] = []
    for members in clusters:
        raw = [(_drawing_bbox(kept[i]), kept[i]) for i in members]
        bbs: list[tuple[float, float, float, float]] = []
        for b, d in raw:
            if b is None:
                continue
            try:
                bx0, by0, bx1, by1 = (float(v) for v in b)
            except Exception:
                continue
            try:
                w0 = _drawing_width(d)
            except Exception:
                w0 = 1.0
            pad = max(0.6, float(w0) / 2.0 + 0.25)
            if bx1 <= bx0:
                bx0, bx1 = bx0 - pad, bx0 + pad
            if by1 <= by0:
                by0, by1 = by0 - pad, by0 + pad
            bbs.append((bx0, by0, bx1, by1))
        if not bbs:
            continue
        x0 = min(float(b[0]) for b in bbs)
        y0 = min(float(b[1]) for b in bbs)
        x1 = max(float(b[2]) for b in bbs)
        y1 = max(float(b[3]) for b in bbs)
        w, h = x1 - x0, y1 - y0
        kind = classify_cluster((x0, y0, x1, y1), members, kept)
        if kind == "vector":
            # Drop specks that can never ground a VLM crop; keep chart-ish density.
            if (w < 24.0 or h < 24.0) and len(members) < 3:
                continue
            if w < min_side_pt or h < min_side_pt:
                continue
        out.append(VisualRegion(page_number=int(page_number),
                                bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                                kind=kind, drawing_count=len(members)).to_dict())
    # Largest / most-drawing clusters first (stable).
    out.sort(key=lambda r: (-(r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]),
                            -r["drawing_count"], r["bbox"][1], r["bbox"][0]))
    return out


def cluster_vector_regions(drawings: Sequence[Any], page_number: int, **kw: Any) -> list[dict[str, Any]]:
    return vector_regions_for_drawings(drawings, page_number, **kw)


# --- fitz-quarantined page I/O -------------------------------------------------


def page_drawings(pdf_data: bytes, page_number: int, *,
                  max_drawings: int = MAX_DRAWINGS_PER_PAGE) -> tuple[list[Any], tuple[float, float, float, float] | None]:
    """Return (drawings, page_rect) for one PDF page. Empty when over cap."""
    import fitz  # noqa: PLC0415 - quarantined per import-closure contract

    doc = fitz.open(stream=pdf_data, filetype="pdf")
    try:
        if not (1 <= int(page_number) <= len(doc)):
            return [], None
        page = doc[int(page_number) - 1]
        try:
            rect = page.rect
            page_rect = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        except Exception:
            page_rect = None
        try:
            drawings = page.get_drawings()
        except Exception:
            return [], page_rect
        if drawings is None:
            return [], page_rect
        if len(drawings) > int(max_drawings):
            return [], page_rect
        return list(drawings), page_rect
    finally:
        doc.close()


def page_words(pdf_data: bytes, page_number: int) -> list[list[Any]]:
    """Return fitz ``page.get_text("words")`` rows for one PDF page."""
    import fitz  # noqa: PLC0415 - quarantined per import-closure contract

    doc = fitz.open(stream=pdf_data, filetype="pdf")
    try:
        if not (1 <= int(page_number) <= len(doc)):
            return []
        try:
            return list(doc[int(page_number) - 1].get_text("words") or ())
        except Exception:
            return []
    finally:
        doc.close()


def _doc_table_rects(doc: Any) -> dict[int, list[tuple[float, float, float, float]]]:
    out: dict[int, list[tuple[float, float, float, float]]] = {}
    try:
        tables = getattr(doc, "tables", None) or ()
    except Exception:
        return out
    for t in tables:
        try:
            pno = int(getattr(t, "page_number", 0) or 0)
        except Exception:
            continue
        rects: list[list[float]] = []
        try:
            for row in (getattr(t, "cells", None) or ()):
                for c in row or ():
                    if isinstance(c, (list, tuple)) and len(c) == 4:
                        rects.append(list(c))
            for c in (getattr(t, "header_cells", None) or ()):
                if isinstance(c, (list, tuple)) and len(c) == 4:
                    rects.append(list(c))
        except Exception:
            continue
        if rects:
            try:
                out.setdefault(pno, []).append((min(r[0] for r in rects), min(r[1] for r in rects),
                                                max(r[2] for r in rects), max(r[3] for r in rects)))
            except Exception:
                continue
    return out


def _doc_blocks_by_page(doc: Any) -> dict[int, list[Any]]:
    out: dict[int, list[Any]] = {}
    try:
        pages = getattr(doc, "pages", None) or ()
    except Exception:
        return out
    for p in pages:
        try:
            out[int(getattr(p, "number", 0) or 0)] = list(getattr(p, "blocks", None) or ())
        except Exception:
            continue
    return out


def detect_strikethroughs(pdf_data: bytes | None = None, doc: Any | None = None, *,
                           page_numbers: Sequence[int] | None = None,
                           coverage: float = STRIKE_COVERAGE,
                           fdoc: Any | None = None) -> list[dict[str, Any]]:
    """Flag struck words/blocks per page. Returns [{page_number, bbox, text, coverage}]."""
    import fitz  # noqa: PLC0415 - quarantined per import-closure contract

    targets: list[int]
    if page_numbers is not None:
        targets = [int(p) for p in page_numbers]
    elif doc is not None:
        try:
            targets = [int(p.number) for p in (getattr(doc, "pages", None) or ())]
        except Exception:
            targets = []
    else:
        targets = []
    own_outer = None
    if not targets:
        # Fall back to raw page count when no doc handle is supplied.
        if fdoc is not None:
            try:
                targets = list(range(1, len(fdoc) + 1))
            except Exception:
                targets = []
        elif pdf_data is not None:
            own_outer = fitz.open(stream=pdf_data, filetype="pdf")
            try:
                targets = list(range(1, len(own_outer) + 1))
            finally:
                own_outer.close()
                own_outer = None
    blocks_by_page = _doc_blocks_by_page(doc) if doc is not None else {}
    out: list[dict[str, Any]] = []
    own = None
    handle = fdoc
    if handle is None:
        if pdf_data is None:
            return []
        handle = own = fitz.open(stream=pdf_data, filetype="pdf")
    try:
        fdoc = handle
        for pno in targets:
            if not (1 <= pno <= len(fdoc)):
                continue
            page = fdoc[pno - 1]
            try:
                drawings = page.get_drawings()
            except Exception:
                drawings = []
            if not drawings or len(drawings) > MAX_DRAWINGS_PER_PAGE:
                continue
            strokes = extract_hstrokes(drawings)
            if not strokes:
                continue
            try:
                fitz_words: Sequence[Any] = list(page.get_text("words") or ())
            except Exception:
                fitz_words = ()
            block_words: Sequence[Any] = blocks_by_page.get(pno) or ()
            seen_texts: set[tuple[int, str]] = set()
            # Word-level first (partial-line strikes); block-level catches
            # whole-line rules that span multi-word TextBlocks.
            for words in (fitz_words, block_words):
                if not words:
                    continue
                for hit in detect_struck_words(words, strokes, coverage=coverage):
                    key = (int(pno), str(hit.get("text") or "") + str(hit.get("bbox")))
                    if key in seen_texts:
                        continue
                    seen_texts.add(key)
                    out.append({"page_number": int(pno), "bbox": hit["bbox"],
                                "text": hit.get("text", ""), "coverage": hit.get("coverage", 0.0)})
    finally:
        if own is not None:
            try:
                own.close()
            except Exception:
                pass
    return out


def find_struck_spans(pdf_data: bytes | None = None, doc: Any | None = None, **kw: Any) -> list[dict[str, Any]]:
    return detect_strikethroughs(pdf_data, doc, **kw)


def extract_vector_regions(pdf_data: bytes | None = None, doc: Any | None = None, *,
                            page_numbers: Sequence[int] | None = None,
                            fdoc: Any | None = None) -> list[dict[str, Any]]:
    """Cluster vector drawings per page into VisualRegion dicts (lazy, capped)."""
    import fitz  # noqa: PLC0415 - quarantined per import-closure contract

    targets: list[int]
    if page_numbers is not None:
        targets = [int(p) for p in page_numbers]
    elif doc is not None:
        try:
            targets = [int(p.number) for p in (getattr(doc, "pages", None) or ())]
        except Exception:
            targets = []
    else:
        targets = []
    if not targets:
        if fdoc is not None:
            try:
                targets = list(range(1, len(fdoc) + 1))
            except Exception:
                targets = []
        elif pdf_data is not None:
            tmp = fitz.open(stream=pdf_data, filetype="pdf")
            try:
                targets = list(range(1, len(tmp) + 1))
            finally:
                tmp.close()
    table_rects = _doc_table_rects(doc) if doc is not None else {}
    blocks_by_page = _doc_blocks_by_page(doc) if doc is not None else {}
    out: list[dict[str, Any]] = []
    own = None
    handle = fdoc
    if handle is None:
        if pdf_data is None:
            return []
        handle = own = fitz.open(stream=pdf_data, filetype="pdf")
    try:
        fdoc = handle
        for pno in targets:
            if not (1 <= pno <= len(fdoc)):
                continue
            page = fdoc[pno - 1]
            try:
                rect = page.rect
                page_rect = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            except Exception:
                page_rect = None
            try:
                drawings = page.get_drawings()
            except Exception:
                drawings = []
            if not drawings or len(drawings) > MAX_DRAWINGS_PER_PAGE:
                continue
            words: Sequence[Any] = blocks_by_page.get(pno) or ()
            if not words:
                try:
                    words = list(page.get_text("words") or ())
                except Exception:
                    words = ()
            out.extend(vector_regions_for_drawings(
                drawings, pno, page_rect=page_rect,
                table_rects=table_rects.get(pno), words=words or None))
    finally:
        if own is not None:
            try:
                own.close()
            except Exception:
                pass
    return out


def vector_regions_for_page(pdf_data: bytes, page_number: int, doc: Any | None = None,
                            **kw: Any) -> list[dict[str, Any]]:
    rects = _doc_table_rects(doc).get(int(page_number)) if doc is not None else None
    blocks = _doc_blocks_by_page(doc).get(int(page_number)) if doc is not None else None
    drawings, page_rect = page_drawings(pdf_data, page_number)
    if not drawings:
        return []
    words: Sequence[Any] | None = blocks or None
    if not words:
        words = page_words(pdf_data, page_number) or None
    return vector_regions_for_drawings(drawings, page_number, page_rect=page_rect,
                                       table_rects=rects, words=words, **kw)


__all__ = [
    "CHECKBOX_MAX_PT", "CHECKBOX_MIN_PT", "CHART_MIN_DRAWINGS", "CHART_MIN_H_PT",
    "CHART_MIN_W_PT", "CLUSTER_EPS_PT", "MAX_DRAWINGS_PER_PAGE",
    "SIGNATURE_MAX_THICK_PT", "SIGNATURE_MIN_LEN_PT", "STRIKE_BOT_FRAC",
    "STRIKE_COVERAGE", "STRIKE_TOP_FRAC", "UNDERLINE_ABOVE_PT", "UNDERLINE_BELOW_PT",
    "VisualRegion", "classify_cluster", "cluster_drawings", "cluster_vector_regions",
    "detect_struck_blocks", "detect_struck_words", "detect_strikethroughs",
    "extract_hstrokes", "extract_vector_regions", "find_struck_blocks",
    "find_struck_spans", "find_struck_words", "is_struck", "is_underline",
    "is_word_struck", "page_drawings", "page_words", "struck_coverage",
    "struck_word_indices", "underline_coverage", "vector_regions_for_drawings",
    "vector_regions_for_page",
]
