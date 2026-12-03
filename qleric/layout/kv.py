"""2D spatial key-value block extraction. Stdlib only, zero domain vocabularies."""
from __future__ import annotations

import re

from ..ingest.types import Document, TextBlock
from ..normalize import normalize

_PREFIX_NUM_RE = re.compile(r"^\s*(?:\(?\d+[.)]|\(?[A-Za-z][.)])\s*")
_INLINE_SEP_RE = re.compile(r"[:=]")
_COLON_LABEL_RE = re.compile(r"^([^:=]{1,48})\s*[:=]\s*$")
_DEFAULT_DIRS = ("inline", "right", "below")
_LABEL_SUFFIX_RE = re.compile(
    r"(?:^|\s)(?:code|id|ref|reference|date|month|period|number|no|num|#|type|status|name|contact|"
    r"cycle|calendar|region|office|rev|revision|executive|manager|rep|address|phone|fax|email|"
    r"billing|bill|total|amount|desc|description|commission|comm|brand|flight|dates|order|"
    r"market|channel|estimate|deal|comments?|notes?|remarks?|handling|instructions?)\s*$",
    re.I,
)
_INLINE_COLON_KV_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 /#-]{1,26}:\s+\S")
_GENERIC_SUBLABELS = frozenset({"name", "no", "num", "number", "id", "#"})


def _clean_label(s: str) -> str:
    s = _PREFIX_NUM_RE.sub("", (s or "").strip())
    return re.sub(r"\s+", " ", s.rstrip(":=* ").strip()).lower()


def _box_union(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        round(min(a[0], b[0]), 2),
        round(min(a[1], b[1]), 2),
        round(max(a[2], b[2]), 2),
        round(max(a[3], b[3]), 2),
    )


def _match_anchor_rank(blk_text: str, anchors_low: list[str]) -> tuple[int, int, str] | None:
    """Return (rank, anchor_idx, matched_anchor) if blk_text matches an anchor as a label, else None.

    Rank 0: exact normalized label match ('Estimate Number' -> 'estimate number').
    Rank 1: inline prefix before ':' / '=' separator.
    Rank 2: anchor ending in '#'/'$' or immediately followed by numeric/currency value.
    """
    t = blk_text.strip()
    if not t:
        return None
    cleaned = _clean_label(t)
    best: tuple[int, int, int, str] | None = None
    for a_idx, a in enumerate(anchors_low):
        if not a:
            continue
        if cleaned == a:
            cand = (0, a_idx, -len(a), a)
            if best is None or cand < best:
                best = cand
            continue
        m = _INLINE_SEP_RE.search(t)
        if m:
            head = _clean_label(t[:m.start()])
            if head == a:
                cand = (1, a_idx, -len(a), a)
                if best is None or cand < best:
                    best = cand
                continue
        if t.lower().startswith(a) and len(t) > len(a) and t[len(a)] in ("#", "$", " "):
            rest = t[len(a):].lstrip("#: ").strip()
            intro_prep = len(a.split()) >= 2 and a.split()[-1] in ("to", "from", "by", "for")
            if rest and (a.endswith(("#", "$")) or rest[0].isdigit() or rest[0] == "$" or intro_prep):
                cand = (2, a_idx, -len(a), a)
                if best is None or cand < best:
                    best = cand
    return (best[0], best[1], best[3]) if best is not None else None


def _is_barrier_block(blk: TextBlock, sibling_anchors: set[str]) -> bool:
    """True when a block looks like a field label (sibling anchor or short 'Key:')."""
    t = blk.text.strip()
    if not t:
        return False
    cleaned = _clean_label(t)
    if cleaned in sibling_anchors:
        return True
    if any(cleaned.startswith(s + " ") for s in sibling_anchors if len(s) >= 5):
        return True
    m = _INLINE_SEP_RE.search(t)
    if m and _clean_label(t[:m.start()]) in sibling_anchors:
        return True
    if _COLON_LABEL_RE.match(t) and len(t.split()) <= 5:
        return True
    if len(cleaned.split()) <= 4 and _LABEL_SUFFIX_RE.search(cleaned):
        return True
    if _INLINE_COLON_KV_RE.match(t) and len(t.split(":", 1)[0].split()) <= 4:
        return True
    return False


def _extract_inline(blk: TextBlock, anchors_low: list[str]) -> tuple[str, list[str], tuple[float, float, float, float]] | None:
    t = blk.text.strip()
    m = _INLINE_SEP_RE.search(t)
    val = ""
    if m:
        head = _clean_label(t[:m.start()])
        if head in anchors_low:
            val = t[m.end():].strip()
    else:
        tlow = t.lower()
        for a in sorted(anchors_low, key=len, reverse=True):
            if tlow.startswith(a) and len(t) > len(a) and t[len(a)] in ("#", "$", " "):
                tail = t[len(a):].lstrip("#: ").strip()
                intro_prep = len(a.split()) >= 2 and a.split()[-1] in ("to", "from", "by", "for")
                if tail and not tail.startswith("-") and (a.endswith(("#", "$")) or tail[0].isdigit() or tail[0] == "$" or intro_prep):
                    val = tail
                    break
    if not val or not any(ch.isalnum() for ch in val):
        return None
    return val, [val], blk.bbox


def _collect_below_lines(
    seed: TextBlock,
    blocks: tuple[TextBlock, ...],
    barrier_ids: set[int],
    x_tol: float,
    max_lines: int,
) -> tuple[list[str], tuple[float, float, float, float]]:
    lines = [seed.text.strip()]
    bbox = seed.bbox
    prev = seed
    while len(lines) < max_lines:
        prev_h = max(prev.bbox[3] - prev.bbox[1], prev.font_size or 8.0, 6.0)
        gap_cap = max(8.0, 0.9 * prev_h)
        cands = []
        for idx, b in enumerate(blocks):
            if b.bbox[1] < prev.bbox[3] - 1.5:
                continue
            dy = b.bbox[1] - prev.bbox[3]
            if dy > gap_cap:
                continue
            if abs(b.bbox[0] - seed.bbox[0]) > max(x_tol, 1.2 * prev_h):
                continue
            if abs(b.font_size - seed.font_size) > max(1.5, 0.2 * prev_h) and seed.font_size > 0 and b.font_size > 0:
                continue
            if idx in barrier_ids:
                continue
            cands.append((dy, idx, b))
        if not cands:
            break
        cands.sort(key=lambda it: (it[0], abs(it[2].bbox[0] - seed.bbox[0])))
        _, nxt_idx, nxt = cands[0]
        if nxt_idx in barrier_ids:
            break
        # Stop if a different label sits immediately to the left of this line
        has_left_barrier = any(
            bi in barrier_ids
            and blocks[bi].bbox[2] <= nxt.bbox[0] + 4.0
            and abs(blocks[bi].bbox[1] - nxt.bbox[1]) <= 6.0
            for bi in barrier_ids
        )
        if has_left_barrier:
            break
        txt = nxt.text.strip()
        if not txt or _INLINE_COLON_KV_RE.match(txt):
            break
        lines.append(txt)
        bbox = _box_union(bbox, nxt.bbox)
        prev = nxt
    return lines, bbox


def _extract_right_candidates(
    lbl_idx: int,
    blocks: tuple[TextBlock, ...],
    barrier_ids: set[int],
    sibs: set[str],
    max_dx: float,
    y_tol: float,
    multiline: bool,
    max_lines: int,
    scan_row: bool,
) -> list[tuple[str, list[str], tuple[float, float, float, float]]]:
    lbl = blocks[lbl_idx]
    lbl_h = max(lbl.bbox[3] - lbl.bbox[1], 1.0)
    cands: list[tuple[float, int, TextBlock]] = []
    for idx, b in enumerate(blocks):
        if idx == lbl_idx:
            continue
        dx = b.bbox[0] - lbl.bbox[2]
        if dx < -2.0 or dx > max_dx:
            continue
        b_h = max(b.bbox[3] - b.bbox[1], 1.0)
        v_ov = min(b.bbox[3], lbl.bbox[3]) - max(b.bbox[1], lbl.bbox[1])
        if abs(b.bbox[1] - lbl.bbox[1]) > y_tol and v_ov < 0.4 * min(lbl_h, b_h):
            continue
        cands.append((max(0.0, dx), idx, b))
    if not cands:
        return []
    cands.sort(key=lambda it: (it[0], abs(it[2].bbox[1] - lbl.bbox[1])))
    results: list[tuple[str, list[str], tuple[float, float, float, float]]] = []
    for k, (_, best_idx, best) in enumerate(cands):
        if best_idx in barrier_ids:
            cleaned_best = _clean_label(best.text)
            if k == 0 and cleaned_best in _GENERIC_SUBLABELS and cleaned_best not in sibs:
                continue
            break
        if multiline and max_lines > 1:
            lines, bbox = _collect_below_lines(best, blocks, barrier_ids, x_tol=8.0, max_lines=max_lines)
        else:
            lines, bbox = [best.text.strip()], best.bbox
        raw_val = "\n".join(lines).strip()
        if raw_val and any(ch.isalnum() for ch in raw_val):
            results.append((raw_val, lines, bbox))
        if not scan_row:
            break
    return results


def _extract_below(
    lbl_idx: int,
    blocks: tuple[TextBlock, ...],
    barrier_ids: set[int],
    max_dy: float,
    x_tol: float,
    multiline: bool,
    max_lines: int,
) -> tuple[str, list[str], tuple[float, float, float, float]] | None:
    lbl = blocks[lbl_idx]
    cands: list[tuple[float, float, int, TextBlock]] = []
    for idx, b in enumerate(blocks):
        if idx == lbl_idx:
            continue
        dy = b.bbox[1] - lbl.bbox[3]
        if dy < -2.0 or dy > max_dy:
            continue
        h_ov = min(b.bbox[2], lbl.bbox[2]) - max(b.bbox[0], lbl.bbox[0])
        dx = abs(b.bbox[0] - lbl.bbox[0])
        if dx > x_tol and (h_ov <= 0 or dy < 0):
            continue
        # Prefer column-aligned candidates (same left x0) over wide overlapping adjacent labels
        cands.append((max(0.0, dy) + (0.0 if dx <= x_tol else 12.0), dx, idx, b))
    if not cands:
        return None
    cands.sort(key=lambda it: (it[0], it[1]))
    _, _, best_idx, best = cands[0]
    if best_idx in barrier_ids:
        return None
    if multiline and max_lines > 1:
        lines, bbox = _collect_below_lines(best, blocks, barrier_ids, x_tol=max(x_tol, 12.0), max_lines=max_lines)
    else:
        lines, bbox = [best.text.strip()], best.bbox
    raw_val = "\n".join(lines).strip()
    if not raw_val or not any(ch.isalnum() for ch in raw_val):
        return None
    return raw_val, lines, bbox


def find_kv(
    doc: Document,
    field: dict,
    sibling_anchors: set[str] | None = None,
) -> dict | None:
    """Locate a field by 2D spatial geometry relative to its label block."""
    anchors_low = [_clean_label(a) for a in (field.get("anchors") or ()) if a and a.strip()]
    if not anchors_low:
        return None
    sibs = set(anchors_low)
    if sibling_anchors:
        sibs |= {_clean_label(a) for a in sibling_anchors if a}

    directions = field.get("directions") or _DEFAULT_DIRS
    max_dx = float(field.get("max_dx", 260.0))
    max_dy = float(field.get("max_dy", 36.0))
    y_tol = float(field.get("y_tol", 6.0))
    x_tol = float(field.get("x_tol", 18.0))
    multiline = bool(field.get("multiline", False))
    max_lines = int(field.get("max_lines", 4))
    allowed_pages = set(field["pages"]) if field.get("pages") else None
    reject_pat = field.get("reject")
    reject_re = re.compile(reject_pat, re.I) if isinstance(reject_pat, str) else reject_pat
    has_norm = any(field.get(k) is not None for k in ("normalize", "normalize_alt", "strip", "clean"))

    has_any_blocks = any(p.blocks for p in doc.pages)
    if not has_any_blocks:
        # Text-only graceful fallback for inline 'Label: Value' pairs
        for p in doc.pages:
            if allowed_pages and p.number not in allowed_pages:
                continue
            for ln in p.text.splitlines():
                s = ln.strip()
                if not s:
                    continue
                if _match_anchor_rank(s, anchors_low) is not None and "inline" in directions:
                    hit = _extract_inline(TextBlock(text=s, bbox=(0.0, 0.0, 0.0, 0.0)), anchors_low)
                    if hit is None:
                        continue
                    raw_val, lines, _ = hit
                    val = (
                        normalize(field.get("normalize"), raw_val, field.get("strip"),
                                  alternates=field.get("normalize_alt"), clean=field.get("clean"))
                        if has_norm else raw_val
                    )
                    if not val:
                        continue
                    if reject_re and (reject_re.search(val) or reject_re.search(raw_val)):
                        continue
                    return {
                        "value": val, "verbatim": raw_val, "lines": lines,
                        "page_number": p.number, "bbox": [], "direction": "inline",
                        "confidence": "high",
                    }
        return None

    best_hit: tuple[int, int, int, int, int, dict] | None = None
    for p in doc.pages:
        if allowed_pages and p.number not in allowed_pages:
            continue
        blocks = p.blocks
        if not blocks:
            continue
        # Scale geometry tolerances proportionally when coordinate spaces differ (e.g., 300dpi vs 72dpi)
        page_w = max(b.bbox[2] for b in blocks)
        page_h = max(b.bbox[3] for b in blocks)
        scale = max(1.0, min(page_w / 612.0, page_h / 792.0) if page_w > 900 else 1.0)
        eff_max_dx = float(field.get("max_dx", 240.0 * scale))
        eff_max_dy = float(field.get("max_dy", 40.0 * scale))
        eff_y_tol = float(field.get("y_tol", 6.0 * scale))
        eff_x_tol = float(field.get("x_tol", 18.0 * scale))
        barrier_ids = {i for i, b in enumerate(blocks) if _is_barrier_block(b, sibs)}
        for idx, b in enumerate(blocks):
            m = _match_anchor_rank(b.text, anchors_low)
            if m is None:
                continue
            rank, anchor_idx, _ = m
            for d_idx, direction in enumerate(directions):
                extracted_list: list[tuple[str, list[str], tuple[float, float, float, float]]] = []
                if direction == "inline":
                    hit = _extract_inline(b, anchors_low)
                    if hit is not None:
                        extracted_list = [hit]
                elif direction == "right":
                    extracted_list = _extract_right_candidates(
                        idx, blocks, barrier_ids, sibs, eff_max_dx, eff_y_tol,
                        multiline, max_lines, scan_row=has_norm,
                    )
                elif direction == "below":
                    hit = _extract_below(idx, blocks, barrier_ids, eff_max_dy, eff_x_tol, multiline, max_lines)
                    if hit is not None:
                        extracted_list = [hit]
                matched_cand: dict | None = None
                for raw_val, lines, bb in extracted_list:
                    val = (
                        normalize(field.get("normalize"), raw_val, field.get("strip"),
                                  alternates=field.get("normalize_alt"), clean=field.get("clean"))
                        if has_norm else raw_val
                    )
                    if val is None or not str(val).strip():
                        continue
                    if reject_re and (reject_re.search(str(val)) or reject_re.search(raw_val)):
                        continue
                    matched_cand = {
                        "value": val,
                        "verbatim": raw_val,
                        "lines": lines,
                        "page_number": p.number,
                        "bbox": [list(bb)],
                        "direction": direction,
                        "confidence": "high",
                    }
                    break
                if matched_cand is None:
                    continue
                score_key = (0 if rank <= 1 else 1, anchor_idx, rank, p.number, d_idx)
                if best_hit is None or score_key < best_hit[:5]:
                    best_hit = (*score_key, matched_cand)
                break  # first valid direction wins for this label block
        if best_hit is not None and best_hit[0] == 0 and best_hit[1] == 0:
            return best_hit[5]
    return best_hit[5] if best_hit is not None else None
