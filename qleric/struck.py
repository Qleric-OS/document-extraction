"""Page-scoped strikethrough redline index and spatial exclusion helpers.

Pure mechanism: stdlib plus internal grounding/layout/span modules only.
Zero fitz import (vector I/O stays quarantined in qleric/ingest/vectors.py),
zero mandatory ML deps, zero domain vocabulary.
"""
from __future__ import annotations

import re as _re

from . import grounding
from .layout.kv import find_kv

__all__ = [
    "_clean_pages_for_span",
    "_ensure_struck_spans",
    "_entry_in_span",
    "_field_allows_struck",
    "_find_kv_clean",
    "_find_span_skip_struck",
    "_get_struck_index",
    "_get_text_index",
    "_kv_result_struck",
    "_norm_ws_lower",
    "_occurrence_struck",
    "_overlap_ratio",
    "_span_hits_struck",
    "_span_is_struck",
    "_span_occurrences",
    "_struck_text_set",
    "_table_item_struck",
    "_tok_set",
]

def _field_allows_struck(f: dict) -> bool:
    if not isinstance(f, dict):
        return False
    for k in ("include_struck", "include_struck_text", "allow_struck",
              "historical_redlines", "historical", "redline_history"):
        if f.get(k):
            return True
    if str(f.get("struck") or "").lower() in ("include", "allow", "yes", "true"):
        return True
    return False


def _struck_text_set(doc) -> set[str]:
    """Legacy global set (kept for compat). Prefer page-scoped _get_struck_index."""
    try:
        idx = _get_struck_index(doc)
    except Exception:
        return set()
    out: set[str] = set()
    for entries in idx.values():
        for e in entries:
            t = e.get("norm") or ""
            if len(t) >= 2:
                out.add(t)
    return out


def _span_hits_struck(span: str | None, struck_set: set[str]) -> bool:
    if not struck_set or not span:
        return False
    low = " ".join(str(span).split()).lower()
    if not low:
        return False
    return any(t and t in low for t in struck_set)


_STRUCK_TOK_RE = _re.compile(r"[a-z0-9$%]+(?:[.,/\-][a-z0-9$%]+)*")
_STRUCK_OVERLAP = 0.25


def _norm_ws_lower(s: object) -> str:
    return " ".join(str(s or "").split()).lower()


def _tok_set(s_low: str) -> set[str]:
    try:
        return set(_STRUCK_TOK_RE.findall(s_low or ""))
    except Exception:
        return set()


def _get_struck_index(doc) -> dict[int, list[dict]]:
    """Page-scoped struck ink: {page_number: [{bbox, norm, is_phrase, tokens}]}."""
    try:
        if doc.__dict__.get("_qleric_include_struck"):
            return {}
    except Exception:
        pass
    try:
        meta = doc.meta if isinstance(doc.meta, dict) else {}
    except Exception:
        return {}
    spans = meta.get("struck_spans") or ()
    if not isinstance(spans, (list, tuple)) or not spans:
        return {}
    try:
        ck = (id(spans), len(spans))
        if doc.__dict__.get("_struck_index_v2_key") == ck:
            cached = doc.__dict__.get("_struck_index_v2")
            if isinstance(cached, dict):
                return cached
    except Exception:
        pass
    out: dict[int, list[dict]] = {}
    for s in spans:
        if not isinstance(s, dict):
            continue
        try:
            pno = int(s.get("page_number") or 0)
        except Exception:
            continue
        if pno <= 0:
            continue
        norm = _norm_ws_lower(s.get("text") or "")
        if len(norm) < 2:
            continue
        bbox = None
        try:
            bb = s.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                x0, y0, x1, y1 = (float(v) for v in bb)
                if x1 > x0 and y1 > y0:
                    bbox = (x0, y0, x1, y1)
        except Exception:
            bbox = None
        is_phrase = " " in norm.strip()
        toks = _tok_set(norm) if not is_phrase else set()
        out.setdefault(pno, []).append({"bbox": bbox, "norm": norm,
                                       "is_phrase": is_phrase, "tokens": toks})
    try:
        doc.__dict__["_struck_index_v2_key"] = (id(spans), len(spans))
        doc.__dict__["_struck_index_v2"] = out
    except Exception:
        pass
    return out


def _get_text_index(doc) -> tuple[list[tuple], list[tuple]]:
    """Cached (blocks, pages) normalized text with bboxes for spatial mapping."""
    try:
        pages = list(getattr(doc, "pages", None) or ())
    except Exception:
        return [], []
    try:
        body = doc.body_text or ""
    except Exception:
        body = ""
    try:
        key = (len(pages), tuple(len(getattr(p, "blocks", None) or ()) for p in pages),
               len(body), hash(body[:2000]))
        if doc.__dict__.get("_text_index_v2_key") == key:
            cached = doc.__dict__.get("_text_index_v2")
            if isinstance(cached, tuple) and len(cached) == 2:
                return cached  # type: ignore[return-value]
    except Exception:
        pass
    blocks: list[tuple] = []
    page_rows: list[tuple] = []
    for p in pages:
        try:
            pno = int(getattr(p, "number", 0) or 0)
        except Exception:
            continue
        try:
            pt = _norm_ws_lower(getattr(p, "text", "") or "")
        except Exception:
            pt = ""
        page_rows.append((pno, pt, _tok_set(pt), p))
        try:
            blks = list(getattr(p, "blocks", None) or ())
        except Exception:
            blks = []
        for b in blks:
            try:
                bt = _norm_ws_lower(getattr(b, "text", "") or "")
            except Exception:
                continue
            if len(bt) < 2:
                continue
            bb = None
            try:
                raw_bb = getattr(b, "bbox", None)
                if isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
                    x0, y0, x1, y1 = (float(v) for v in raw_bb)
                    if x1 > x0 and y1 > y0:
                        bb = (x0, y0, x1, y1)
            except Exception:
                bb = None
            blocks.append((pno, bb, bt, _tok_set(bt)))
    try:
        doc.__dict__["_text_index_v2_key"] = key
        doc.__dict__["_text_index_v2"] = (blocks, page_rows)
    except Exception:
        pass
    return blocks, page_rows


def _overlap_ratio(struck_bb: tuple | None, box: tuple | None) -> float:
    if not struck_bb or not box:
        return 0.0
    try:
        sx0, sy0, sx1, sy1 = (float(v) for v in struck_bb)
        bx0, by0, bx1, by1 = (float(v) for v in box)
    except Exception:
        return 0.0
    sw, sh = sx1 - sx0, sy1 - sy0
    if sw <= 0 or sh <= 0:
        return 0.0
    ix = min(sx1, bx1) - max(sx0, bx0)
    iy = min(sy1, by1) - max(sy0, by0)
    if ix <= 0 or iy <= 0:
        return 0.0
    return (ix * iy) / (sw * sh)


def _entry_in_span(span_norm: str, span_toks: set[str], entry: dict) -> bool:
    norm = entry.get("norm") or ""
    if not norm:
        return False
    if entry.get("is_phrase"):
        return norm in span_norm
    toks = entry.get("tokens") or set()
    if not toks:
        return norm in span_norm
    return any(t in span_toks for t in toks)


def _occurrence_struck(pno: int, box: tuple | None, span_norm: str, span_toks: set[str],
                       struck_index: dict[int, list[dict]]) -> bool:
    entries = struck_index.get(int(pno)) or []
    if not entries:
        return False
    for e in entries:
        if not _entry_in_span(span_norm, span_toks, e):
            continue
        ebb = e.get("bbox")
        if box is None or ebb is None:
            return True  # page-text fallback: same-page ink match
        if _overlap_ratio(ebb, box) >= _STRUCK_OVERLAP:
            return True
    return False


def _span_occurrences(span_norm: str, blocks: list[tuple], pages: list[tuple]) -> list[tuple]:
    """All (page_number, bbox-or-None) spots whose text holds the span."""
    out: list[tuple] = []
    if not span_norm or len(span_norm) < 2:
        return out
    for pno, bb, bt, _ in blocks:
        if span_norm in bt or (len(bt) >= 10 and bt in span_norm):
            out.append((pno, bb))
    if out:
        return out
    for pno, pt, _, _ in pages:
        if span_norm and span_norm in pt:
            out.append((pno, None))
    return out


def _span_is_struck(doc, span_text: object, *, struck_index=None, text_index=None) -> bool:
    """True only when every inplace occurrence sits under same-page struck ink."""
    try:
        sidx = struck_index if struck_index is not None else _get_struck_index(doc)
    except Exception:
        return False
    if not sidx:
        return False
    norm = _norm_ws_lower(span_text)
    if len(norm) < 2:
        return False
    toks = _tok_set(norm)
    try:
        blocks, pages = text_index if text_index is not None else _get_text_index(doc)
    except Exception:
        return False
    occs = _span_occurrences(norm, blocks, pages)
    if not occs:
        return False
    for pno, bb in occs:
        if not _occurrence_struck(pno, bb, norm, toks, sidx):
            return False  # one clean inplace copy keeps the span
    return True


def _clean_pages_for_span(doc, span_text: object, *, struck_index=None, text_index=None) -> list[int]:
    try:
        sidx = struck_index if struck_index is not None else _get_struck_index(doc)
    except Exception:
        return []
    if not sidx:
        return []
    norm = _norm_ws_lower(span_text)
    if len(norm) < 2:
        return []
    toks = _tok_set(norm)
    try:
        blocks, pages = text_index if text_index is not None else _get_text_index(doc)
    except Exception:
        return []
    occs = _span_occurrences(norm, blocks, pages)
    clean: list[int] = []
    for pno, bb in occs:
        if not _occurrence_struck(pno, bb, norm, toks, sidx) and int(pno) not in clean:
            clean.append(int(pno))
    return clean


def _ensure_struck_spans(doc, pdf_data: bytes | None) -> list:
    try:
        meta = doc.meta if isinstance(doc.meta, dict) else {}
    except Exception:
        return []
    have = meta.get("struck_spans")
    if isinstance(have, list):
        return have
    if not pdf_data or getattr(doc, "format", "") != "PDF":
        return []
    try:
        from .ingest.vectors import detect_strikethroughs as _det
        spans = _det(pdf_data, doc) or []
    except Exception:
        spans = []
    try:
        if isinstance(doc.meta, dict):
            doc.meta["struck_spans"] = spans
    except Exception:
        pass
    return spans

def _table_item_struck(item: dict, sidx: dict[int, list[dict]]) -> bool:
    if not sidx or not isinstance(item, dict):
        return False
    try:
        pno = int(item.get("page_number") or 0)
    except Exception:
        return False
    entries = sidx.get(pno) or []
    if not entries:
        return False
    verb = _norm_ws_lower(item.get("verbatim") or "")
    toks = _tok_set(verb)
    boxes = item.get("bboxes") or []
    if not isinstance(boxes, (list, tuple)):
        boxes = []
    for e in entries:
        if verb and not _entry_in_span(verb, toks, e):
            continue
        ebb = e.get("bbox")
        if ebb is None:
            if verb:
                return True
            continue
        for b in boxes:
            try:
                if not isinstance(b, (list, tuple)) or len(b) != 4:
                    continue
                x0, y0, x1, y1 = (float(v) for v in b)
                if x1 <= x0 or y1 <= y0:
                    continue
            except Exception:
                continue
            if _overlap_ratio(ebb, (x0, y0, x1, y1)) >= _STRUCK_OVERLAP:
                return True
    return False


def _kv_result_struck(res: dict, sidx: dict[int, list[dict]]) -> bool:
    if not sidx or not isinstance(res, dict):
        return False
    try:
        pno = int(res.get("page_number") or 0)
    except Exception:
        return False
    entries = sidx.get(pno) or []
    if not entries:
        return False
    verb = _norm_ws_lower(res.get("verbatim") or "")
    toks = _tok_set(verb)
    raw_bb = res.get("bbox")
    boxes: list = []
    if isinstance(raw_bb, (list, tuple)) and raw_bb and isinstance(raw_bb[0], (list, tuple)):
        boxes = list(raw_bb)
    elif isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
        boxes = [raw_bb]
    for e in entries:
        if verb and not _entry_in_span(verb, toks, e):
            continue
        ebb = e.get("bbox")
        if ebb is None or not boxes:
            if verb:
                return True
            continue
        for b in boxes:
            if _overlap_ratio(ebb, tuple(float(v) for v in b) if len(b) == 4 else None) >= _STRUCK_OVERLAP:
                return True
    return False


def _find_kv_clean(doc, field: dict, sidx: dict[int, list[dict]], skip_page=None):
    try:
        pages = [p.number for p in (getattr(doc, "pages", None) or ())]
    except Exception:
        return None
    for pno in pages:
        if skip_page is not None:
            try:
                if int(pno) == int(skip_page):
                    continue
            except Exception:
                pass
        try:
            f2 = dict(field)
            f2["pages"] = [int(pno)]
            kv = find_kv(doc, f2)
        except Exception:
            continue
        if not kv:
            continue
        cand = {"value": kv.get("value"), "verbatim": kv.get("verbatim"),
                "page_number": kv.get("page_number"), "bbox": kv.get("bbox")}
        if _kv_result_struck(cand, sidx):
            continue
        try:
            tpage = [doc.pages[kv["page_number"] - 1]] if 1 <= kv["page_number"] <= len(doc.pages) else doc.pages
        except Exception:
            tpage = doc.pages
        lines = kv.get("lines") or []
        multi = [grounding.locate(ln, tpage) for ln in lines] if len(lines) > 1 else []
        hit = None if (multi and all(multi)) else grounding.locate(kv["verbatim"], tpage)
        if multi and all(multi):
            out_pno, snip, spans = kv["page_number"], multi[0].get("snippet", lines[0]), lines
        elif hit:
            out_pno, snip, spans = hit["page_number"], hit.get("snippet", kv["verbatim"]), None
        else:
            continue
        out = {"value": kv["value"], "verbatim": kv["verbatim"], "page_number": out_pno,
               "snippet": snip, "bbox": kv["bbox"], "grounded": True,
               "source": "kv", "confidence": kv.get("confidence", "high")}
        if spans:
            out["_spans"] = spans
        return out
    return None

def _find_span_skip_struck(doc, body: str, f: dict, sidx: dict, tidx: tuple) -> str | None:
    from qleric.layout.windows import candidates as _cands
    from qleric.span.scoring import score_lowered as _sc_low
    from qleric.span.types import SPAN_DEFAULTS as _defs
    try:
        pat = _re.compile(f.get("normalize"), _re.IGNORECASE)
    except Exception:
        return None
    rej = f.get("reject")
    try:
        rej_re = _re.compile(rej, _re.IGNORECASE) if rej else None
    except Exception:
        rej_re = None
    anchors_low = [(a or "").lower() for a in (f.get("anchors") or [])]
    try:
        thresh = float(_defs.get("anchor_similarity", 30.0))
    except Exception:
        thresh = 30.0
    anchored: list[tuple[float, str]] = []
    bare: str | None = None
    allows = _field_allows_struck(f)
    for s in _cands(body):
        if not allows and _span_is_struck(doc, s, struck_index=sidx, text_index=tidx):
            continue
        try:
            hit_pat = bool(pat.search(s))
        except Exception:
            hit_pat = False
        if not hit_pat:
            continue
        if rej_re is not None:
            try:
                if rej_re.search(s):
                    continue
            except Exception:
                pass
        if bare is None:
            bare = s
        try:
            sc = _sc_low(s, anchors_low)
        except Exception:
            sc = 0.0
        if sc > thresh:
            anchored.append((sc, s))
    if anchored:
        return max(anchored, key=lambda p: p[0])[1]
    return bare
