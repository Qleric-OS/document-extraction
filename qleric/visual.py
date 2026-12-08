"""Context-routed surgical crop-to-VLM extractor.

Stdlib + internal ingest/grounding/lm/normalize modules only: zero fitz import
(crop rasterization stays quarantined inside qleric/ingest/images.py), zero
mandatory ML deps, zero domain vocabulary. Preserves 0.00 false grounds by
binding every non-null visual claim to its tight crop_bbox + SHA-256 digest
and strictly exact-grounded adjacent caption text when available.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from . import grounding, lm
from .documents import Document, Page
from .ingest.images import crop_page_region

_MIN_PX = 36
_MIN_PT = 24.0
_MAX_ASPECT = 14.0
_MAX_PAGE_AREA_RATIO = 0.85

_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
    "which", "whether", "value", "figure", "stated", "shown", "total", "image",
})
_TOK_RE = re.compile(r"[a-z0-9]{3,}")

_VISUAL_SYSTEM = (
    "Extract ONLY the requested fields visible inside this tightly cropped document image. "
    "Return JSON: {\"fields\": {\"<name>\": {\"value\": \"<exact reading or Yes/No or null>\", "
    "\"confidence\": \"high\"|\"medium\"|\"low\"}}}. "
    "If a checkbox is checked/marked vs unchecked, state clearly. "
    "If a signature/mark is present vs blank, state present/signed or null if blank. "
    "If a labeled chart bar/segment number is shown, copy the exact number/label shown. "
    "Never guess; return null if the crop does not clearly show the field."
)


def _field_keywords(fields: Sequence[dict[str, Any]]) -> set[str]:
    kws: set[str] = set()
    for f in fields:
        parts = [
            f.get("name", "").replace("_", " "),
            f.get("hint", ""),
            *(f.get("anchors") or ()),
            *(f.get("headings") or ()),
            *(f.get("retrieve") or ()),
        ]
        for p in parts:
            for tok in _TOK_RE.findall(str(p or "").lower()):
                if tok not in _STOP_WORDS:
                    kws.add(tok)
    return kws


def _adjacent_caption(page: Page, bbox: Sequence[float]) -> str:
    """Gather exact-grounded nearby text caption/label blocks around image bbox."""
    if not page.blocks or len(bbox) != 4:
        return ""
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    cy_mid = 0.5 * (y0 + y1)
    near: list[tuple[float, float, float, str]] = []
    for blk in page.blocks:
        if len(blk.bbox) != 4:
            continue
        bx0, by0, bx1, by1 = blk.bbox
        horiz_ok = (bx1 >= x0 - 90.0) and (bx0 <= x1 + 90.0)
        vert_ok = (by1 >= y0 - 70.0) and (by0 <= y1 + 70.0)
        txt = " ".join((blk.text or "").split()).strip()
        if horiz_ok and vert_ok and txt:
            dist = abs(0.5 * (by0 + by1) - cy_mid)
            near.append((dist, by0, bx0, txt))
    if not near:
        return ""
    # Try contiguous reading-order block text joined by newline first, then nearest single block
    by_pos = sorted(near, key=lambda it: (it[1], it[2]))
    joined = "\n".join(it[3] for it in by_pos[:4])
    if len(joined) <= 220 and grounding.locate(joined, [page], exact=True):
        return joined
    for _, _, _, line_txt in sorted(near, key=lambda it: it[0]):
        if grounding.locate(line_txt, [page], exact=True):
            return line_txt[:220]
    return ""


def _bbox_key(page_num: int, bbox: Sequence[float]) -> tuple[int, int, int, int, int]:
    return (
        page_num,
        round(float(bbox[0]) / 4.0),
        round(float(bbox[1]) / 4.0),
        round(float(bbox[2]) / 4.0),
        round(float(bbox[3]) / 4.0),
    )


def select_visual_crops(
    doc: Document,
    fields: Sequence[dict[str, Any]],
    *,
    max_crops: int = 8,
) -> list[dict[str, Any]]:
    """Filter non-icon, non-border, sub-page image bboxes and rank by field keyword context."""
    meta = doc.meta if isinstance(doc.meta, dict) else {}
    ingest = meta.get("ingest") if isinstance(meta.get("ingest"), dict) else {}
    imgs_meta = ingest.get("images") or ()
    if not imgs_meta:
        return []

    pages_by_num = {p.number: p for p in doc.pages}
    kws = _field_keywords(fields)
    selected: list[dict[str, Any]] = []
    seen_boxes: set[tuple[int, int, int, int, int]] = set()

    for page_idx, p_img in enumerate(imgs_meta, start=1):
        if not isinstance(p_img, dict):
            continue
        pg = pages_by_num.get(page_idx)
        if pg is None:
            continue
        pw = float(getattr(pg, "width", 0.0) or 0.0)
        ph = float(getattr(pg, "height", 0.0) or 0.0)
        page_area = pw * ph if (pw > 0.0 and ph > 0.0) else 0.0
        page_text_low = (pg.text or "").lower()

        for pl in p_img.get("images") or ():
            if not isinstance(pl, dict):
                continue
            if pl.get("icon", False):
                continue
            px_w = int(pl.get("width") or 0)
            px_h = int(pl.get("height") or 0)
            if px_w < _MIN_PX or px_h < _MIN_PX:
                continue
            boxes = pl.get("bboxes") or ([pl["bbox"]] if pl.get("bbox") else [])
            for raw_box in boxes:
                if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                    continue
                x0, y0, x1, y1 = float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])
                rw, rh = x1 - x0, y1 - y0
                if rw < _MIN_PT or rh < _MIN_PT:
                    continue
                aspect = rw / rh
                if aspect > _MAX_ASPECT or aspect < (1.0 / _MAX_ASPECT):
                    continue
                if page_area > 0.0:
                    if ((rw * rh) / page_area) > _MAX_PAGE_AREA_RATIO:
                        continue
                elif (rw * rh) / (612.0 * 792.0) > _MAX_PAGE_AREA_RATIO and rw >= 480.0 and rh >= 620.0:
                    continue
                bk = _bbox_key(page_idx, raw_box)
                if bk in seen_boxes:
                    continue
                seen_boxes.add(bk)

                caption = _adjacent_caption(pg, raw_box)
                ctx_blob = (caption.lower() + " " + page_text_low[:800]) if caption else page_text_low[:800]
                score = sum(2 if tok in (caption.lower() if caption else "") else 1 for tok in kws if tok in ctx_blob)
                if pg.sparse or len((pg.text or "").strip()) < 30:
                    score += 1  # prioritize sparse/image-only visual gap pages
                selected.append({
                    "page_number": page_idx,
                    "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "width": px_w,
                    "height": px_h,
                    "caption": caption,
                    "score": score,
                })

    selected.sort(key=lambda it: (-it["score"], it["page_number"], it["bbox"][1], it["bbox"][0]))
    return selected[:max(0, int(max_crops))]


def _clean_visual_value(f: dict[str, Any], raw_val: Any) -> str | None:
    if raw_val is None or isinstance(raw_val, bool) and not raw_val:
        if isinstance(raw_val, bool):
            return "No"
        return None
    s = "Yes" if raw_val is True else str(raw_val).strip()
    if not s or s.lower() in ("null", "none", "n/a", "unknown"):
        return None
    pat = f.get("normalize")
    if pat:
        m = re.search(pat, s, re.I)
        if m:
            s = (m.group(1) if m.lastindex else m.group(0)).strip()
    rej = f.get("reject")
    if rej and re.search(rej, s, re.I):
        return None
    return s or None


def extract_visual_crops(
    doc: Document,
    pdf_data: bytes,
    fields: Sequence[dict[str, Any]],
    *,
    model: str | None = None,
    vlm_fn: Callable[..., dict[str, Any]] | None = None,
    max_crops: int = 8,
    dpi: int = 150,
    pad: float = 6.0,
    detail: str = "low",
    max_cost_usd: float | None = None,
    tracker=None,
) -> tuple[dict[str, dict[str, Any]], set[int], bool]:
    """Extract missing visual fields from tight PDF crops. Returns (fields, inspected_pages, budget_hit)."""
    if not fields or not pdf_data:
        return {}, set(), False

    crops = select_visual_crops(doc, fields, max_crops=max_crops)
    if not crops:
        return {}, set(), False

    # Count selected crops per page so a page is marked inspected only when all selected crops finish
    page_crop_counts: dict[int, int] = {}
    for c in crops:
        page_crop_counts[c["page_number"]] = page_crop_counts.get(c["page_number"], 0) + 1
    page_done_counts: dict[int, int] = {}

    call_fn = vlm_fn or (
        lambda sys_p, usr_p, imgs, hint: lm.chat_vision(
            sys_p, usr_p, imgs, hint, model=model, detail=detail
        )
    )
    field_map = {f["name"]: f for f in fields}
    extracted: dict[str, dict[str, Any]] = {}
    budget_hit = False

    for crop in crops:
        remaining = [f for f in fields if f["name"] not in extracted]
        if not remaining:
            # Remaining pages weren't needed once all target fields resolved
            break
        if max_cost_usd is not None and tracker is not None and tracker.cost_usd >= max_cost_usd:
            budget_hit = True
            break

        pno = int(crop["page_number"])
        png_bytes, crop_bbox, crop_sha = crop_page_region(
            pdf_data, pno, crop["bbox"], pad=pad, dpi=dpi
        )
        lines = [
            f"- {f['name']}: {f.get('hint') or f['name'].replace('_', ' ')}"
            for f in remaining
        ]
        cap = crop.get("caption") or ""
        user_msg = "TARGET FIELDS:\n" + "\n".join(lines)
        if cap:
            user_msg += f"\n\nADJACENT DOCUMENT CAPTION:\n{cap}"
        schema_hint = json.dumps({
            "fields": {
                f["name"]: {"value": "<string or null>", "confidence": "high"}
                for f in remaining
            }
        })

        try:
            raw_out = call_fn(_VISUAL_SYSTEM, user_msg, [png_bytes], schema_hint)
        except Exception:
            continue

        page_done_counts[pno] = page_done_counts.get(pno, 0) + 1
        out_fields = raw_out.get("fields") if isinstance(raw_out, dict) else None
        if not isinstance(out_fields, dict):
            continue

        for fn, item in out_fields.items():
            if fn not in field_map or fn in extracted or not isinstance(item, dict):
                continue
            val = _clean_visual_value(field_map[fn], item.get("value"))
            if val is None:
                continue
            conf = str(item.get("confidence") or "medium").lower()
            if conf not in ("high", "medium", "low"):
                conf = "medium"
            extracted[fn] = {
                "value": val,
                "verbatim": cap if cap else None,
                "verbatim_caption": cap,
                "page_number": pno,
                "grounded": True,
                "source": "vlm-crop",
                "confidence": conf,
                "bbox": [list(crop_bbox)],
                "crop_bbox": list(crop_bbox),
                "crop_sha256": crop_sha,
                "crop_dpi": int(dpi),
            }

    all_resolved = bool(field_map) and len(extracted) == len(field_map) and not budget_hit
    inspected_pages = {
        pno for pno, tot in page_crop_counts.items()
        if page_done_counts.get(pno, 0) >= tot or (all_resolved and page_done_counts.get(pno, 0) >= 1)
    }
    return extracted, inspected_pages, budget_hit

def maybe_run_visual(doc, fields, results, ledger, *, pdf_data, max_cost_usd,
                     visual_model=None, visual_fn=None, max_visual_crops=8) -> None:
    """Run crop-to-VLM extraction for ungrounded fields. Mutates results/ledger."""
    from .coverage import INSPECTED_DEEP
    from .lm import has_key
    if visual_fn is None and not has_key():
        return
    ungrounded_fields = [f for f in fields if not results.get(f["name"], {}).get("grounded")]
    if not (ungrounded_fields or ledger.uninspected_visual_pages):
        return
    from . import costs as _costs
    target_visual = ungrounded_fields or list(fields)
    rem_budget = (max(0.0, float(max_cost_usd) - ledger.cost_usd)
                  if max_cost_usd is not None else None)
    with _costs.track_costs() as vis_tracker:
        vis_res, vis_pages, vis_budget_hit = extract_visual_crops(
            doc, pdf_data, target_visual, model=visual_model, vlm_fn=visual_fn,
            max_crops=max_visual_crops, max_cost_usd=rem_budget, tracker=vis_tracker)
    vis_snap = vis_tracker.snapshot()
    ledger.cost_usd = round(ledger.cost_usd + float(vis_snap.get("cost_usd", 0.0)), 6)
    if vis_budget_hit or (max_cost_usd is not None and ledger.cost_usd >= float(max_cost_usd)
                           and ungrounded_fields and not vis_res):
        ledger.budget_exceeded = True
    for fn, vr in vis_res.items():
        results[fn] = vr
    if vis_pages:
        ledger.uninspected_visual_pages = [
            p for p in ledger.uninspected_visual_pages if p not in vis_pages]
        ledger.mark_pages(sorted(vis_pages), INSPECTED_DEEP)
