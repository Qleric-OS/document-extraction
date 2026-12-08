"""XObject image inventory. Records placements, never rasterizes."""
from __future__ import annotations

import hashlib
import logging
from typing import Sequence

from .provenance import ImagePlacement, PageImages

logger = logging.getLogger(__name__)

_IMG_CAP = 50  # max inventoried placements per page; total recorded honestly
_ICON_PX = 32


def crop_page_region(
    pdf_data: bytes,
    page_number: int,
    bbox: Sequence[float],
    *,
    pad: float = 6.0,
    dpi: int = 150,
) -> tuple[bytes, list[float], str]:
    """Rasterize only a tight padded PDF region to PNG and return (png_bytes, crop_bbox, sha256)."""
    import fitz

    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 floats, got {bbox!r}")
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"degenerate crop bbox {bbox!r}")

    doc = fitz.open(stream=pdf_data, filetype="pdf")
    try:
        if not (1 <= int(page_number) <= len(doc)):
            raise ValueError(f"page_number {page_number} out of range 1..{len(doc)}")
        pg = doc[int(page_number) - 1]
        pw, ph = float(pg.rect.width), float(pg.rect.height)
        crop_bbox = [
            round(max(0.0, x0 - pad), 2),
            round(max(0.0, y0 - pad), 2),
            round(min(pw, x1 + pad), 2),
            round(min(ph, y1 + pad), 2),
        ]
        if crop_bbox[2] <= crop_bbox[0] or crop_bbox[3] <= crop_bbox[1]:
            raise ValueError(f"clamped crop_bbox degenerate: {crop_bbox!r}")
        pix = pg.get_pixmap(clip=fitz.Rect(*crop_bbox), dpi=int(dpi), alpha=False)
        png = pix.tobytes("png")
        return png, crop_bbox, hashlib.sha256(png).hexdigest()
    finally:
        doc.close()


def crop_bytes_sha256(
    pdf_data: bytes,
    page_number: int,
    crop_bbox: Sequence[float],
    *,
    dpi: int = 150,
) -> str:
    """Re-render exact crop_bbox at pad=0 and return its deterministic PNG SHA-256 hex digest."""
    _, _, digest = crop_page_region(pdf_data, page_number, crop_bbox, pad=0.0, dpi=dpi)
    return digest


def _page_images(page) -> PageImages:
    """XObject image inventory for one page. Records, never rasterizes.

    One entry per placement (an xref stamped twice = two entries, shared
    xref). `bbox` is the entry's own rect; `bboxes` lists every placement
    rect known for the xref on this page (`bbox` kept for compat).
    """
    try:
        raw = page.get_images(full=True)
    except Exception:
        raw = []
    items, seen = [], set()
    for it in raw:
        try:
            xref = it[0]
            if xref in seen:
                continue  # same XObject listed per use; placements expand below
            seen.add(xref)
            smask, w, h = it[1], it[2], it[3]
            cs = it[5] if len(it) > 5 else ""
            try:
                rects = page.get_image_rects(xref)
                boxes = [tuple([r.x0, r.y0, r.x1, r.y1]) for r in rects]
            except Exception as e:
                logger.debug("image rects failed for xref %s: %s", it[0] if it else "?", e)
                boxes = []
            base = {"width": w, "height": h,
                    "colorspace": cs if isinstance(cs, str) else str(cs),
                    "smask": smask or 0,
                    "icon": (w or 0) < _ICON_PX or (h or 0) < _ICON_PX,
                    "bboxes": tuple(boxes)}
            if boxes:
                for b in boxes:
                    items.append(ImagePlacement(xref, b, **base))
            else:
                items.append(ImagePlacement(xref, None, **base))
        except Exception as e:
            logger.debug("image entry skipped: %s", e)
            continue
    return PageImages(total=len(items), placements=tuple(items[:_IMG_CAP]))
