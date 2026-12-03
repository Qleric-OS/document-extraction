"""PDF intake: bytes -> pages with text, tables, provenance. Keyless, offline."""
from __future__ import annotations

import io

from .columns import _reorder_page
from .errors import EncryptedPDF, NoTextLayer
from .images import _page_images
from .ocr import _ocr_page, _tesseract_version
from .provenance import Provenance
from .scripts import _scripts_of, _units
from .types import Document, Page, Table, TextBlock
from qleric.tables.segments import _rect_band, _rows_from_rects, expand_spanning_grid, find_word_tables, find_word_tables_region


def _has_ruled_grid(drawings: list, page_rect=None) -> bool:
    """True when on-page vector drawings include cell boxes/quads or horizontal + vertical lines."""
    if page_rect is not None:
        rx0, ry0 = page_rect.x0 - 5, page_rect.y0 - 5
        rx1, ry1 = page_rect.x1 + 5, page_rect.y1 + 5
        max_span = max(page_rect.width, page_rect.height) + 10
    else:
        rx0 = ry0 = -1e9
        rx1 = ry1 = 1e9
        max_span = 1e9
    h = v = 0
    for d in drawings:
        for it in d.get("items", ()):
            op = it[0]
            if op == "re":
                rect = it[1]
                w, ht = abs(rect.width), abs(rect.height)
                if w > max_span or ht > max_span:
                    continue
                if w > 3 and ht > 3:
                    return True
                if w > 3:
                    h += 1
                elif ht > 3:
                    v += 1
            elif op == "l":
                p1, p2 = it[1], it[2]
                if not (ry0 <= p1.y <= ry1 and ry0 <= p2.y <= ry1 and rx0 <= p1.x <= rx1 and rx0 <= p2.x <= rx1):
                    continue
                dx, dy = abs(p2.x - p1.x), abs(p2.y - p1.y)
                if dy <= 2 and dx > 3:
                    h += 1
                elif dx <= 2 and dy > 3:
                    v += 1
            elif op == "qu":
                return True
        if v >= 2 and h >= 2:
            return True
    return False


def _tables_from_pdf_page(page, number: int, words: list | None = None) -> list[Table]:
    try:
        # Lines-strategy needs vector rulings; drawing-less or underline-only pages
        # go straight to whitespace segmentation. Ruled grids with headers but no
        # body rows fall back to whitespace below the header.
        drawings = page.get_drawings()
        if not drawings or not _has_ruled_grid(drawings, page.rect):
            return _word_tables_from_page(page, number, words=words)
        finder = page.find_tables()
    except Exception:
        return []
    out: list[Table] = []
    grids: list[tuple] = []  # (data, flat rects)
    try:
        for t in finder:
            try:
                data = t.extract()
            except Exception:
                continue
            if not data:
                continue
            try:
                flat = list(t.cells)
            except Exception:
                flat = []
            grids.append((data, flat))
    except Exception:
        pass
    bands = [_rect_band(fl) for _, fl in grids]
    for i, (data, flat) in enumerate(grids):
        if len(data) >= 2 and flat:
            if words is None:
                try:
                    words = page.get_text("words")
                except Exception:
                    words = None
            grid, rect_grid = expand_spanning_grid(data, flat, words=words)
            heads = grid[0]
            rows = grid[1:]
        else:
            heads = [str(c or "") for c in data[0]]
            rows = [[str(c or "") for c in r] for r in data[1:]]
            rect_grid = []
        if heads and rows:
            if len(rect_grid) == len(data):
                header_rects = rect_grid[0]
                rects = rect_grid[1:]
            else:
                header_rects = []
                try:  # flat cell rects (order varies by fitz version): cluster into rows
                    rects = _rows_from_rects(flat, len(data))
                except Exception:
                    rects = []
            out.append(Table(page_number=number, headers=heads, rows=rows,
                             cells=rects, header_cells=header_rects))
        elif any(heads):
            out.append(Table(page_number=number, headers=heads, rows=[], cells=[]))
            band = bands[i]
            if band is None:
                continue
            top = band[0]
            later = [b[0] for j, b in enumerate(bands) if b and j != i and b[0] > top]
            bottom = min(later) if later else page.rect.height
            try:
                if words is None:
                    words = page.get_text("words")
                out.extend(find_word_tables_region(words, top, bottom, number, page.rect.height))
            except Exception:
                pass
    if out:
        return out  # ruled tables win; whitespace never double-counts
    return _word_tables_from_page(page, number, words=words)


def _word_tables_from_page(page, number: int, words: list | None = None) -> list[Table]:
    """Whitespace tables on drawing-less pages: header-anchored word blocks."""
    try:
        if words is None:
            words = page.get_text("words")
    except Exception:
        return []
    try:
        return find_word_tables(words, number, page.rect.height)
    except Exception:
        return []


_BOLD_FONT_TOKENS = ("bold", "black", "heavy", "demi", "medi", "semi", "bx")


def _segment_stats(spans: list[dict]) -> tuple[str, tuple[float, float, float, float], float, bool]:
    """Build text, bbox, weighted font_size, and bold flag for a line segment."""
    text = "".join(s.get("text", "") for s in spans).strip()
    x0 = min(s["bbox"][0] for s in spans)
    y0 = min(s["bbox"][1] for s in spans)
    x1 = max(s["bbox"][2] for s in spans)
    y1 = max(s["bbox"][3] for s in spans)
    bbox = (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
    sizes: list[tuple[float, int]] = []
    bold_chars = 0
    total_chars = 0
    for s in spans:
        st = (s.get("text") or "").strip()
        if not st:
            continue
        n = len(st)
        sz = float(s.get("size", 0.0) or 0.0)
        sizes.append((sz, n))
        total_chars += n
        flags = int(s.get("flags", 0) or 0)
        fname = (s.get("font") or "").lower()
        if (flags & 16) or any(tok in fname for tok in _BOLD_FONT_TOKENS):
            bold_chars += n
    font_size = 0.0
    if sizes and total_chars:
        sizes.sort(key=lambda it: it[0])
        half = total_chars / 2.0
        acc = 0
        for sz, n in sizes:
            acc += n
            if acc >= half:
                font_size = round(sz, 1)
                break
    return text, bbox, font_size, bool(total_chars and bold_chars * 2 >= total_chars)


_DOTTED_BOLD_RUNIN_RE = __import__("re").compile(r"^\d+(?:\.\d+)+\.?\s+\S.*\.$")


def _is_bold_span(s: dict) -> bool:
    flags = int(s.get("flags", 0) or 0)
    if flags & 16:
        return True
    fname = (s.get("font") or "").lower()
    return any(tok in fname for tok in _BOLD_FONT_TOKENS)


def _split_line_spans(spans: list[dict], mat=None) -> list[list[dict]]:
    """Split a PyMuPDF line on large horizontal gaps or run-in bold dotted headings."""
    import fitz

    if mat is not None:
        transformed = []
        for s in spans:
            r = fitz.Rect(s["bbox"]) * mat
            transformed.append({**s, "bbox": (r.x0, r.y0, r.x1, r.y1)})
        spans = transformed

    segs: list[list[dict]] = []
    cur: list[dict] = []
    prev_ne: dict | None = None
    cur_fs = 10.0
    for s in spans:
        st = s.get("text") or ""
        if not st.strip():
            if cur:
                cur.append(s)
            continue
        sz = float(s.get("size", 0.0) or 0.0)
        if prev_ne is not None:
            gap = float(s["bbox"][0]) - float(prev_ne["bbox"][2])
            thresh = max(14.0, 1.8 * max(cur_fs, sz, 6.0))
            runin_split = False
            if (prev_ne.get("text") or "").strip().endswith(".") and _is_bold_span(prev_ne) and not _is_bold_span(s):
                cur_txt = "".join(x.get("text", "") for x in cur).strip()
                if len(cur_txt) <= 100 and _DOTTED_BOLD_RUNIN_RE.match(cur_txt):
                    runin_split = True
            if gap > thresh or runin_split:
                while cur and not (cur[-1].get("text") or "").strip():
                    cur.pop()
                if cur:
                    segs.append(cur)
                cur = [s]
                prev_ne = s
                cur_fs = sz or cur_fs
                continue
        cur.append(s)
        prev_ne = s
        if sz > 0:
            cur_fs = sz
    while cur and not (cur[-1].get("text") or "").strip():
        cur.pop()
    if cur:
        segs.append(cur)
    return segs


def _extract_blocks(page, reading_order: str) -> tuple[TextBlock, ...]:
    """Extract lightweight spatial TextBlocks ordered in reading order."""
    import fitz

    try:
        flags = fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_PRESERVE_WHITESPACE
        info = page.get_text("dict", flags=flags)
    except Exception:
        return ()
    rot = getattr(page, "rotation", 0) % 360
    mat = None
    if rot:
        dirs = [ln.get("dir", (1.0, 0.0)) for blk in info.get("blocks", ()) if blk.get("type") == 0 for ln in blk.get("lines", ())]
        if dirs and sum(1 for d in dirs if abs(d[0] - 1.0) > 0.2) * 2 > len(dirs):
            mat = page.rotation_matrix
    raw_items: list[tuple[str, tuple[float, float, float, float], float, bool]] = []
    for blk in info.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", ()):
            for seg in _split_line_spans(ln.get("spans", ()), mat=mat):
                text, bbox, fs, bold = _segment_stats(seg)
                if text:
                    raw_items.append((text, bbox, fs, bold))
    if not raw_items:
        return ()

    def _sort_key(it):
        return (round(it[1][1] / 2.0), it[1][0])

    if reading_order == "columns-2":
        rect = page.rect
        w, h = float(rect.width), float(rect.height)
        mid = float(rect.x0) + w / 2.0
        top_y = float(rect.y0) + 0.05 * h
        bot_y = float(rect.y1) - 0.05 * h
        top_items, bot_items, mid_items = [], [], []
        for it in raw_items:
            _, bb, _, _ = it
            if bb[3] <= top_y:
                top_items.append(it)
            elif bb[1] >= bot_y:
                bot_items.append(it)
            else:
                mid_items.append(it)
        rows_by_y: dict[int, list[tuple[float, float, float, float]]] = {}
        for _, bb, _, _ in mid_items:
            rows_by_y.setdefault(int(round(bb[1] / 6.0)), []).append(bb)
        first_two_col_y: float | None = None
        for _, bbs in sorted(rows_by_y.items()):
            has_l = any(b[2] <= mid + 20.0 and b[0] < mid for b in bbs)
            has_r = any(b[0] >= mid - 20.0 and b[2] > mid for b in bbs)
            if has_l and has_r:
                first_two_col_y = min(b[1] for b in bbs)
                break
        left_items, right_items = [], []
        for it in mid_items:
            _, bb, _, _ = it
            if first_two_col_y is not None and bb[1] < first_two_col_y - 3.0 and bb[3] <= first_two_col_y + 2.0:
                top_items.append(it)
            elif (bb[0] + bb[2]) / 2.0 < mid:
                left_items.append(it)
            else:
                right_items.append(it)
        ordered = (
            sorted(top_items, key=_sort_key)
            + sorted(left_items, key=_sort_key)
            + sorted(right_items, key=_sort_key)
            + sorted(bot_items, key=_sort_key)
        )
    else:
        ordered = sorted(raw_items, key=_sort_key)

    return tuple(
        TextBlock(text=t, bbox=bb, font_size=fs, bold=bd, line_no=idx)
        for idx, (t, bb, fs, bd) in enumerate(ordered)
    )


def parse_pdf(data: bytes, ocr_lang: str = "eng") -> Document:
    import fitz  # PyMuPDF

    doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        if doc.is_encrypted:
            raise EncryptedPDF("PDF is encrypted.")
        pages, tables = [], []
        raw, orders, is_ocr, imagelist, page_blocks = [], [], [], [], []
        ocr_pages, ocr_attempted, ocr_rotated, ocr_ms = [], [], [], 0.0
        for i, page in enumerate(doc, start=1):
            try:
                legacy = page.get_text("text") or ""
            except Exception:
                legacy = ""
            has_text = bool(legacy.split())
            page_words = None
            if has_text and not (getattr(page, "rotation", 0) % 360):
                try:
                    page_words = page.get_text("words")
                except Exception:
                    page_words = None
            tables.extend(_tables_from_pdf_page(page, i, words=page_words))
            imagelist.append(_page_images(page))
            if has_text:
                text, order = _reorder_page(page, legacy, words=page_words)
                raw.append(text)
                orders.append(order)
                is_ocr.append(False)
                page_blocks.append(_extract_blocks(page, order))
                continue
            ocr_attempted.append(i)  # imageless page: OCR or nothing
            otext, status, ms = _ocr_page(page, ocr_lang)
            ocr_ms += ms
            page_blocks.append(())
            if otext:
                ocr_pages.append(i)
                if getattr(page, "rotation", 0) % 360:
                    ocr_rotated.append(i)
                raw.append(otext)
                orders.append("ocr")
                is_ocr.append(True)
            else:
                raw.append("")
                orders.append(f"ocr-{status}")
                is_ocr.append(False)
        multi = len(raw) > 1
        # Throwaway doc: boilerplate needs Document shape; skip set feeds scripts.
        probe = Document(format="PDF",
                         pages=[Page(number=i, text=t) for i, t in enumerate(raw, start=1)],
                         tables=tables)
        skip = probe.boilerplate_lines
        scripts, shares, raw_shares = [], [], []
        for p in probe.pages:
            s, share = _scripts_of(p.text, skip)
            scripts.append(s)
            raw_shares.append(share)
            shares.append(round(share, 3))
        counts = [_units(t, sh) for t, sh in zip(raw, raw_shares)]
        total_words = sum(counts)
        pages = [Page(number=i, text=t, ocr=is_ocr[i - 1],
                      # sparse only if tiny AND a small fraction (covers/maps, not short docs)
                      sparse=bool(multi and n < 30 and n < total_words * 0.1),
                      blocks=page_blocks[i - 1])
                 for i, (t, n) in enumerate(zip(raw, counts), start=1)]
        if not any(p.text.strip() for p in pages):
            if ocr_attempted and _tesseract_version() is None:
                raise NoTextLayer("No text content found (scanned image? "
                                  "install tesseract for OCR fallback).")
            if ocr_attempted:
                raise NoTextLayer("No text content found (OCR fallback found no text).")
            raise NoTextLayer("No text content found (scanned image? OCR not yet supported).")
        prov = Provenance(
            reading_order=tuple(orders), ocr_pages=tuple(ocr_pages),
            ocr_attempted=tuple(ocr_attempted), ocr_rotated=tuple(ocr_rotated),
            ocr_engine=_tesseract_version() or "none", ocr_ms=round(ocr_ms),
            sparse_pages=tuple(p.number for p in pages if p.sparse),
            images=tuple(imagelist), scripts=tuple(scripts),
            cjk_share=tuple(shares))
        meta = {"ingest": prov.as_dict()}
        return Document(format="PDF", pages=pages, tables=tables, meta=meta)
    finally:
        doc.close()
