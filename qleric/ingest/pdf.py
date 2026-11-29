"""PDF intake: bytes -> pages with text, tables, provenance. Keyless, offline."""
from __future__ import annotations

import io

from .columns import _reorder_page
from .errors import EncryptedPDF, NoTextLayer
from .images import _page_images
from .ocr import _ocr_page, _tesseract_version
from .provenance import Provenance
from .scripts import _scripts_of, _units
from .types import Document, Page, Table
from qleric.tables.segments import _rect_band, _rows_from_rects, find_word_tables, find_word_tables_region


def _tables_from_pdf_page(page, number: int) -> list[Table]:
    try:
        # Lines-strategy needs vector rulings; drawing-less pages go straight
        # to whitespace segmentation. Ruled grids with headers but no body
        # rows fall back to whitespace below the header.
        if not page.get_drawings():
            return _word_tables_from_page(page, number)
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
    words = None
    bands = [_rect_band(fl) for _, fl in grids]
    for i, (data, flat) in enumerate(grids):
        heads = [str(c or "") for c in data[0]]
        rows = [[str(c or "") for c in r] for r in data[1:]]
        if heads and rows:
            try:  # flat cell rects (order varies by fitz version): cluster into rows
                rects = _rows_from_rects(flat, len(data))
            except Exception:
                rects = []
            out.append(Table(page_number=number, headers=heads, rows=rows, cells=rects))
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
    return _word_tables_from_page(page, number)


def _word_tables_from_page(page, number: int) -> list[Table]:
    """Whitespace tables on drawing-less pages: header-anchored word blocks."""
    try:
        words = page.get_text("words")
    except Exception:
        return []
    try:
        return find_word_tables(words, number, page.rect.height)
    except Exception:
        return []


def parse_pdf(data: bytes, ocr_lang: str = "eng") -> Document:
    import fitz  # PyMuPDF

    doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        if doc.is_encrypted:
            raise EncryptedPDF("PDF is encrypted.")
        pages, tables = [], []
        raw, orders, is_ocr, imagelist = [], [], [], []
        ocr_pages, ocr_attempted, ocr_rotated, ocr_ms = [], [], [], 0.0
        for i, page in enumerate(doc, start=1):
            try:
                legacy = page.get_text("text") or ""
            except Exception:
                legacy = ""
            tables.extend(_tables_from_pdf_page(page, i))
            imagelist.append(_page_images(page))
            if legacy.split():
                text, order = _reorder_page(page, legacy)
                raw.append(text)
                orders.append(order)
                is_ocr.append(False)
                continue
            ocr_attempted.append(i)  # imageless page: OCR or nothing
            otext, status, ms = _ocr_page(page, ocr_lang)
            ocr_ms += ms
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
                      sparse=bool(multi and n < 30 and n < total_words * 0.1))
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
