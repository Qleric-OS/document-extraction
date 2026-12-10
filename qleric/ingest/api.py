"""Public ingest entry point. Pack-agnostic: bytes + extension -> Document."""
from __future__ import annotations

from .docx import parse_docx
from .ocr import OcrEngine, parse_image
from .pdf import parse_pdf
from .types import Document

_IMAGE_EXTS = frozenset({"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"})


def parse(
    data: bytes,
    extension: str,
    ocr_lang: str = "eng",
    *,
    lazy: bool = False,
    ocr_engine: OcrEngine | None = None,
    ocr_max_pages: int | None = None,
    detect_strikethroughs: bool = False,
    extract_vectors: bool = False,
    **kw,
) -> Document:
    if kw.get("detect_struck") or kw.get("exclude_struck") or kw.get("strikethroughs"):
        detect_strikethroughs = True
    if kw.get("vectors") or kw.get("extract_drawings") or kw.get("vector_regions"):
        extract_vectors = True
    ext = extension.lower().lstrip(".")
    if ext == "pdf":
        return parse_pdf(data, ocr_lang, lazy=lazy, ocr_engine=ocr_engine, ocr_max_pages=ocr_max_pages,
                         detect_strikethroughs=detect_strikethroughs, extract_vectors=extract_vectors)
    if ext == "docx":
        return parse_docx(data)
    if ext in ("html", "htm", "xhtml"):
        from .html import parse_html
        return parse_html(data)
    if ext in _IMAGE_EXTS:
        return parse_image(data, ext, ocr_lang, ocr_engine=ocr_engine)
    raise ValueError(f"Unsupported extension: {extension}")
