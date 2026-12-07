"""Document intake: PDF/DOCX bytes -> pages + text. Keyless, offline.

Canonical home is qleric.ingest; this module is a backward-compatible shim.
"""
from __future__ import annotations

from .ingest import (Document, EncryptedPDF, ImagePlacement, IngestError, LowQualityScan,
                     NoTextLayer, Page, PageImages, Provenance, Table, TextBlock)
from .ingest.api import parse
from .ingest.docx import parse_docx
from .ingest.pdf import parse_pdf
from .ingest.types import doc_cache_key

__all__ = ["Document", "EncryptedPDF", "ImagePlacement", "IngestError",
           "LowQualityScan", "NoTextLayer", "Page", "PageImages", "Provenance",
           "Table", "TextBlock", "doc_cache_key", "parse", "parse_docx", "parse_pdf"]
