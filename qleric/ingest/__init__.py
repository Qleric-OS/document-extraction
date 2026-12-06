"""Portable ingest: bytes + extension -> grounded Document. stdlib + fitz only."""
from __future__ import annotations

from .errors import EncryptedPDF, IngestError, LowQualityScan, NoTextLayer
from .provenance import INGEST_VERSION, ImagePlacement, PageImages, Provenance
from .types import Document, Page, Table, TextBlock

__all__ = ["Document", "EncryptedPDF", "INGEST_VERSION", "ImagePlacement",
           "IngestError", "LowQualityScan", "NoTextLayer", "Page", "PageImages",
           "Provenance", "Table", "TextBlock"]
