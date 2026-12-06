"""Pluggable OCR engine protocol and word-bbox scan ingest."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import subprocess
import tempfile
import time
from typing import Protocol, runtime_checkable

from .errors import LowQualityScan, NoTextLayer
from .provenance import PageImages, Provenance
from .scripts import _scripts_of, _units
from .types import Document, Page, Table, TextBlock

logger = logging.getLogger(__name__)

_OCR_DPI = 300.0
_OCR_MAX_SIDE = 3300.0  # px cap on the rendered long edge (memory guard)
_OCR_TIMEOUT = 30  # seconds per page
_OCR_MIN_WORDS = 5
_OCR_MIN_CONF = 30.0  # tesseract 0..100 scale
_OCR_MIN_MEAN_CONF = 0.45  # normalized 0..1 quality floor
_OCR_MAX_GARBLED_RATIO = 0.55
_TESSERACT = None  # cached version string, False when the binary is missing
_BASIC_PUNCT = frozenset(".,;:!?$€£%()-/'\"&+#@*")


@dataclass(frozen=True)
class OcrWord:
    """Single recognized OCR word with page-space (72pt) coordinates and confidence."""

    text: str
    bbox: tuple[float, float, float, float]
    conf: float
    block_num: int = 0
    par_num: int = 0
    line_num: int = 0


@dataclass(frozen=True)
class OcrPageResult:
    """Structured OCR result for a single rendered page or image."""

    text: str
    words: tuple[OcrWord, ...] = ()
    blocks: tuple[TextBlock, ...] = ()
    mean_conf: float = 0.0
    status: str = "ok"  # ok | empty | low-quality | unavailable | failed
    ms: float = 0.0
    engine: str = "none"


@runtime_checkable
class OcrEngine(Protocol):
    """Protocol for optional zero-mandatory-dependency CPU OCR backends."""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def ocr_image(
        self,
        png_bytes: bytes,
        *,
        lang: str = "eng",
        page_width: float = 612.0,
        page_height: float = 792.0,
        img_width: int = 0,
        img_height: int = 0,
    ) -> OcrPageResult: ...


def _set_unavailable() -> None:
    """Mark the tesseract binary missing without touching other cache states."""
    global _TESSERACT
    _TESSERACT = False


def _tesseract_version():
    """Tesseract version string, or None when the binary is unavailable."""
    global _TESSERACT
    if _TESSERACT is None:
        try:
            p = subprocess.run(["tesseract", "--version"], capture_output=True,
                               timeout=10, text=True)
            _TESSERACT = (p.stdout or "").splitlines()[0] if p.returncode == 0 else False
        except Exception:
            _TESSERACT = False
    return _TESSERACT or None


def _is_garbled_token(token: str) -> bool:
    if len(token) < 2:
        return False
    good = sum(1 for c in token if (c.isascii() and (c.isalnum() or c in _BASIC_PUNCT)))
    return good * 2 < len(token)


def build_ocr_blocks_and_text(
    words: list[OcrWord] | tuple[OcrWord, ...],
    *,
    page_width: float = 612.0,
    page_height: float = 792.0,
) -> tuple[str, tuple[TextBlock, ...]]:
    """Group OCR words into line TextBlocks and run 2D XY-Cut reading order."""
    if not words:
        return "", ()
    grouped: dict[tuple[int, int, int], list[OcrWord]] = {}
    ordered_keys: list[tuple[int, int, int]] = []
    for w in words:
        key = (w.block_num, w.par_num, w.line_num)
        if key not in grouped:
            grouped[key] = []
            ordered_keys.append(key)
        grouped[key].append(w)

    raw_blocks: list[TextBlock] = []
    for idx, key in enumerate(ordered_keys):
        ws = sorted(grouped[key], key=lambda item: (item.bbox[0], item.bbox[1]))
        txt = " ".join(w.text for w in ws if w.text).strip()
        if not txt:
            continue
        x0 = min(w.bbox[0] for w in ws)
        y0 = min(w.bbox[1] for w in ws)
        x1 = max(w.bbox[2] for w in ws)
        y1 = max(w.bbox[3] for w in ws)
        fs = max(6.0, round((y1 - y0) * 0.85, 1)) if y1 > y0 else 10.0
        raw_blocks.append(
            TextBlock(
                text=txt,
                bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                font_size=fs,
                bold=False,
                line_no=len(raw_blocks),
            )
        )
    if not raw_blocks:
        return "", ()
    if len(raw_blocks) >= 2:
        try:
            from qleric.layout.reading import order_blocks

            ordered = order_blocks(raw_blocks, page_width=page_width, page_height=page_height)
            blocks = tuple(
                TextBlock(text=b.text, bbox=b.bbox, font_size=b.font_size, bold=b.bold, line_no=i)
                for i, b in enumerate(ordered)
            )
        except Exception:
            blocks = tuple(raw_blocks)
    else:
        blocks = tuple(raw_blocks)
    return "\n".join(b.text for b in blocks), blocks


def _tsv_parse(
    tsv: str,
    *,
    page_width: float = 612.0,
    page_height: float = 792.0,
    img_width: int = 0,
    img_height: int = 0,
) -> tuple[list[OcrWord], float, int, float]:
    """Parse tesseract TSV (level 5 = word) into scaled OcrWords + quality stats."""
    sx = (page_width / img_width) if (img_width > 0 and page_width > 0) else (72.0 / _OCR_DPI)
    sy = (page_height / img_height) if (img_height > 0 and page_height > 0) else (72.0 / _OCR_DPI)
    kept: list[OcrWord] = []
    all_confs: list[float] = []
    kept_confs: list[float] = []
    garbled = 0
    total_raw_words = 0

    for row in (tsv or "").splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5":
            continue
        try:
            conf_raw = float(parts[10])
        except ValueError:
            continue
        word = parts[11].strip()
        if not word:
            continue
        total_raw_words += 1
        conf_norm = max(0.0, min(1.0, conf_raw / 100.0)) if conf_raw >= 0 else 0.0
        if conf_raw >= 0:
            all_confs.append(conf_norm)
        if conf_raw < _OCR_MIN_CONF:
            continue
        try:
            bnum = int(parts[2])
            pnum = int(parts[3])
            lnum = int(parts[4])
            left = float(parts[6])
            top = float(parts[7])
            width = max(1.0, float(parts[8]))
            height = max(1.0, float(parts[9]))
        except ValueError:
            continue
        bbox = (
            round(left * sx, 2),
            round(top * sy, 2),
            round((left + width) * sx, 2),
            round((top + height) * sy, 2),
        )
        kept.append(OcrWord(text=word, bbox=bbox, conf=conf_norm, block_num=bnum, par_num=pnum, line_num=lnum))
        kept_confs.append(conf_norm)
        if _is_garbled_token(word):
            garbled += 1

    mean_conf = (sum(all_confs) / len(all_confs)) if all_confs else 0.0
    if not kept_confs:
        mean_conf = 0.0 if not all_confs else mean_conf
    garbled_ratio = (garbled / len(kept)) if kept else 0.0
    return kept, mean_conf, total_raw_words, garbled_ratio


def _tsv_text(tsv: str) -> tuple[str, float, int]:
    """Legacy line-text TSV parser preserved for callers expecting (text, mean_conf_100, n)."""
    lines, cur, key, confs = [], [], None, []
    for row in (tsv or "").splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5":
            continue
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        word = parts[11].strip()
        if not word:
            continue
        k = (parts[2], parts[3], parts[4])
        if k != key:
            if cur:
                lines.append(" ".join(cur))
            cur, key = [], k
        if conf >= _OCR_MIN_CONF:
            cur.append(word)
            confs.append(conf)
    if cur:
        lines.append(" ".join(cur))
    mean = sum(confs) / len(confs) if confs else 0.0
    return "\n".join(lines), mean, len(confs)


class TesseractOcrEngine:
    """Default zero-Python-dep OcrEngine wrapping the system tesseract CLI."""

    @property
    def name(self) -> str:
        return _tesseract_version() or "tesseract-unavailable"

    def is_available(self) -> bool:
        return _tesseract_version() is not None

    def ocr_image(
        self,
        png_bytes: bytes,
        *,
        lang: str = "eng",
        page_width: float = 612.0,
        page_height: float = 792.0,
        img_width: int = 0,
        img_height: int = 0,
    ) -> OcrPageResult:
        ver = _tesseract_version()
        if ver is None:
            return OcrPageResult(text="", status="unavailable", engine="none")
        t0 = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                f.write(png_bytes)
                path = f.name
            try:
                p = subprocess.run(
                    ["tesseract", path, "stdout", "-l", lang, "tsv"],
                    capture_output=True,
                    timeout=_OCR_TIMEOUT,
                )
            finally:
                os.unlink(path)
        except FileNotFoundError:
            _set_unavailable()
            return OcrPageResult(text="", status="unavailable", engine="none")
        except Exception as e:
            logger.debug("ocr run failed: %s", e)
            return OcrPageResult(text="", status="failed", engine=ver)
        ms = (time.perf_counter() - t0) * 1000.0
        if p.returncode != 0:
            return OcrPageResult(text="", status="failed", ms=ms, engine=ver)
        try:
            words, mean_conf, raw_n, garbled_ratio = _tsv_parse(
                p.stdout.decode("utf-8", "replace"),
                page_width=page_width,
                page_height=page_height,
                img_width=img_width,
                img_height=img_height,
            )
        except Exception:
            return OcrPageResult(text="", status="failed", ms=ms, engine=ver)
        return finalize_ocr_result(
            words,
            mean_conf=mean_conf,
            raw_count=raw_n,
            garbled_ratio=garbled_ratio,
            ms=ms,
            engine=ver,
            page_width=page_width,
            page_height=page_height,
        )


def finalize_ocr_result(
    words: list[OcrWord] | tuple[OcrWord, ...],
    *,
    mean_conf: float,
    raw_count: int | None = None,
    garbled_ratio: float | None = None,
    ms: float = 0.0,
    engine: str = "custom",
    page_width: float = 612.0,
    page_height: float = 792.0,
) -> OcrPageResult:
    """Validate word count/confidence/noise floors and build XY-Cut OCR TextBlocks."""
    raw_n = len(words) if raw_count is None else raw_count
    if raw_n < _OCR_MIN_WORDS and len(words) < _OCR_MIN_WORDS:
        return OcrPageResult(
            text="",
            words=(),
            blocks=(),
            mean_conf=round(mean_conf, 4),
            status="empty",
            ms=ms,
            engine=engine,
        )
    if garbled_ratio is None:
        garbled_ratio = (
            sum(1 for w in words if _is_garbled_token(w.text)) / len(words)
            if words else 0.0
        )
    if mean_conf < _OCR_MIN_MEAN_CONF or (len(words) >= 8 and garbled_ratio > _OCR_MAX_GARBLED_RATIO) or len(words) < _OCR_MIN_WORDS:
        return OcrPageResult(
            text="",
            words=(),
            blocks=(),
            mean_conf=round(mean_conf, 4),
            status="low-quality",
            ms=ms,
            engine=engine,
        )
    text, blocks = build_ocr_blocks_and_text(words, page_width=page_width, page_height=page_height)
    if not text.strip():
        return OcrPageResult(
            text="",
            words=(),
            blocks=(),
            mean_conf=round(mean_conf, 4),
            status="empty",
            ms=ms,
            engine=engine,
        )
    return OcrPageResult(
        text=text,
        words=tuple(words),
        blocks=blocks,
        mean_conf=round(mean_conf, 4),
        status="ok",
        ms=ms,
        engine=engine,
    )


def _ocr_page_rich(page, lang: str = "eng", *, engine: OcrEngine | None = None) -> OcrPageResult:
    """Render one imageless PyMuPDF page to grayscale PNG and run OcrEngine."""
    import fitz

    eng = engine if engine is not None else TesseractOcrEngine()
    if not eng.is_available():
        return OcrPageResult(text="", status="unavailable", engine="none")
    try:
        rect = page.rect
        zoom = min(_OCR_DPI / 72.0, _OCR_MAX_SIDE / max(rect.width, rect.height, 1))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
        img_w, img_h = pix.width, pix.height
        png = pix.tobytes("png")
        del pix
    except Exception as e:
        logger.debug("ocr render failed: %s", e)
        return OcrPageResult(text="", status="failed", engine=eng.name)
    return eng.ocr_image(
        png,
        lang=lang,
        page_width=float(rect.width or 612.0),
        page_height=float(rect.height or 792.0),
        img_width=img_w,
        img_height=img_h,
    )


def _ocr_page(page, lang: str = "eng") -> tuple[str, str, float]:
    """Legacy wrapper returning (text, status, ms) for one imageless page."""
    res = _ocr_page_rich(page, lang)
    return res.text, res.status, res.ms


def ocr_words_to_tables(
    words: tuple[OcrWord, ...] | list[OcrWord],
    page_number: int,
    page_height: float,
) -> list[Table]:
    """Extract whitespace tables from OCR word coordinates when multi-column rows align."""
    if len(words) < 6:
        return []
    try:
        from qleric.tables.segments import find_word_tables

        wtuples = [
            (w.bbox[0], w.bbox[1], w.bbox[2], w.bbox[3], w.text, w.block_num, w.line_num, idx)
            for idx, w in enumerate(words)
        ]
        return find_word_tables(wtuples, page_number, page_height)
    except Exception:
        return []


def parse_image(
    data: bytes,
    extension: str,
    ocr_lang: str = "eng",
    *,
    ocr_engine: OcrEngine | None = None,
) -> Document:
    """Ingest a standalone scanned image (PNG/JPG/TIF/BMP/WEBP) via OcrEngine."""
    import fitz

    eng = ocr_engine if ocr_engine is not None else TesseractOcrEngine()
    if not eng.is_available():
        raise NoTextLayer("OCR engine unavailable for image intake.")
    try:
        pix = fitz.Pixmap(data)
    except Exception as e:
        raise NoTextLayer(f"Could not decode image: {e}") from e
    try:
        if pix.alpha:
            rgb = fitz.Pixmap(fitz.csRGB, pix)
            pix = fitz.Pixmap(fitz.csGRAY, rgb)
        elif pix.n > 1:
            pix = fitz.Pixmap(fitz.csGRAY, pix)
        img_w, img_h = pix.width, pix.height
        scale = min(1.0, 792.0 / max(img_w, img_h, 1))
        page_w = max(72.0, round(img_w * scale, 2))
        page_h = max(72.0, round(img_h * scale, 2))
        png = pix.tobytes("png")
    finally:
        del pix

    res = eng.ocr_image(
        png,
        lang=ocr_lang,
        page_width=page_w,
        page_height=page_h,
        img_width=img_w,
        img_height=img_h,
    )
    if res.status == "low-quality":
        raise LowQualityScan(f"Scanned image below OCR confidence floor (mean_conf={res.mean_conf:.2f} < 0.45).")
    if res.status != "ok" or not res.text.strip():
        raise NoTextLayer(f"OCR image intake yielded no readable text ({res.status}).")

    script, share = _scripts_of(res.text, set())
    page = Page(number=1, text=res.text, ocr=True, blocks=res.blocks)
    tables = ocr_words_to_tables(res.words, 1, page_h)
    prov = Provenance(
        parser="ocr-image",
        reading_order=("ocr",),
        ocr_pages=(1,),
        ocr_attempted=(1,),
        ocr_rotated=(),
        ocr_engine=res.engine or eng.name,
        ocr_ms=round(res.ms),
        sparse_pages=(),
        images=(PageImages(total=0, placements=()),),
        scripts=(script,),
        cjk_share=(round(share, 3),),
    )
    meta = {
        "ingest": prov.as_dict(),
        "ocr_confidence": {1: round(res.mean_conf, 3)},
    }
    return Document(format=extension.upper().lstrip("."), pages=[page], tables=tables, meta=meta)
