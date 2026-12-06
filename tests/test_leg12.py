"""Unit tests for Leg 12: pluggable OcrEngine, homoglyph-safe grounding, native HTML & DOCX."""
from __future__ import annotations

import io
import time
import zipfile

import fitz
import pytest

from qleric import grounding, parse, query, table_to_json, to_ir
from qleric.documents import Document, Page
from qleric.ingest.errors import LowQualityScan
from qleric.ingest.ocr import (
    OcrEngine,
    OcrPageResult,
    OcrWord,
    TesseractOcrEngine,
    finalize_ocr_result,
)
from qleric.packs import CONTRACT_FIELDS


class _MockOcrEngine:
    """Deterministic pluggable OcrEngine stub for offline protocol & quality tests."""

    def __init__(self, words: list[OcrWord], *, conf: float = 0.92) -> None:
        self._words = words
        self._conf = conf

    @property
    def name(self) -> str:
        return "mock-cpu-ocr"

    def is_available(self) -> bool:
        return True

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
        return finalize_ocr_result(
            self._words,
            mean_conf=self._conf,
            engine=self.name,
            page_width=page_width,
            page_height=page_height,
        )


def _scanned_page_pdf(text_lines: list[str] | None = None, *, blank: bool = False) -> bytes:
    """Build a single-page PDF containing only a raster image (no text layer)."""
    src = fitz.open()
    sp = src.new_page(width=612, height=792)
    if not blank:
        y = 72
        for ln in (text_lines or ["This Agreement is governed by the laws of Texas."]):
            sp.insert_text((72, y), ln, fontsize=14)
            y += 22
    pix = sp.get_pixmap(matrix=fitz.Matrix(2, 2))
    img_pdf = fitz.open()
    pg = img_pdf.new_page(width=612, height=792)
    pg.insert_image(pg.rect, pixmap=pix)
    return img_pdf.tobytes()


class TestHomoglyphGroundingSecurity:
    def test_ocr_tolerant_quarantined_to_ocr_pages_only(self) -> None:
        digital_page = Page(number=1, text="Aggregate liabil1ty shall not exceed $5,000,000.", ocr=False)
        scanned_page = Page(number=1, text="Aggregate liabil1ty shall not exceed $5,000,000.", ocr=True)

        needle = "Aggregate liability shall not exceed $5,000,000"
        # Born-digital page MUST reject homoglyph drift even with ocr_tolerant=True
        assert grounding.locate(needle, [digital_page], exact=True, ocr_tolerant=True) is None
        # Scanned page MUST accept confined alphabetic homoglyph when numeric+negation lock holds
        hit = grounding.locate(needle, [scanned_page], exact=True, ocr_tolerant=True)
        assert hit is not None and hit["page_number"] == 1

    def test_hostile_ocr_attacks_rejected_under_ocr_tolerant(self) -> None:
        # 1. Mutated digit / currency
        p_50m = Page(number=1, text="In no event shall aggregate liabil1ty exceed $50,000,000.", ocr=True)
        assert grounding.locate(
            "aggregate liability shall exceed $5,000,000", [p_50m], exact=False, ocr_tolerant=True,
        ) is None
        assert grounding.locate("$5,000", [p_50m], exact=True, ocr_tolerant=True) is None

        # 2. Mutated date / count
        p_date = Page(number=1, text="Th1s Agreement expires on December 31, 2026.", ocr=True)
        assert grounding.locate(
            "This Agreement expires on December 31, 2025", [p_date], exact=True, ocr_tolerant=True,
        ) is None

        # 3. Flipped negation (including homoglyph n0t)
        p_neg = Page(number=1, text="Party A shall n0t terminate th1s Agreement early.", ocr=True)
        assert grounding.locate(
            "Party A shall terminate this Agreement early", [p_neg], exact=False, ocr_tolerant=True,
        ) is None
        assert grounding.locate(
            "Party A shall terminate this Agreement early", [p_neg], exact=True, ocr_tolerant=True,
        ) is None

        # 4. Page soup (tight bounded-window lock preserved under ocr_tolerant)
        soup = Page(
            number=1,
            text=(
                "Section 1. The aggregate revenue of Company A is audited yearly. "
                + ("Routine operational reporting and notices apply hereunder. " * 25)
                + "Section 9. Liabil1ty of Vendor shall not exceed $5,000,000."
            ),
            ocr=True,
        )
        assert grounding.locate(
            "aggregate liability shall exceed $5,000,000", [soup], exact=False, ocr_tolerant=True,
        ) is None


class TestPluggableOcrAndMixedPdf:
    def test_protocol_mixed_pdf_routing_and_72pt_blocks(self) -> None:
        words_p2 = [
            OcrWord("Section", (60.0, 80.0, 120.0, 96.0), 0.94, 1, 1, 1),
            OcrWord("7", (124.0, 80.0, 134.0, 96.0), 0.94, 1, 1, 1),
            OcrWord("now", (138.0, 80.0, 170.0, 96.0), 0.94, 1, 1, 1),
            OcrWord("read5:", (174.0, 80.0, 220.0, 96.0), 0.91, 1, 1, 1),
            OcrWord("aggregate", (60.0, 102.0, 140.0, 118.0), 0.93, 1, 1, 2),
            OcrWord("liabil1ty", (145.0, 102.0, 210.0, 118.0), 0.89, 1, 1, 2),
            OcrWord("shall", (215.0, 102.0, 250.0, 118.0), 0.95, 1, 1, 2),
            OcrWord("not", (255.0, 102.0, 280.0, 118.0), 0.96, 1, 1, 2),
            OcrWord("exceed", (285.0, 102.0, 340.0, 118.0), 0.95, 1, 1, 2),
            OcrWord("$7,500,000.", (345.0, 102.0, 440.0, 118.0), 0.97, 1, 1, 2),
        ]
        eng = _MockOcrEngine(words_p2, conf=0.93)
        assert isinstance(eng, OcrEngine)

        # Page 1: born-digital; Page 2: scanned image only
        d = fitz.open()
        p1 = d.new_page(width=612, height=792)
        p1.insert_text((72, 72), "Governing Law: This agreement is governed by the laws of Delaware.", fontsize=12)
        scan_doc = fitz.open("pdf", _scanned_page_pdf(["Placeholder image page"]))
        d.insert_pdf(scan_doc)

        doc = parse(d.tobytes(), "pdf", ocr_engine=eng)
        assert doc.pages[0].ocr is False
        assert doc.pages[1].ocr is True
        assert len(doc.pages[1].blocks) == 2
        assert all(0.0 <= b.bbox[0] < b.bbox[2] <= 612.0 for b in doc.pages[1].blocks)
        assert doc.meta["ocr_confidence"] == {2: 0.93}

        fields = [f for f in CONTRACT_FIELDS if f["name"] in ("governing_law", "cap_on_liability")]
        res = query(doc, fields, None, deep=False)["fields"]
        assert res["governing_law"]["value"] == "Delaware"
        assert res["governing_law"]["page_number"] == 1
        assert res["cap_on_liability"]["grounded"] is True
        assert "$7,500,000" in res["cap_on_liability"]["value"]
        assert res["cap_on_liability"]["page_number"] == 2

    def test_low_quality_scan_abstention(self) -> None:
        noisy_words = [
            OcrWord(f"tok{i}", (50.0 + i * 20, 80.0, 68.0 + i * 20, 94.0), 0.31, 1, 1, 1)
            for i in range(6)
        ]
        bad_eng = _MockOcrEngine(noisy_words, conf=0.31)
        pdf_bytes = _scanned_page_pdf(["Garbled scan"])
        with pytest.raises(LowQualityScan):
            parse(pdf_bytes, "pdf", ocr_engine=bad_eng)

        # In a mixed doc, low-quality scanned page marks sparse & reading_order="ocr-low-quality"
        d = fitz.open()
        p1 = d.new_page(width=612, height=792)
        p1.insert_text((72, 72), "Page 1 has clean digital governing law in the State of New York.", fontsize=12)
        d.insert_pdf(fitz.open("pdf", pdf_bytes))
        mixed = parse(d.tobytes(), "pdf", ocr_engine=bad_eng)
        assert mixed.pages[1].sparse is True
        assert mixed.meta["ingest"]["reading_order"][1] == "ocr-low-quality"

    @pytest.mark.skipif(not TesseractOcrEngine().is_available(), reason="tesseract absent")
    def test_real_tesseract_image_and_pdf(self) -> None:
        pdf_bytes = _scanned_page_pdf([
            "Governing Law. This Agreement shall be governed by",
            "and construed under the laws of the State of Delaware.",
        ])
        doc = parse(pdf_bytes, "pdf")
        assert doc.pages[0].ocr is True
        assert len(doc.pages[0].blocks) >= 2
        assert doc.meta["ocr_confidence"][1] >= 0.45

        pix = fitz.open("pdf", pdf_bytes)[0].get_pixmap(matrix=fitz.Matrix(2, 2))
        png_doc = parse(pix.tobytes("png"), "png")
        assert png_doc.format == "PNG"
        assert png_doc.pages[0].ocr is True
        assert "Delaware" in png_doc.pages[0].text


class TestNativeHtmlAndDocx:
    def test_html_sec_layout_filter_currency_fusion_and_speed(self) -> None:
        html = b"""<!DOCTYPE html>
<html>
<head><title>10-K</title><script>var x = 1;</script><ix:hidden>999999</ix:hidden></head>
<body>
  <table role="presentation"><tr><td>Wrapper navigation header</td></tr></table>
  <table><tr><td>Single row spacer banner</td></tr></table>
  <table>
    <tr><td>(a)</td><td>Long narrative risk factor paragraph explaining general macroeconomic conditions across markets worldwide without tabular numbers.</td></tr>
    <tr><td>(b)</td><td>Second long bullet narrative paragraph detailing operational uncertainties and compliance disclosures.</td></tr>
  </table>
  <h1>Item 8. Financial Statements</h1>
  <p>Consolidated revenue was <ix:nonFraction>2,400</ix:nonFraction> million under <span style="font-weight:bold">Delaware</span> law.</p>
  <p style="display:none">Hidden phantom $99,999,999 value</p>
  <hr style="page-break-after:always"/>
  <h2>Schedule A</h2>
  <table>
    <tr><th rowspan="2">Metric</th><th colspan="6">Fiscal Year Ended</th></tr>
    <tr><th colspan="3">2024</th><th colspan="3">2025</th></tr>
    <tr><td>Total Net Loss</td><td>$(</td><td>1,250</td><td>)</td><td>$</td><td>3,400</td><td></td></tr>
    <tr><td>Operating Cash</td><td>$</td><td>800</td><td></td><td>$</td><td>950</td><td></td></tr>
  </table>
</body>
</html>"""
        t0 = time.perf_counter()
        doc = parse(html, "html")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 30.0
        assert doc.format == "HTML"
        assert len(doc.pages) == 2
        assert "Hidden phantom" not in doc.full_text
        # All 3 layout tables filtered out; only the real financial table remains
        assert len(doc.tables) == 1
        tbl = doc.tables[0]
        assert tbl.headers == ["Metric", "Fiscal Year Ended", "Fiscal Year Ended"]
        assert tbl.rows[0] == ["Metric", "2024", "2025"]
        assert tbl.rows[1] == ["Total Net Loss", "$(1,250)", "$3,400"]
        assert tbl.rows[2] == ["Operating Cash", "$800", "$950"]
        j = table_to_json(tbl)
        assert j["rows"]
        ir = to_ir(doc)
        assert len(ir["tables"]) == 1

    def test_docx_gridspan_vmerge_and_track_changes(self) -> None:
        doc_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>1. Term and Expiration</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>The Agreement shall terminate on </w:t></w:r>
      <w:del w:id="1" w:author="CounselA" w:date="2026-01-10T10:00:00Z"><w:r><w:delText>December 31, 2025</w:delText></w:r></w:del>
      <w:ins w:id="2" w:author="CounselB" w:date="2026-01-11T12:00:00Z"><w:r><w:t>June 30, 2027</w:t></w:r></w:ins>
      <w:r><w:t>.</w:t></w:r>
    </w:p>
    <w:p><w:r><w:br w:type="page"/></w:r></w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading2"/></w:pPr>
      <w:r><w:t>2. Limitation of Liability</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>In no event shall aggregate liability exceed </w:t></w:r>
      <w:del w:id="3" w:author="CounselA"><w:r><w:delText>$2,000,000</w:delText></w:r></w:del>
      <w:ins w:id="4" w:author="CounselB"><w:r><w:t>$8,500,000</w:t></w:r></w:ins>
      <w:r><w:t>.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Category</w:t></w:r></w:p></w:tc>
        <w:tc><w:pPr><w:gridSpan w:val="2"/></w:pPr><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Amounts</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Cloud</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Tier A</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>$100,000</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p><w:r><w:t/></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Tier B</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:del><w:r><w:delText>$150,000</w:delText></w:r></w:del><w:ins><w:r><w:t>$225,000</w:t></w:r></w:ins></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
        styles_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr></w:style>
</w:styles>"""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
            zf.writestr("word/styles.xml", styles_xml)

        t0 = time.perf_counter()
        doc = parse(buf.getvalue(), "docx")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 30.0
        assert len(doc.pages) == 2
        assert doc.pages[0].blocks[0].bold is True
        assert doc.tables[0].headers == ["Category", "Amounts", "Amounts"]
        assert doc.tables[0].rows == [
            ["Cloud", "Tier A", "$100,000"],
            ["Cloud", "Tier B", "$225,000"],
        ]
        revs = doc.meta["revisions"]
        assert len(revs) == 3
        assert revs[0]["type"] == "replace"
        assert revs[0]["deleted"] == "December 31, 2025" and revs[0]["inserted"] == "June 30, 2027"

        fields = [f for f in CONTRACT_FIELDS if f["name"] in ("expiration_date", "cap_on_liability")]
        res = query(doc, fields, None, deep=False)["fields"]
        assert res["expiration_date"]["grounded"] is True
        assert "6/30/2027" in res["expiration_date"]["value"] or "June 30, 2027" in res["expiration_date"]["value"]
        assert res["cap_on_liability"]["grounded"] is True
        assert "$8,500,000" in res["cap_on_liability"]["value"]
        assert "$2,000,000" not in res["cap_on_liability"]["value"]
