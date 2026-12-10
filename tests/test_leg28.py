"""Hermetic $0 unit tests for Phase 10 Leg 28: vectors, strikethroughs, chart tables."""
from __future__ import annotations

import copy
import time

import fitz

from qleric import (
    chart_value_field,
    ensure_vector_regions,
    export_proof,
    extract_chart_tables,
    extract_vector_regions,
    parse,
    query,
    select_chart_crops,
    select_visual_crops,
    verify_proof,
)
from qleric.ingest.vectors import (
    classify_cluster,
    extract_hstrokes,
    is_struck,
    is_underline,
    struck_coverage,
)
from qleric.verify.invariants import check_invariants


def _strike_pdf(old="$100", new="$200", *, underline=False):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 100), f"Old price {old} per unit")
    pg.insert_text((72, 130), f"New price {new} per unit")
    if underline:
        for w in pg.get_text("words"):
            if w[1] < 110:
                x0, y0, x1, y1 = w[:4]
                pg.draw_line((x0, y1 + 1.0), (x1, y1 + 1.0), width=1.0)
    else:
        for w in pg.get_text("words"):
            if old.strip("$ ") in w[4]:
                _, y0, _, y1 = w[:4]
                mid = 0.5 * (y0 + y1)
                pg.draw_line((70, mid), (250, mid), width=1.0)
                break
    raw = d.tobytes()
    d.close()
    return raw


def _checkbox_pdf(checked=True):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), "Executive Sign-Off Checkbox Approved?")
    pg.draw_rect(fitz.Rect(72, 100, 84, 112), width=1.2)
    if checked:
        pg.draw_line((74, 106), (79, 111), width=1.2)
        pg.draw_line((79, 111), (90, 100), width=1.2)
    raw = d.tobytes()
    d.close()
    return raw


def _sig_pdf(signed=True):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), "Authorized signature below:")
    pg.draw_line((72, 200), (250, 200), width=1.0)
    if signed:
        pg.draw_line((90, 195), (140, 185), width=1.0)
        pg.draw_line((140, 185), (180, 197), width=1.0)
    raw = d.tobytes()
    d.close()
    return raw


def _chart_pdf(q1=100, q2=120):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 30), "Quarterly sales chart")
    pg.draw_line((72, 300), (300, 300), width=1.0)
    pg.draw_line((72, 150), (72, 300), width=1.0)
    for i, h in enumerate([50, 70]):
        x = 90 + i * 60
        pg.draw_rect(fitz.Rect(x, 300 - h, x + 30, 300), fill=(0.2, 0.4, 0.8), width=0.5)
        pg.insert_text((x, 310), f"Q{i + 1} {[q1, q2][i]}")
    pg.insert_text((72, 330), f"Total sales {q1 + q2}")
    raw = d.tobytes()
    d.close()
    return raw


PRICE_FIELD = {"name": "price", "strategy": "local", "anchors": ["price"],
               "normalize": r"\$[\d,]+", "match_first": True, "retrieve": ["price"]}


class TestStrikeGeometry:
    def test_midband_coverage(self):
        box = [100.0, 100.0, 200.0, 112.0]  # h=12, band=[103.6,108.64]
        mid = [{"x0": 100.0, "x1": 200.0, "y": 106.0, "thickness": 1.0}]
        assert struck_coverage(box, mid) == 1.0
        assert is_struck(box, mid) is True
        # Partial 50% run fails the 75% gate.
        half = [{"x0": 100.0, "x1": 150.0, "y": 106.0, "thickness": 1.0}]
        assert is_struck(box, half) is False
        # Underline sits below the core band.
        under = [{"x0": 100.0, "x1": 200.0, "y": 113.0, "thickness": 1.0}]
        assert is_struck(box, under) is False
        assert is_underline(box, under) is True
        assert is_underline(box, mid) is False

    def test_thin_rect_counts(self):
        box = [0.0, 0.0, 100.0, 10.0]
        drawings = [{"items": [("re", [0.0, 4.0, 100.0, 5.2])], "width": 1.0, "rect": [0, 4, 100, 5.2]}]
        strokes = extract_hstrokes(drawings)
        assert len(strokes) == 1
        assert is_struck(box, strokes) is True

    def test_classify(self):
        assert classify_cluster([0, 0, 12, 12], [0]) == "checkbox"
        assert classify_cluster([0, 0, 180, 2], [0]) == "signature"
        assert classify_cluster([0, 0, 200, 150], list(range(6))) == "chart"
        assert classify_cluster([0, 0, 300, 300], list(range(10))) == "chart"

    def test_boxes_overlap_symmetric_horizontal_bar(self):
        from qleric.ingest.vectors import _boxes_overlap, cluster_drawings
        axis = (72.0, 100.0, 74.0, 300.0)
        bar = (74.0, 110.0, 180.0, 125.0)
        assert _boxes_overlap(axis, bar, 14.0) is True
        assert _boxes_overlap(bar, axis, 14.0) is True
        drawings = [{"rect": list(axis), "width": 1.0, "items": []},
                    {"rect": list(bar), "width": 1.0, "items": []}]
        assert cluster_drawings(drawings) == [[0, 1]]
        assert cluster_drawings(list(reversed(drawings))) == [[0, 1]]


class TestStruckDetection:
    def test_struck_vs_underline(self):
        raw = _strike_pdf()
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        texts = [s["text"] for s in doc.meta.get("struck_spans", [])]
        assert "$100" in texts
        assert not any("200" in t for t in texts)
        raw_u = _strike_pdf(underline=True)
        doc_u = parse(raw_u, "pdf", detect_strikethroughs=True)
        assert doc_u.meta.get("struck_spans") == []

    def test_lazy_zero_overhead(self):
        raw = _strike_pdf()
        t0 = time.perf_counter()
        doc = parse(raw, "pdf")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert "struck_spans" not in doc.meta
        assert "vector_regions" not in doc.meta
        assert dt_ms < 200.0  # single-page parse stays far under budget
        # Explicit opt-in populates.
        doc2 = parse(raw, "pdf", detect_strikethroughs=True, extract_vectors=True)
        assert isinstance(doc2.meta.get("struck_spans"), list)
        assert isinstance(doc2.meta.get("vector_regions"), list)

    def test_query_excludes_struck(self):
        raw = _strike_pdf()
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        res = query(doc, [dict(PRICE_FIELD)], raw, deep=False, coverage="fast",
                    detect_strikethroughs=True)
        assert res["fields"]["price"]["value"] == "$200"
        # Historical redline query returns the struck ink.
        fh = dict(PRICE_FIELD)
        fh["include_struck"] = True
        res_h = query(doc, [fh], raw, deep=False, coverage="fast",
                      detect_strikethroughs=True)
        assert res_h["fields"]["price"]["value"] == "$100"

    def test_underline_never_excluded(self):
        raw = _strike_pdf(underline=True)
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        res = query(doc, [dict(PRICE_FIELD)], raw, deep=False, coverage="fast",
                    detect_strikethroughs=True)
        # Underline is not a strike: first price still grounds.
        assert res["fields"]["price"]["value"] == "$100"

    def test_cross_page_identical_keeps_clean(self):
        d = fitz.open()
        d.new_page().insert_text((72, 100), "Old Late Fee: $100 per event")
        d.new_page().insert_text((72, 100), "Active Late Fee: $100 per event")
        p1 = d[0]
        for w in p1.get_text("words"):
            if "$100" in w[4]:
                x0, y0, x1, y1 = w[:4]
                p1.draw_line((70, 0.5 * (y0 + y1)), (260, 0.5 * (y0 + y1)), width=1.0)
                break
        raw = d.tobytes()
        d.close()
        fld = {"name": "late_fee", "strategy": "local", "anchors": ["late fee"],
               "normalize": r"\$[\d,]+", "match_first": True, "retrieve": ["late fee"]}
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        res = query(doc, [fld], raw, deep=False, coverage="fast", detect_strikethroughs=True)
        got = res["fields"]["late_fee"]
        assert got["value"] == "$100" and got["grounded"] is True and got["page_number"] == 2

    def test_single_word_not_struck_excluded(self):
        d = fitz.open()
        d.new_page().insert_text((72, 100), "Acme shall not indemnify Beta for $500,000.")
        p = d[0]
        for w in p.get_text("words"):
            if w[4].lower() == "not":
                x0, y0, x1, y1 = w[:4]
                p.draw_line((x0 - 1, 0.5 * (y0 + y1)), (x1 + 1, 0.5 * (y0 + y1)), width=1.0)
                break
        raw = d.tobytes()
        d.close()
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        assert any(s["text"] == "not" for s in doc.meta.get("struck_spans", []))
        fld = {"name": "duty", "strategy": "local", "anchors": ["indemnify beta"],
               "normalize": r"Acme shall.*?indemnify.*?\$500,000", "match_first": True}
        res = query(doc, [dict(fld)], raw, deep=False, coverage="fast", detect_strikethroughs=True)
        assert res["fields"]["duty"]["grounded"] is False
        fh = dict(fld)
        fh["include_struck"] = True
        res_h = query(doc, [fh], raw, deep=False, coverage="fast", detect_strikethroughs=True)
        assert res_h["fields"]["duty"]["grounded"] is True

    def test_struck_table_row_filtered(self):
        from qleric.documents import Document, Page, Table, TextBlock
        pages = [Page(number=1, text="Fee $100\nFee $200", blocks=(
            TextBlock(text="Fee $100", bbox=(72, 100, 150, 112)),
            TextBlock(text="Fee $200", bbox=(72, 130, 150, 142)),
        ))]
        tables = [Table(page_number=1, headers=["Item", "Price"], rows=[["Fee", "$100"], ["Fee", "$200"]],
                        cells=[[[72, 100, 120, 112], [120, 100, 150, 112]],
                               [[72, 130, 120, 142], [120, 130, 150, 142]]],
                        header_cells=[[72, 80, 120, 92], [120, 80, 150, 92]])]
        doc = Document(format="PDF", pages=pages, tables=tables, meta={"struck_spans": [
            {"page_number": 1, "bbox": [120, 104, 150, 110], "text": "$100", "coverage": 1.0},
        ]})
        res = query(doc, [{"name": "fees", "strategy": "table", "all_columns": True}],
                    None, deep=False, coverage="fast", detect_strikethroughs=True)
        vals = [it.get("price") for it in res["fields"]["fees"]["value"]]
        assert vals == ["$200"]


class TestVectorRegions:
    def test_checkbox_sig_chart_kinds(self):
        assert extract_vector_regions(_checkbox_pdf(), parse(_checkbox_pdf(), "pdf"))[0]["kind"] == "checkbox"
        assert extract_vector_regions(_sig_pdf(), parse(_sig_pdf(), "pdf"))[0]["kind"] == "signature"
        regs = extract_vector_regions(_chart_pdf(), parse(_chart_pdf(), "pdf"))
        assert regs and regs[0]["kind"] == "chart"

    def test_select_merges_vectors(self):
        raw = _checkbox_pdf()
        doc = parse(raw, "pdf")
        assert select_visual_crops(doc, [{"name": "approval_status", "hint": "checkbox"}]) == []
        ensure_vector_regions(doc, raw)
        crops = select_visual_crops(doc, [{"name": "approval_status", "hint": "checkbox"}])
        assert len(crops) == 1 and crops[0].get("kind") == "checkbox"

    def test_visual_checkbox_proof(self):
        raw = _checkbox_pdf(checked=True)
        doc = parse(raw, "pdf")

        def _vlm(sys_p, usr_p, imgs, hint):
            assert imgs[0].startswith(b"\x89PNG")
            return {"fields": {"approval_status": {"value": "Yes", "confidence": "high"}}}

        fld = {"name": "approval_status", "hint": "checkbox approved", "strategy": "llm"}
        res = query(doc, [fld], raw, deep=False, coverage="full", visual=True, visual_fn=_vlm)
        got = res["fields"]["approval_status"]
        assert got["value"] == "Yes" and got["source"] == "vlm-crop"
        bundle = export_proof(res, doc)
        assert verify_proof(bundle, doc, pdf_data=raw)["ok"] is True
        bad = copy.deepcopy(bundle)
        bad["fields"]["approval_status"]["crop_sha256"] = "f" * 64
        assert verify_proof(bad, doc, pdf_data=raw)["ok"] is False


class TestChartTables:
    def test_chart_to_table_reconcile(self):
        raw = _chart_pdf(100, 120)
        doc = parse(raw, "pdf")

        def _chart(sys_p, usr_p, imgs, hint):
            assert imgs[0].startswith(b"\x89PNG")
            return {"table": {"headers": ["Quarter", "Value"],
                              "rows": [["Q1", "100"], ["Q2", "120"]]}}

        crops = select_chart_crops(doc)
        assert crops == []  # lazy until pdf bytes supplied
        tables, provs, insp, hit = extract_chart_tables(doc, raw, chart_fn=_chart)
        assert len(tables) == 1 and tables[0].headers == ["Quarter", "Value"]
        assert tables[0].rows == [["Q1", "100"], ["Q2", "120"]]
        assert provs[0]["rows"] == [["Q1", "100"], ["Q2", "120"]]
        assert len(provs[0]["chart_crop_sha256"]) == 64 and insp == {1} and hit is False
        # Series values enter scalar invariants as crop-bound fields (parsed from VLM rows).
        got = {r[0]: r[1] for r in tables[0].rows}
        f1 = chart_value_field("q1", got["Q1"], provs[0])
        f2 = chart_value_field("q2", got["Q2"], provs[0])
        f3 = chart_value_field("total", "220", provs[0])
        assert check_invariants({"q1": f1, "q2": f2, "total": f3},
                                [("sum_eq", ["q1", "q2"], "total", 0.01)]) == []
        assert check_invariants({"q1": f1, "q2": f2, "total": chart_value_field("total", "999", provs[0])},
                                [("sum_eq", ["q1", "q2"], "total", 0.01)])

    def test_chart_proof_replay(self):
        raw = _chart_pdf()
        doc = parse(raw, "pdf")

        def _chart(sys_p, usr_p, imgs, hint):
            return {"table": {"headers": ["Quarter", "Value"],
                              "rows": [["Q1", "100"], ["Q2", "120"]]}}

        fld = {"name": "total", "strategy": "local", "anchors": ["total sales"],
               "normalize": r"Total sales\s*(\d+)", "match_first": True}
        res = query(doc, [fld], raw, deep=False, coverage="fast",
                    chart_tables=True, chart_fn=_chart)
        assert res["meta"].get("chart_tables")
        bundle = export_proof(res, doc)
        assert verify_proof(bundle, doc, pdf_data=raw)["ok"] is True
        bad = copy.deepcopy(bundle)
        bad["chart_tables"][0]["chart_crop_sha256"] = "0" * 64
        assert verify_proof(bad, doc, pdf_data=raw)["ok"] is False
        bad2 = copy.deepcopy(bundle)
        bad2["chart_tables"][0]["crop_sha256"] = "0" * 64
        assert verify_proof(bad2, doc, pdf_data=raw)["ok"] is False

    def test_corpus_chart_proof_replay(self):
        from qleric import export_corpus_proof, verify_corpus_proof
        raw0, raw1 = _chart_pdf(100, 120), _chart_pdf(107, 131)

        def _c0(sys_p, usr_p, imgs, hint):
            return {"table": {"headers": ["Quarter", "Value"], "rows": [["Q1", "100"], ["Q2", "120"]]}}

        def _c1(sys_p, usr_p, imgs, hint):
            return {"table": {"headers": ["Quarter", "Value"], "rows": [["Q1", "107"], ["Q2", "131"]]}}

        doc0, doc1 = parse(raw0, "pdf"), parse(raw1, "pdf")
        fld = {"name": "total", "strategy": "local", "anchors": ["total sales"],
               "normalize": r"Total sales\s*(\d+)", "match_first": True}
        r0 = query(doc0, [dict(fld)], raw0, deep=False, coverage="full", chart_tables=True, chart_fn=_c0)
        r1 = query(doc1, [dict(fld)], raw1, deep=False, coverage="full", chart_tables=True, chart_fn=_c1)
        fields = {
            "total": {**r0["fields"]["total"], "doc_id": "c0.pdf", "role": "base", "order_index": 0},
        }
        docs = [("c0.pdf", doc0, "base"), ("c1.pdf", doc1, "amend")]
        cov = {"c0.pdf": r0["meta"]["coverage"], "c1.pdf": r1["meta"]["coverage"]}
        bundle = export_corpus_proof(docs, fields, coverage_by_doc=cov)
        assert len(bundle.get("chart_tables") or []) == 2
        byted = {"c0.pdf": raw0, "c1.pdf": raw1}
        assert verify_corpus_proof(bundle, docs, pdf_bytes_by_doc=byted)["ok"] is True
        for key in ("chart_crop_sha256", "crop_sha256"):
            bad = copy.deepcopy(bundle)
            bad["chart_tables"][0][key] = "0" * 64
            assert verify_corpus_proof(bad, docs, pdf_bytes_by_doc=byted)["ok"] is False
