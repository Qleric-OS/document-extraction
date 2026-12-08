"""Hermetic $0 unit tests for Phase 8 Leg 24: surgical crop-to-VLM & crop-SHA replay."""
from __future__ import annotations

import copy
import fitz

from qleric import (
    export_proof,
    parse,
    query,
    select_visual_crops,
    verify_proof,
)
from qleric.ingest.images import crop_bytes_sha256


def _render_png(w: int, h: int, draw_fn) -> bytes:
    """Render an offscreen PyMuPDF drawing to PNG bytes (no PDF text layer)."""
    d = fitz.open()
    pg = d.new_page(width=w, height=h)
    draw_fn(pg, w, h)
    png = pg.get_pixmap(dpi=144, alpha=False).tobytes("png")
    d.close()
    return png


def _make_visual_pdf(*, include_icon: bool = True, full_page_scan: bool = False) -> bytes:
    d = fitz.open()
    pg = d.new_page(width=612, height=792)
    if full_page_scan:
        pg.insert_text((50, 70), "Cover Note", fontsize=11)
        pg = d.new_page(width=612, height=792)
    else:
        pg.insert_text((50, 70), "Approval Section", fontsize=12)
        pg.insert_text((50, 92), "Figure 1: Executive Sign-Off Checkbox", fontsize=11)

    if include_icon:
        icon_png = _render_png(20, 20, lambda p, w, h: p.draw_circle((10, 10), 6, color=(0, 0, 1), fill=(0, 0, 1)))
        pg.insert_image(fitz.Rect(50, 20, 68, 38), stream=icon_png)

    # Border divider strip (aspect > 14) -> must be filtered out
    bar_png = _render_png(300, 16, lambda p, w, h: p.draw_rect(fitz.Rect(0, 4, w, 10), fill=(0, 0, 0)))
    pg.insert_image(fitz.Rect(50, 44, 550, 52), stream=bar_png)

    def _draw_cb(p, w, h):
        p.draw_rect(fitz.Rect(16, 16, 44, 44), color=(0, 0, 0), width=2)
        p.draw_line((20, 20), (40, 40), color=(0, 0, 0), width=2.5)
        p.draw_line((40, 20), (20, 40), color=(0, 0, 0), width=2.5)
        p.insert_text((56, 36), "APPROVED", fontsize=16, color=(0, 0, 0))

    cb_png = _render_png(600, 780, _draw_cb) if full_page_scan else _render_png(240, 80, _draw_cb)
    if full_page_scan:
        # >85% page area full-page image -> must NOT be cropped as a sub-page visual element
        pg.insert_image(fitz.Rect(5, 5, 607, 787), stream=cb_png)
    else:
        pg.insert_image(fitz.Rect(50, 110, 290, 190), stream=cb_png)

    raw = d.tobytes()
    d.close()
    return raw


def _make_sparse_visual_pdf() -> bytes:
    """2-page PDF: Page 1 cover + Page 2 short figure stub (<30 chars) + chart PNG (>200x150)."""
    d = fitz.open()
    p1 = d.new_page(width=612, height=792)
    p1.insert_text((50, 70), "1. Executive Summary\nQuarterly visual chart is located on Page 2.", fontsize=11)
    pg = d.new_page(width=612, height=792)
    pg.insert_text((50, 70), "Figure 2", fontsize=11)

    def _draw_chart(p, w, h):
        p.insert_text((20, 30), "Q3 Total: $84M", fontsize=18)
        p.draw_rect(fitz.Rect(30, 60, 180, 130), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))

    chart_png = _render_png(260, 170, _draw_chart)
    pg.insert_image(fitz.Rect(60, 100, 320, 270), stream=chart_png)
    raw = d.tobytes()
    d.close()
    return raw


def _make_clean_text_pdf() -> bytes:
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((50, 70), "Monthly Fee: $1,200.00\nRoutine text agreement.", fontsize=11)
    # Small icon < 32px should still result in 0 visual crops
    icon_png = _render_png(20, 20, lambda p, w, h: p.draw_rect(fitz.Rect(2, 2, 18, 18), fill=(0.5, 0.5, 0.5)))
    pg.insert_image(fitz.Rect(500, 20, 518, 38), stream=icon_png)
    raw = d.tobytes()
    d.close()
    return raw


APPROVAL_FIELD = {
    "name": "approval_status",
    "hint": "Whether the Executive Sign-Off checkbox is Approved or Rejected",
    "strategy": "llm",
}
CHART_FIELD = {
    "name": "q3_total",
    "hint": "Q3 Total figure shown in chart",
    "strategy": "local",
    "anchors": ["q3 total"],
    "normalize": r"Q3 Total:\s*(\$[0-9,]+M?)",
}
FEE_FIELD = {
    "name": "monthly_fee",
    "strategy": "local",
    "anchors": ["monthly fee"],
    "normalize": r"Monthly Fee:\s*(\$[0-9,.]+)",
}


class TestVisualCropGrounding:
    def test_crop_filtering_and_opt_in_zero_diff(self):
        pdf = _make_visual_pdf(include_icon=True, full_page_scan=False)
        doc = parse(pdf, "pdf")
        crops = select_visual_crops(doc, [APPROVAL_FIELD])
        assert len(crops) == 1
        assert "Executive Sign-Off Checkbox" in crops[0]["caption"]

        # Full-page >85% image must be excluded cleanly
        full_doc = parse(_make_visual_pdf(include_icon=False, full_page_scan=True), "pdf")
        assert select_visual_crops(full_doc, [APPROVAL_FIELD]) == []

        # Text-only + small icon doc makes ZERO VLM calls even with visual=True
        calls = 0

        def _count_vlm(sys_p, usr_p, imgs, hint):
            nonlocal calls
            calls += 1
            return {"fields": {}}

        txt_pdf = _make_clean_text_pdf()
        txt_doc = parse(txt_pdf, "pdf")
        res_off = query(txt_doc, [FEE_FIELD], txt_pdf, deep=False, coverage="full", visual=False)
        res_on = query(txt_doc, [FEE_FIELD], txt_pdf, deep=False, coverage="full", visual=True, visual_fn=_count_vlm)
        assert calls == 0
        assert res_off["fields"]["monthly_fee"]["value"] == res_on["fields"]["monthly_fee"]["value"] == "$1,200.00"
        assert res_off["meta"]["decision"] == res_on["meta"]["decision"] == "VERIFIED"

    def test_visual_resolves_unverified_visual_gap_and_crop_sha_proof(self, monkeypatch):
        sparse_pdf = _make_sparse_visual_pdf()
        sparse_doc = parse(sparse_pdf, "pdf")
        monkeypatch.setattr("qleric.core.has_key", lambda: True)
        monkeypatch.setattr("qleric.core.chat", lambda *a, **kw: {"fields": {}})

        # Default visual=False fails closed with UNVERIFIED_VISUAL_GAP -> NEEDS_REVIEW
        off_res = query(sparse_doc, [CHART_FIELD], sparse_pdf, deep=True, coverage="full", visual=False)
        assert off_res["meta"]["decision"] == "NEEDS_REVIEW"
        assert off_res["fields"]["q3_total"]["abstain_kind"] == "UNVERIFIED_VISUAL_GAP"

        # Opt-in visual=True resolves crop -> VERIFIED with cryptographic crop_sha256
        calls = 0

        def _fake_vlm(sys_p, usr_p, imgs, hint):
            nonlocal calls
            calls += 1
            assert len(imgs) == 1 and imgs[0].startswith(b"\x89PNG")
            return {"fields": {"q3_total": {"value": "$84M", "confidence": "high"}}}

        on_res = query(
            sparse_doc, [CHART_FIELD], sparse_pdf,
            deep=True, coverage="full", visual=True, visual_fn=_fake_vlm,
        )
        assert calls == 1
        assert on_res["meta"]["decision"] == "VERIFIED"
        assert on_res["meta"]["coverage"]["uninspected_visual_pages"] == []
        qf = on_res["fields"]["q3_total"]
        assert qf["grounded"] is True
        assert qf["source"] == "vlm-crop"
        assert qf["value"] == "$84M"
        assert len(qf["crop_sha256"]) == 64

        bundle = export_proof(on_res, sparse_doc)
        ver_ok = verify_proof(bundle, sparse_doc, pdf_data=sparse_pdf)
        assert ver_ok["ok"] is True, ver_ok["errors"]
        assert ver_ok["checks"].get("visual_crops") is True
        assert qf["page_number"] == 2

        # Tamper 1: mutate crop_sha256
        t1 = copy.deepcopy(bundle)
        t1["fields"]["q3_total"]["crop_sha256"] = "0" * 64
        assert verify_proof(t1, sparse_doc, pdf_data=sparse_pdf)["ok"] is False

        # Tamper 2: mutate crop_bbox
        t2 = copy.deepcopy(bundle)
        t2["fields"]["q3_total"]["crop_bbox"][0] += 12.0
        assert verify_proof(t2, sparse_doc, pdf_data=sparse_pdf)["ok"] is False

        # Tamper 3: mutate pixel inside Page 2 crop region
        d_mut = fitz.open(stream=sparse_pdf, filetype="pdf")
        d_mut[1].draw_rect(fitz.Rect(80, 120, 120, 160), fill=(1, 0, 0))
        mut_pdf = d_mut.tobytes()
        d_mut.close()
        assert crop_bytes_sha256(mut_pdf, 2, qf["crop_bbox"]) != qf["crop_sha256"]
        assert verify_proof(bundle, sparse_doc, pdf_data=mut_pdf)["ok"] is False

    def test_caption_tamper_and_budget_breaker(self):
        pdf = _make_visual_pdf()
        doc = parse(pdf, "pdf")

        res = query(
            doc, [APPROVAL_FIELD], pdf,
            deep=False, coverage="full", visual=True,
            visual_fn=lambda s, u, im, h: {"fields": {"approval_status": {"value": "Approved", "confidence": "high"}}},
        )
        assert res["meta"]["decision"] == "VERIFIED"
        assert "Executive Sign-Off Checkbox" in res["fields"]["approval_status"]["verbatim_caption"]
        bundle = export_proof(res, doc)
        assert verify_proof(bundle, doc, pdf_data=pdf)["ok"] is True

        t_cap = copy.deepcopy(bundle)
        t_cap["fields"]["approval_status"]["verbatim_caption"] = "Fabricated Nonexistent Caption"
        assert verify_proof(t_cap, doc, pdf_data=pdf)["ok"] is False

        # Budget cap of $0.00 halts visual calls fail-closed -> NEEDS_REVIEW
        calls = 0

        def _never_called(s, u, im, h):
            nonlocal calls
            calls += 1
            return {"fields": {"approval_status": {"value": "Approved", "confidence": "high"}}}

        res_cap = query(
            doc, [APPROVAL_FIELD], pdf,
            deep=False, coverage="full", max_cost_usd=0.0, visual=True, visual_fn=_never_called,
        )
        assert calls == 0
        assert res_cap["meta"]["decision"] == "NEEDS_REVIEW"
        assert res_cap["meta"]["coverage"]["budget_exceeded"] is True


class TestCorpusVisualReplay:
    def _two_doc_bundle(self):
        from qleric import export_corpus_proof
        pdf0 = _make_visual_pdf()
        pdf1 = _make_sparse_visual_pdf()
        doc0 = parse(pdf0, "pdf")
        doc1 = parse(pdf1, "pdf")
        r0 = query(doc0, [APPROVAL_FIELD], pdf0, deep=False, coverage="full",
                   visual=True, visual_fn=lambda s, u, im, h: {"fields": {"approval_status": {"value": "Approved", "confidence": "high"}}})
        r1 = query(doc1, [CHART_FIELD], pdf1, deep=False, coverage="full",
                   visual=True, visual_fn=lambda s, u, im, h: {"fields": {"q3_total": {"value": "$84M", "confidence": "high"}}})
        assert r0["fields"]["approval_status"]["source"] == "vlm-crop"
        assert r1["fields"]["q3_total"]["source"] == "vlm-crop"
        fields = {
            "approval_status": {**r0["fields"]["approval_status"], "doc_id": "doc0.pdf", "role": "base", "order_index": 0},
            "q3_total": {**r1["fields"]["q3_total"], "doc_id": "doc1.pdf", "role": "amend", "order_index": 1},
        }
        docs = [("doc0.pdf", doc0, "base"), ("doc1.pdf", doc1, "amend")]
        cov = {"doc0.pdf": r0["meta"]["coverage"], "doc1.pdf": r1["meta"]["coverage"]}
        bundle = export_corpus_proof(docs, fields, coverage_by_doc=cov)
        assert bundle["fields"]["approval_status"]["crop_sha256"]
        assert bundle["fields"]["q3_total"]["crop_sha256"]
        return bundle, docs, {"doc0.pdf": pdf0, "doc1.pdf": pdf1}

    def test_valid_corpus_visual_replay_with_and_without_bytes(self, monkeypatch):
        from qleric import verify_corpus_proof
        bundle, docs, byted = self._two_doc_bundle()
        ver = verify_corpus_proof(bundle, docs, pdf_bytes_by_doc=byted)
        assert ver["ok"] is True, ver["errors"]
        assert ver["checks"].get("visual_crops") is True
        monkeypatch.setattr("fitz.open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fitz called on image-free path")))
        free = verify_corpus_proof(bundle, docs)
        assert free["ok"] is True, free["errors"]
        assert free["checks"].get("visual_crops") is True
        assert free["wall_ms"] < 25.0

    def test_tampered_crop_sha_and_bbox_rejected_with_bytes(self):
        from qleric import verify_corpus_proof
        bundle, docs, byted = self._two_doc_bundle()
        t1 = copy.deepcopy(bundle)
        t1["fields"]["q3_total"]["crop_sha256"] = "0" * 64
        assert verify_corpus_proof(t1, docs, pdf_bytes_by_doc=byted)["ok"] is False
        t2 = copy.deepcopy(bundle)
        t2["fields"]["approval_status"]["crop_bbox"][0] += 12.0
        assert verify_corpus_proof(t2, docs, pdf_bytes_by_doc=byted)["ok"] is False
        t3 = copy.deepcopy(bundle)
        t3["fields"]["approval_status"]["verbatim_caption"] = "Fabricated Nonexistent Caption XYZ"
        assert verify_corpus_proof(t3, docs, pdf_bytes_by_doc=byted)["ok"] is False
