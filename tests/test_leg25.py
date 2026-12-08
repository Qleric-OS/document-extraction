"""Unit tests for Phase 8 Leg 25: pixel-x0 hierarchy, English ONNX OCR, DenseReranker, real-filing audit manifest."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import types
import unittest

from qleric import table_to_json
from qleric.documents import Document, Page
from qleric.ingest.ocr_onnx import RapidOcrEngine, raw_ocr_lines_to_result
from qleric.ingest.ocr import ocr_words_to_tables
from qleric.retrieval.context import _targeted_context
from qleric.retrieval.hybrid import OnnxDenseReranker, rerank_candidates


class TestPixelX0ScannedHierarchy(unittest.TestCase):
    def test_tight_bbox_ocr_three_tier_hierarchy_with_jitter(self):
        # Simulated OCR detections with tight col-0 pixel bboxes (jitter ~0.5pt at tier 0, ~10pt step per tier)
        raw_lines = [
            ([[47, 60], [220, 60], [220, 72], [47, 72]], "($ in millions)", 0.96),
            ([[260, 82], [470, 82], [470, 94], [260, 94]], "Fiscal Year Ended", 0.97),
            ([[47, 102], [145, 102], [145, 114], [47, 114]], "Line Item", 0.97),
            ([[270, 102], [320, 102], [320, 114], [270, 114]], "2024", 0.98),
            ([[405, 102], [455, 102], [455, 114], [405, 114]], "2023", 0.98),
            # Tier 0 (x0=47.0 / 47.4)
            ([[47, 126], [190, 126], [190, 138], [47, 138]], "Operating Assets", 0.96),
            # Tier 1 projected sub-header (x0=57.0)
            ([[57, 146], [200, 146], [200, 158], [57, 158]], "Current Portion", 0.95),
            # Tier 2 leaf rows (x0=67.0)
            ([[67, 166], [115, 166], [115, 178], [67, 178]], "Cash", 0.95),
            ([[275, 166], [315, 166], [315, 178], [275, 178]], "300", 0.95),
            ([[410, 166], [450, 166], [450, 178], [410, 178]], "260", 0.95),
            ([[67, 186], [220, 186], [220, 198], [67, 198]], "Marketable Securities", 0.95),
            ([[275, 186], [315, 186], [315, 198], [275, 198]], "150", 0.95),
            ([[410, 186], [450, 186], [450, 198], [410, 198]], "140", 0.95),
            # Back to Tier 1 section header (x0=57.3, slight jitter) + Tier 2 data row
            ([[57.3, 206], [205, 218], [57.3, 218]], "Non-Current Assets", 0.95),
            ([[67.1, 226], [160, 226], [160, 238], [67.1, 238]], "Fixed Assets", 0.95),
            ([[275, 226], [315, 226], [315, 238], [275, 238]], "800", 0.95),
            ([[410, 226], [450, 226], [450, 238], [410, 238]], "750", 0.95),
            # Back to Tier 0 subtotal (x0=47.4, slight jitter)
            ([[47.4, 246], [215, 246], [215, 258], [47.4, 258]], "Total Operating Assets", 0.96),
            ([[270, 246], [320, 246], [320, 258], [270, 258]], "1,250", 0.96),
            ([[405, 246], [455, 246], [455, 258], [405, 258]], "1,150", 0.96),
        ]
        ocr_res = raw_ocr_lines_to_result(
            raw_lines, page_width=520.0, page_height=340.0, img_width=520, img_height=340,
        )
        self.assertEqual(ocr_res.status, "ok")
        tbls = ocr_words_to_tables(ocr_res.words, page_number=1, page_height=340.0)
        self.assertEqual(len(tbls), 1)
        doc = Document(
            format="PNG",
            pages=[Page(number=1, text=ocr_res.text, ocr=True, blocks=ocr_res.blocks)],
            tables=tbls,
        )
        tj = table_to_json(tbls[0], doc=doc)
        rows = {r["label"]: r for r in tj["rows"]}
        self.assertEqual(rows["Operating Assets"]["row_path"], ["Operating Assets"])
        self.assertEqual(rows["Current Portion"]["row_path"], ["Operating Assets", "Current Portion"])
        self.assertEqual(rows["Cash"]["row_path"], ["Operating Assets", "Current Portion", "Cash"])
        self.assertEqual(
            rows["Marketable Securities"]["row_path"],
            ["Operating Assets", "Current Portion", "Marketable Securities"],
        )
        self.assertEqual(rows["Fixed Assets"]["row_path"], ["Operating Assets", "Non-Current Assets", "Fixed Assets"])
        self.assertEqual(rows["Total Operating Assets"]["row_path"], ["Total Operating Assets"])

    def test_multipage_section_external_gap_and_override_page_attribution(self):
        from qleric import grounding
        from qleric.layout.graph import build_graph

        doc = Document(
            format="TXT",
            pages=[
                Page(number=1, text="Section 1. General Provisions.\nOpening definitions and administrative terms govern this section."),
                Page(number=2, text="Section 2. Special Rider.\nRoutine introductory text appears on page two of the agreement."),
                Page(
                    number=3,
                    text=(
                        "Notwithstanding Section 1, liabilities under this provision are capped.\n"
                        "Additional pricing schedules are incorporated by reference from Exhibit 4A."
                    ),
                ),
            ],
        )
        g = build_graph(doc)
        self.assertEqual(len(g.external_gaps), 1)
        gap = g.external_gaps[0]
        self.assertEqual(gap.citing_page, 3)
        self.assertIsNotNone(grounding.locate(gap.citing_verbatim, [doc.pages[gap.citing_page - 1]], exact=True))
        ov_edges = [e for edges in g.incoming_overrides.values() for e in edges]
        self.assertTrue(ov_edges)
        self.assertEqual(ov_edges[0].page_number, 3)
        self.assertIsNotNone(grounding.locate(ov_edges[0].verbatim, [doc.pages[ov_edges[0].page_number - 1]], exact=True))


class TestEnglishRapidOcrWiring(unittest.TestCase):
    def test_zero_ml_imports_in_clean_subprocess(self):
        code = (
            "import sys\n"
            "import qleric.ingest.ocr_onnx\n"
            "bad = [m for m in ('onnxruntime', 'rapidocr', 'rapidocr_onnxruntime', 'fastembed') if m in sys.modules]\n"
            "assert not bad, f'leaked imports: {bad}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_rapidocr_v3_english_params_wiring(self):
        captured = {}

        class FakeLangRec:
            EN = "en"
            CH = "ch"

        class FakeOCRVersion:
            PPOCRV4 = "PP-OCRv4"
            PPOCRV5 = "PP-OCRv5"

        class FakeRapidOCR:
            def __init__(self, params=None):
                captured["params"] = params

        fake_mod = types.ModuleType("rapidocr")
        fake_mod.RapidOCR = FakeRapidOCR
        fake_mod.LangRec = FakeLangRec
        fake_mod.OCRVersion = FakeOCRVersion

        prev = sys.modules.get("rapidocr")
        sys.modules["rapidocr"] = fake_mod
        try:
            eng = RapidOcrEngine(lang="en", rec_ocr_version="PP-OCRv4", det_limit_side_len=736, use_angle_cls=False)
            eng._ensure_backend()
            self.assertEqual(captured["params"]["Rec.lang_type"], "en")
            self.assertEqual(captured["params"]["Rec.ocr_version"], "PP-OCRv4")
            self.assertEqual(captured["params"]["Det.limit_side_len"], 736)
            self.assertFalse(captured["params"]["Global.use_cls"])
            self.assertIn("en-PP-OCRv4", eng.name)
        finally:
            if prev is None:
                sys.modules.pop("rapidocr", None)
            else:
                sys.modules["rapidocr"] = prev

    def test_custom_rec_model_path_prefers_v1_or_passes_paths(self):
        captured = {}

        class FakeV1:
            def __init__(self, **kw):
                captured["kw"] = kw

        fake_v1 = types.ModuleType("rapidocr_onnxruntime")
        fake_v1.RapidOCR = FakeV1
        prev = sys.modules.get("rapidocr_onnxruntime")
        sys.modules["rapidocr_onnxruntime"] = fake_v1
        try:
            eng = RapidOcrEngine(
                lang="en",
                rec_model_path="/tmp/en_PP-OCRv4_rec_infer.onnx",
                rec_keys_path="/tmp/en_dict.txt",
            )
            eng._ensure_backend()
            self.assertEqual(captured["kw"]["rec_model_path"], "/tmp/en_PP-OCRv4_rec_infer.onnx")
            self.assertEqual(captured["kw"]["rec_keys_path"], "/tmp/en_dict.txt")
            self.assertIn("custom", eng.name)
        finally:
            if prev is None:
                sys.modules.pop("rapidocr_onnxruntime", None)
            else:
                sys.modules["rapidocr_onnxruntime"] = prev


class TestDenseRerankerHardening(unittest.TestCase):
    def test_rerank_honors_custom_timeout_ms_and_truncation(self):
        calls = []

        class MockCrossEncoder:
            def __init__(self, model_name="mock"):
                self.model_name = model_name

            def rerank(self, query, passages):
                calls.append((query, list(passages)))
                return [float(i) for i in range(len(passages))]

        fake_pkg = types.ModuleType("fastembed")
        fake_rerank = types.ModuleType("fastembed.rerank")
        fake_ce = types.ModuleType("fastembed.rerank.cross_encoder")
        fake_ce.TextCrossEncoder = MockCrossEncoder
        saved = {k: sys.modules.get(k) for k in ("fastembed", "fastembed.rerank", "fastembed.rerank.cross_encoder")}
        sys.modules["fastembed"] = fake_pkg
        sys.modules["fastembed.rerank"] = fake_rerank
        sys.modules["fastembed.rerank.cross_encoder"] = fake_ce
        try:
            rr = OnnxDenseReranker(model_name="Xenova/ms-marco-MiniLM-L-6-v2", max_chars=80, timeout_ms=3000.0)
            scores = rr.score("liability cap", ["x" * 200, "short"])
            self.assertEqual(len(scores), 2)
            self.assertEqual(len(calls[0][1][0]), 80)

            items = [
                (10.0, "cap", "General boilerplate paragraph about office supplies.", False),
                (9.0, "cap", "Aggregate liability cap shall equal $2,500,000.", False),
                (8.0, "cap", "Standard clerical procedures apply to weekly invoices.", False),
                (5.0, "cap", "Routine facility inspections occur each quarter.", False),
            ]
            # Item #1 gets dense_rank=0 + lex_rank=1 (RRF=1/61+1/60), beating item #0 (lex_rank=0, dense_rank=3: RRF=1/60+1/63)
            class FastReranker:
                timeout_ms = 2000.0
                def score(self, q, ps):
                    return [0.1, 0.95, 0.4, 0.2]
            out = rerank_candidates("cap limit", items, FastReranker(), max_rerank=10)
            self.assertEqual(out[0][2], items[1][2])
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_targeted_context_passes_hint_enriched_query_to_reranker(self):
        seen_queries = []

        class CaptureReranker:
            timeout_ms = 1000.0
            def score(self, q, ps):
                seen_queries.append(q)
                return [1.0] * len(ps)

        pages = [
            Page(number=i + 1, text=f"Section {i+1}.1 Governance.\nStandard terms apply to the master agreement.")
            for i in range(6)
        ]
        pages[3] = Page(number=4, text="Section 4.1 Termination.\nEither party may terminate upon 30 days written notice.")
        doc = Document(format="TXT", pages=pages)
        field = {
            "name": "termination_notice",
            "strategy": "llm",
            "hint": "Notice window required to terminate agreement early",
            "retrieve": ["terminate", "written notice"],
        }
        _targeted_context(doc, [field], reranker=CaptureReranker(), structural=True)
        self.assertTrue(seen_queries)
        self.assertIn("Notice window required", seen_queries[0])
        self.assertIn("terminate", seen_queries[0])


class TestRealFilingAuditManifest(unittest.TestCase):
    def test_manifest_meets_leg25_size_and_schema(self):
        mp = Path("evals/real_filing_audit_manifest.json")
        if not mp.is_file():
            self.skipTest("evals/real_filing_audit_manifest.json not generated yet")
        data = json.loads(mp.read_text(encoding="utf-8"))
        filings = data.get("long_filings") or []
        chains = data.get("amendment_chains") or []
        self.assertGreaterEqual(len(filings), 30)
        mean_pp = sum(f["pages"] for f in filings) / len(filings)
        self.assertGreaterEqual(mean_pp, 50.0)
        self.assertGreaterEqual(sum(1 for f in filings if f.get("overrides")), 25)
        self.assertGreaterEqual(len(chains), 4)


class TestProofSegmentSmugglingLock(unittest.TestCase):
    def test_short_segment_and_semicolon_smuggling_rejected(self):
        from qleric.verify import export_corpus_proof, export_proof, verify_corpus_proof, verify_proof

        doc = Document(
            format="TXT",
            pages=[Page(number=1, text="Agreement dated January 1, 2024. Maximum fee cap is $1,000,000.")],
        )
        for bad_verb in (
            "Agreement dated January 1, 2024\n$999,999\nMaximum fee cap is $1,000,000.",
            "Agreement dated January 1, 2024; $999,999; Maximum fee cap is $1,000,000.",
        ):
            res = {
                "fields": {
                    "cap": {
                        "value": "$999,999",
                        "grounded": True,
                        "decision": "VERIFIED_FAST",
                        "verbatim": bad_verb,
                        "page_number": 1,
                        "source": "local",
                    }
                },
                "meta": {"decision": "VERIFIED_FAST"},
            }
            bundle = export_proof(res, doc)
            self.assertFalse(verify_proof(bundle, doc)["ok"])

            docs = [("base.txt", doc, "base")]
            c_res = {
                "cap": {
                    "value": "$999,999",
                    "grounded": True,
                    "decision": "VERIFIED_FAST",
                    "doc_id": "base.txt",
                    "role": "base",
                    "order_index": 0,
                    "page_number": 1,
                    "verbatim": bad_verb,
                }
            }
            cbundle = export_corpus_proof(docs, c_res)
            self.assertFalse(verify_corpus_proof(cbundle, docs)["ok"])


if __name__ == "__main__":
    unittest.main()
