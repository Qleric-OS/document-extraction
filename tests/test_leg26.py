"""Hermetic $0 unit tests for Leg 26: constraint-guided self-healing extraction."""
from __future__ import annotations

import copy

import fitz

from qleric import export_proof, parse, query, verify_proof
from qleric.documents import Document, Page
from qleric.heal import (
    heal_field_result,
    heal_table_prose_result,
    localize_sum_eq,
    localize_table_prose_eq,
    localize_table_sum_eq,
    maybe_heal_result,
    parse_heal_number,
)
from qleric.highlight import find_bboxes
from qleric.verify.corpus_proof import export_corpus_proof, verify_corpus_proof
from qleric.verify.gate import verify_result
from qleric.verify.invariants import check_invariants


def _pdf_three_numbers(a_ink="800", b_ink="150", t_ink="950") -> bytes:
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 72), f"Alpha {a_ink}")
    pg.insert_text((72, 100), f"Beta {b_ink}")
    pg.insert_text((72, 128), f"Total {t_ink}")
    raw = d.tobytes()
    d.close()
    return raw


def _fields_ocr_error(pdf: bytes, a_read="300", b_read="150", t_read="950"):
    bb_a = find_bboxes(pdf, 1, "800")[0] if a_read != "800x" else find_bboxes(pdf, 1, "800")[0]
    return {
        "a": {"value": a_read, "verbatim": f"Alpha {a_read}", "page_number": 1,
              "grounded": True, "confidence": "high", "bbox": [bb_a]},
        "b": {"value": b_read, "verbatim": f"Beta {b_read}", "page_number": 1,
              "grounded": True, "confidence": "high", "bbox": [find_bboxes(pdf, 1, b_read if b_read in ("150", "300") else "150")[0]]},
        "total": {"value": t_read, "verbatim": f"Total {t_read}", "page_number": 1,
                  "grounded": True, "confidence": "high", "bbox": [find_bboxes(pdf, 1, t_read)[0]]},
    }


class TestResidualLocalizer:
    def test_digit_shape_ranks_corrupted_cell_first(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        fields = _fields_ocr_error(pdf)
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        viols = check_invariants(fields, invs)
        assert len(viols) == 1
        loc = localize_sum_eq(viols[0], fields, doc)
        assert loc is not None
        assert abs(loc["residual"] - 500.0) < 1e-9
        top = loc["suspects"][0]
        assert top["key"] == "a"
        assert "digit_shape_pattern" in top["reasons"]
        assert "ocr_page" in top["reasons"]

    def test_sign_flip_pattern(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="x")])
        fields = {
            "a": {"value": "800", "verbatim": "a", "page_number": 1, "grounded": True, "bbox": [[0, 0, 10, 10]]},
            "b": {"value": "150", "verbatim": "b", "page_number": 1, "grounded": True, "bbox": [[0, 10, 10, 20]]},
            "total": {"value": "650", "verbatim": "t", "page_number": 1, "grounded": True, "bbox": [[0, 20, 10, 30]]},
        }
        viols = check_invariants(fields, [("sum_eq", ["a", "b"], "total", 0.01)])
        loc = localize_sum_eq(viols[0], fields, doc)
        assert loc["suspects"][0]["key"] == "b"
        assert "sign_flip_pattern" in loc["suspects"][0]["reasons"]

    def test_scale_shift_pattern(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="x")])
        fields = {
            "a": {"value": "800", "verbatim": "a", "page_number": 1, "grounded": True, "bbox": [[0, 0, 10, 10]]},
            "b": {"value": "150", "verbatim": "b", "page_number": 1, "grounded": True, "bbox": [[0, 10, 10, 20]]},
            "total": {"value": "950000", "verbatim": "t", "page_number": 1, "grounded": True, "bbox": [[0, 20, 10, 30]]},
        }
        viols = check_invariants(fields, [("sum_eq", ["a", "b"], "total", 1.0)])
        loc = localize_sum_eq(viols[0], fields, doc)
        assert loc["suspects"][0]["key"] == "total"
        assert any(r.startswith("scale_10e") for r in loc["suspects"][0]["reasons"])

    def test_table_sum_localizer(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        by_key = {
            ("a", "2024"): {"row_key": "a", "period_key": "2024", "grounded": True, "value": 300.0,
                            "raw_value": "300", "scale_multiplier": 1.0, "page_number": 1,
                            "verbatim": "Alpha 300", "bbox": find_bboxes(pdf, 1, "800")[0], "doc_id": "d0"},
            ("b", "2024"): {"row_key": "b", "period_key": "2024", "grounded": True, "value": 150.0,
                            "raw_value": "150", "scale_multiplier": 1.0, "page_number": 1,
                            "verbatim": "Beta 150", "bbox": find_bboxes(pdf, 1, "150")[0], "doc_id": "d0"},
            ("total", "2024"): {"row_key": "total", "period_key": "2024", "grounded": True, "value": 950.0,
                                "raw_value": "950", "scale_multiplier": 1.0, "page_number": 1,
                                "verbatim": "Total 950", "bbox": find_bboxes(pdf, 1, "950")[0], "doc_id": "d0"},
        }
        loc = localize_table_sum_eq(("table_sum_eq", ["a", "b"], "total", "2024", 0.01), by_key, doc)
        assert loc is not None and abs(loc["residual"] - 500.0) < 1e-9
        assert loc["suspects"][0]["key"] == "a|2024"

    def test_parse_heal_number_parens(self):
        assert parse_heal_number("(1,200)") == -1200.0
        assert parse_heal_number("$8,250") == 8250.0
        assert parse_heal_number("300") == 300.0


class TestSurgicalRepairLoop:
    def test_ocr_repair_with_blind_guard(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        fields = _fields_ocr_error(pdf)
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        viols = check_invariants(fields, invs)
        calls = []

        def _stub(sys_p, usr_p, imgs, hint):
            calls.append((sys_p, usr_p))
            assert "950" not in sys_p and "950" not in usr_p
            assert "500" not in usr_p and "500" not in sys_p
            assert "800" not in sys_p and "800" not in usr_p
            assert len(imgs) == 1 and imgs[0].startswith(b"\x89PNG")
            return {"transcription": "800", "has_parentheses": False, "has_minus": False,
                    "scale_text": None, "confidence": "high"}

        summary = heal_field_result(fields, viols, doc, pdf_data=pdf, heal_fn=_stub)
        assert summary["repaired"] is True
        assert summary["crops_used"] == 1
        assert summary["rounds_used"] == 1
        tr = summary["repair_trace"][0]
        assert tr["field_or_cell"] == "a"
        assert tr["before_value"] == 300.0
        assert tr["after_value"] == 800.0
        assert tr["residual"] == 500.0
        assert tr["new_residual"] == 0.0
        assert tr["status"] == "repaired"
        assert len(tr["crop_sha256"]) == 64
        assert check_invariants(fields, invs) == []

    def test_genuine_source_error_preserved(self):
        pdf = _pdf_three_numbers(a_ink="800", b_ink="150", t_ink="1250")
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 800 Beta 150 Total 1250", ocr=True)])
        bb_a = find_bboxes(pdf, 1, "800")[0]
        bb_b = find_bboxes(pdf, 1, "150")[0]
        bb_t = find_bboxes(pdf, 1, "1250")[0]
        fields = {
            "a": {"value": "800", "verbatim": "Alpha 800", "page_number": 1, "grounded": True, "bbox": [bb_a]},
            "b": {"value": "150", "verbatim": "Beta 150", "page_number": 1, "grounded": True, "bbox": [bb_b]},
            "total": {"value": "1250", "verbatim": "Total 1250", "page_number": 1, "grounded": True, "bbox": [bb_t]},
        }
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        viols = check_invariants(fields, invs)
        loc_order = localize_sum_eq(viols[0], fields, doc)["suspects"]
        order = [s["key"] for s in loc_order]
        vals = {"a": "800", "b": "150", "total": "1250"}
        calls = []

        def _stub(sys_p, usr_p, imgs, hint):
            key = order[len(calls)] if len(calls) < len(order) else "a"
            calls.append(key)
            return {"transcription": vals[key], "has_parentheses": False, "has_minus": False,
                    "scale_text": None, "confidence": "high"}

        summary = heal_field_result(fields, viols, doc, pdf_data=pdf, heal_fn=_stub)
        assert summary["repaired"] is False
        assert summary["crops_used"] <= 6
        assert all(t["status"] == "confirmed_source_error" for t in summary["repair_trace"])
        assert all(len(t["crop_sha256"]) == 64 for t in summary["repair_trace"])
        assert fields["a"]["value"] == "800"
        result = {"fields": dict(fields), "meta": {"coverage": {"mode": "full", "coverage_ratio": 1.0,
                                                                "page_states": {"1": "INSPECTED_DEEP"}}}}
        verify_result(result, doc, invariants=invs, reconcile=False)
        assert result["meta"]["decision"] == "NEEDS_REVIEW"

    def test_caps_enforced(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        fields = _fields_ocr_error(pdf)
        viols = check_invariants(fields, [("sum_eq", ["a", "b"], "total", 0.01)])
        calls = []

        def _stub(s, u, imgs, h):
            calls.append(1)
            return {"transcription": "999", "has_parentheses": False, "has_minus": False,
                    "scale_text": None, "confidence": "high"}

        s1 = heal_field_result({k: dict(v) for k, v in fields.items()}, viols, doc,
                               pdf_data=pdf, heal_fn=_stub, max_heal_rounds=1, max_heal_crops=1)
        assert s1["crops_used"] == 1 and s1["rounds_used"] == 1 and s1["repaired"] is False
        assert len(calls) == 1

    def test_table_heal_repairs_and_refreshes_view(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])

        _verb = {"a": "Alpha 300", "b": "Beta 150", "total": "Total 950"}
        def _item(rk, val, raw, needle):
            return {"row_key": rk, "period_key": "2024", "status": "UNCHANGED", "decision": "VERIFIED",
                    "contradiction": False, "grounded": True, "value": float(val), "raw_value": raw,
                    "scale_multiplier": 1.0, "doc": 0, "doc_id": "d0", "role": "base",
                    "page_number": 1, "verbatim": _verb[rk], "bbox": list(find_bboxes(pdf, 1, needle)[0])}

        by_key = {("a", "2024"): _item("a", 300, "300", "800"),
                  ("b", "2024"): _item("b", 150, "150", "150"),
                  ("total", "2024"): _item("total", 950, "950", "950")}
        recon = {"decision": "NEEDS_REVIEW",
                 "tables": {"decision": "VERIFIED", "doc_ids": ["d0"], "restated_count": 0,
                            "unchanged_count": 3, "drift_count": 0, "baseline_mismatch_count": 0,
                            "by_key": by_key, "items": list(by_key.values())},
                 "prose": {}, "checks": [], "violations": [{"rule": ["table_sum_eq"], "ok": False}]}
        rules = [("table_sum_eq", ["a", "b"], "total", "2024", 0.01)]
        summary = heal_table_prose_result(
            recon, {"d0": doc}, rules, pdf_data_by_doc={"d0": pdf},
            heal_fn=lambda s, u, imgs, h: {"transcription": "800", "has_parentheses": False,
                                           "has_minus": False, "scale_text": None, "confidence": "high"})
        assert summary["repaired"] is True
        assert recon["decision"] == "VERIFIED"
        assert recon["violations"] == []
        assert by_key[("a", "2024")]["value"] == 800.0


class TestProofReplay:
    def test_repaired_proof_replay_and_tamper(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        fields = _fields_ocr_error(pdf)
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        viols = check_invariants(fields, invs)
        summary = heal_field_result(
            fields, viols, doc, pdf_data=pdf,
            heal_fn=lambda s, u, imgs, h: {"transcription": "800", "has_parentheses": False,
                                           "has_minus": False, "scale_text": None, "confidence": "high"})
        assert summary["repaired"] is True
        result = {"fields": dict(fields), "meta": {"coverage": {"mode": "full", "coverage_ratio": 1.0,
                                                                "page_states": {"1": "INSPECTED_DEEP"}}}}
        verify_result(result, doc, invariants=invs, reconcile=False)
        result["meta"]["repair_trace"] = summary["repair_trace"]
        result["meta"]["healed"] = True
        assert result["meta"]["decision"] == "VERIFIED"
        bundle = export_proof(result, doc, invariants=invs)
        assert bundle["healed"] is True and len(bundle["repair_trace"]) == 1
        ver = verify_proof(bundle, doc, pdf_data=pdf)
        assert ver["ok"] is True, ver["errors"]
        assert ver["checks"].get("repair_trace") is True
        t1 = copy.deepcopy(bundle)
        t1["fields"]["a"]["value"] = "999"
        assert verify_proof(t1, doc, pdf_data=pdf)["ok"] is False
        t2 = copy.deepcopy(bundle)
        t2["repair_trace"][0]["after_value"] = 999.0
        assert verify_proof(t2, doc, pdf_data=pdf)["ok"] is False
        t3 = copy.deepcopy(bundle)
        t3["repair_trace"][0]["crop_sha256"] = "0" * 64
        assert verify_proof(t3, doc, pdf_data=pdf)["ok"] is False

    def test_corpus_healed_proof_replay_and_tamper(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])

        _verb = {"a": "Alpha 300", "b": "Beta 150", "total": "Total 950"}
        def _item(rk, val, raw, needle):
            return {"row_key": rk, "period_key": "2024", "status": "UNCHANGED", "decision": "VERIFIED",
                    "contradiction": False, "grounded": True, "value": float(val), "raw_value": raw,
                    "scale_multiplier": 1.0, "doc": 0, "doc_id": "d0", "role": "base",
                    "page_number": 1, "verbatim": _verb[rk], "bbox": list(find_bboxes(pdf, 1, needle)[0])}

        by_key = {("a", "2024"): _item("a", 300, "300", "800"),
                  ("b", "2024"): _item("b", 150, "150", "150"),
                  ("total", "2024"): _item("total", 950, "950", "950")}
        recon = {"decision": "NEEDS_REVIEW",
                 "tables": {"decision": "VERIFIED", "doc_ids": ["d0"], "restated_count": 0,
                            "unchanged_count": 3, "drift_count": 0, "baseline_mismatch_count": 0,
                            "by_key": by_key, "items": list(by_key.values())},
                 "prose": {}, "checks": [], "violations": []}
        rules = [("table_sum_eq", ["a", "b"], "total", "2024", 0.01)]
        summary = heal_table_prose_result(
            recon, {"d0": doc}, rules, pdf_data_by_doc={"d0": pdf},
            heal_fn=lambda s, u, imgs, h: {"transcription": "800", "has_parentheses": False,
                                           "has_minus": False, "scale_text": None, "confidence": "high"})
        assert summary["repaired"] is True
        cov = {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"},
               "budget_exceeded": False, "uninspected_pages": [], "low_quality_scan_pages": [],
               "uninspected_visual_pages": []}
        bundle = export_corpus_proof({"d0": doc}, {}, tables_reconciliation=recon["tables"],
                                     table_prose_rules=rules, coverage_by_doc={"d0": cov})
        assert bundle["healed"] is True and len(bundle["repair_trace"]) == 1
        ver = verify_corpus_proof(bundle, {"d0": doc}, pdf_bytes_by_doc={"d0": pdf})
        assert ver["ok"] is True, ver["errors"]
        t1 = copy.deepcopy(bundle)
        t1["repair_trace"][0]["after_value"] = 999.0
        assert verify_corpus_proof(t1, {"d0": doc}, pdf_bytes_by_doc={"d0": pdf})["ok"] is False


class TestQueryOptIn:
    def test_heal_opt_in_zero_diff_no_violations(self):
        d = fitz.open()
        p = d.new_page()
        p.insert_text((72, 72), "Section 1.1 Operative Clause. The operative clause binds both parties here.")
        pdf = d.tobytes()
        doc = parse(pdf, "pdf")
        fields = [{"name": "probe", "strategy": "llm", "hint": "operative clause probe", "retrieve": ["clause"]}]
        calls = []

        def _stub(s, u, imgs, h):
            calls.append(1)
            return {"transcription": "x"}

        r_off = query(doc, [dict(f) for f in fields], pdf, deep=False, coverage="full", heal=False)
        r_on = query(doc, [dict(f) for f in fields], pdf, deep=False, coverage="full", heal=True, heal_fn=_stub)
        assert calls == []
        assert r_off["meta"]["decision"] == r_on["meta"]["decision"]

    def test_heal_budget_breaker(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        fields = _fields_ocr_error(pdf)
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        result = {"fields": {k: dict(v) for k, v in fields.items()},
                  "meta": {"coverage": {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"}}}}
        verify_result(result, doc, invariants=invs, reconcile=False)
        assert result["meta"]["decision"] == "NEEDS_REVIEW"

        class _Ledger:
            cost_usd = 0.0
            budget_exceeded = False

        calls = []

        def _stub(s, u, imgs, h):
            calls.append(1)
            return {"transcription": "800"}

        summary = maybe_heal_result(result, doc, invs, pdf_data=pdf, heal=True, heal_fn=_stub,
                                    max_cost_usd=0.0, ledger=_Ledger())
        assert calls == [] and summary["repaired"] is False


class TestLeg26HardeningRegressions:
    def test_table_prose_le_preserved_after_heal(self):
        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])

        def _item(rk, val, raw, needle):
            return {"row_key": rk, "period_key": "2024", "status": "UNCHANGED", "decision": "VERIFIED",
                    "contradiction": False, "grounded": True, "value": float(val), "raw_value": raw,
                    "scale_multiplier": 1.0, "doc": 0, "doc_id": "d0", "role": "base",
                    "page_number": 1, "verbatim": raw, "bbox": list(find_bboxes(pdf, 1, needle)[0])}

        by_key = {("a", "2024"): _item("a", 300, "300", "800"),
                  ("b", "2024"): _item("b", 150, "150", "150"),
                  ("total", "2024"): _item("total", 950, "950", "950")}
        recon = {
            "decision": "NEEDS_REVIEW",
            "tables": {"decision": "VERIFIED", "doc_ids": ["d0"], "by_key": by_key, "items": list(by_key.values())},
            "prose": {"cap": {"value": "100", "grounded": True, "page_number": 1, "verbatim": "100"}},
            "checks": [], "violations": [{"rule": ["table_prose_le", "total", "2024", "cap"], "ok": False}],
        }
        rules = [
            ("table_sum_eq", ["a", "b"], "total", "2024", 0.01),
            ("table_prose_le", "total", "2024", "cap", 0.01),
        ]
        heal_table_prose_result(recon, {"d0": doc}, rules, pdf_data_by_doc={"d0": pdf},
                                heal_fn=lambda s, u, imgs, h: {"transcription": "800"})
        assert recon["decision"] == "NEEDS_REVIEW"
        assert len(recon["violations"]) == 1

    def test_forged_scale_banner_and_stripped_fields_rejected(self):
        from qleric.heal import verify_repair_trace
        from qleric.ingest.images import crop_bytes_sha256

        pdf = _pdf_three_numbers()
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
        bb = list(find_bboxes(pdf, 1, "800")[0])
        sha = crop_bytes_sha256(pdf, 1, bb, dpi=220)
        forged_banner = [{
            "field_or_cell": "scale_banner[0]", "kind": "scale_banner",
            "before_value": 1.0, "before_reason": "header_banner", "residual": 0.0,
            "tol": 0.01, "crop_sha256": sha, "crop_bbox": bb, "crop_dpi": 220,
            "page_number": 1, "after_value": 1.0, "after_literal": None,
            "new_residual": 999999.0, "status": "repaired",
        }]
        ok, _ = verify_repair_trace(forged_banner, {}, doc, pdf_data=pdf)
        assert ok is False

        fields = _fields_ocr_error(pdf)
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        viols = check_invariants(fields, invs)
        summary = heal_field_result(fields, viols, doc, pdf_data=pdf,
                                    heal_fn=lambda s, u, imgs, h: {"transcription": "800", "confidence": "high"})
        res = {"fields": dict(fields), "meta": {"coverage": {"mode": "full", "coverage_ratio": 1.0,
                                                                "page_states": {"1": "INSPECTED_DEEP"}}}}
        verify_result(res, doc, invariants=invs, reconcile=False)
        res["meta"]["repair_trace"] = summary["repair_trace"]
        res["meta"]["healed"] = True
        bundle = export_proof(res, doc, invariants=invs)
        for key in ("after_literal", "new_residual"):
            tampered = copy.deepcopy(bundle)
            tampered["repair_trace"][0][key] = None
            assert verify_proof(tampered, doc, pdf_data=pdf)["ok"] is False

    def test_confirmed_source_error_with_verified_fast_rejected(self):
        from qleric.ingest.images import crop_bytes_sha256
        from qleric.schema import query_schema

        d = fitz.open(); p = d.new_page()
        p.insert_text((72, 72), "Fee: $1,000.00")
        pdf = d.tobytes(); d.close()
        doc = parse(pdf, "pdf")
        schema = {"schema_version": "2.0", "domain_id": "t",
                  "fields": [{"name": "fee", "type": "money", "anchors": ["Fee"]}]}
        res = query_schema(doc, schema, pdf, deep=False)
        bundle = export_proof(res, doc)
        assert bundle["decision"] == "VERIFIED_FAST"
        bb = list(find_bboxes(pdf, 1, "1,000.00")[0])
        sha = crop_bytes_sha256(pdf, 1, bb, dpi=220)
        bundle["repair_trace"] = [{
            "field_or_cell": "fee", "kind": "field", "before_value": 1000.0,
            "before_reason": "ocr_page", "residual": 500.0, "tol": 0.01,
            "crop_sha256": sha, "crop_bbox": bb, "crop_dpi": 220, "page_number": 1,
            "after_value": 1000.0, "after_literal": "1000", "new_residual": 500.0,
            "status": "confirmed_source_error",
        }]
        assert verify_proof(bundle, doc, pdf_data=pdf)["ok"] is False
        bundle["fields"]["fee"]["doc_id"] = "d0"
        cb = export_corpus_proof({"d0": doc}, bundle["fields"],
                                 tables_reconciliation={"decision": "VERIFIED", "repair_trace": bundle["repair_trace"],
                                                        "doc_ids": ["d0"], "items": []})
        cb["decision"] = "VERIFIED_FAST"
        cb["repair_trace"][0]["doc_id"] = "d0"
        assert verify_corpus_proof(cb, {"d0": doc}, pdf_bytes_by_doc={"d0": pdf})["ok"] is False

    def test_table_item_no_double_scale_and_row_cell_crop_sha(self):
        from qleric.heal import verify_repair_trace
        from qleric.ingest.images import crop_bytes_sha256

        pdf = _pdf_three_numbers(a_ink="800", b_ink="150", t_ink="950")
        doc = Document(format="PDF", pages=[Page(number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])

        def _it(rk, val, raw, needle):
            return {"row_key": rk, "period_key": "2024", "status": "UNCHANGED", "decision": "VERIFIED",
                    "contradiction": False, "grounded": True, "value": float(val) * 1000.0, "raw_value": raw,
                    "scale_multiplier": 1000.0, "doc": 0, "doc_id": "d0", "role": "base",
                    "page_number": 1, "verbatim": raw, "bbox": list(find_bboxes(pdf, 1, needle)[0])}

        by_key = {("a", "2024"): _it("a", 300, "300", "800"),
                  ("b", "2024"): _it("b", 150, "150", "150"),
                  ("total", "2024"): _it("total", 950, "950", "950")}
        recon = {"decision": "NEEDS_REVIEW",
                 "tables": {"decision": "VERIFIED", "doc_ids": ["d0"], "by_key": by_key, "items": list(by_key.values())},
                 "prose": {}, "checks": [], "violations": []}
        rules = [("table_sum_eq", ["a", "b"], "total", "2024", 1.0)]
        summary = heal_table_prose_result(
            recon, {"d0": doc}, rules, pdf_data_by_doc={"d0": pdf},
            heal_fn=lambda s, u, imgs, h: {"transcription": "800", "scale_text": "in thousands", "confidence": "high"})
        assert summary["repaired"] is True
        assert by_key[("a", "2024")]["value"] == 800000.0

        bb = list(find_bboxes(pdf, 1, "800")[0])
        sha = crop_bytes_sha256(pdf, 1, bb, dpi=220)
        fmap = {"tbl": {"value": [{"col": "800", "col__crop_sha256": "0" * 64}], "grounded": True}}
        tr = [{"field_or_cell": "tbl[0].col", "kind": "table_row_cell", "before_value": 300.0,
               "before_reason": "ocr_page", "residual": 500.0, "tol": 0.01,
               "crop_sha256": sha, "crop_bbox": bb, "crop_dpi": 220, "page_number": 1,
               "after_value": 800.0, "after_literal": "800", "new_residual": 0.0, "status": "repaired"}]
        ok, _ = verify_repair_trace(tr, fmap, doc, pdf_data=pdf)
        assert ok is False

    def test_query_schema_with_derived_fields_and_heal(self):
        from qleric.documents import TextBlock
        from qleric.schema import query_schema

        pdf = _pdf_three_numbers(a_ink="800", b_ink="150", t_ink="950")
        bb_a = find_bboxes(pdf, 1, "800")[0]
        bb_b = find_bboxes(pdf, 1, "150")[0]
        bb_t = find_bboxes(pdf, 1, "950")[0]
        doc = Document(format="PDF", pages=[Page(
            number=1, text="Alpha: 300\nBeta: 150\nTotal: 950\n", ocr=True,
            blocks=(
                TextBlock(text="Alpha: 300", bbox=tuple(bb_a)),
                TextBlock(text="Beta: 150", bbox=tuple(bb_b)),
                TextBlock(text="Total: 950", bbox=tuple(bb_t)),
            ),
        )])
        raw = {
            "schema_version": "2.0", "domain_id": "t",
            "policy": {"heal": True, "coverage": "full"},
            "fields": [
                {"name": "a", "type": "number", "anchors": ["Alpha"]},
                {"name": "b", "type": "number", "anchors": ["Beta"]},
                {"name": "total", "type": "number", "anchors": ["Total"]},
            ],
            "derived_fields": [
                {"name": "check_sum", "type": "number",
                 "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}},
            ],
            "invariants": [["sum_eq", ["a", "b"], "total", 0.01]],
        }
        calls = []

        def _stub(s, u, imgs, h):
            calls.append(1)
            return {"transcription": "800", "has_parentheses": False, "has_minus": False,
                    "scale_text": None, "confidence": "high"}

        res = query_schema(doc, raw, pdf, deep=False, heal_fn=_stub)
        assert len(calls) == 1
        assert res["fields"]["a"]["value"] == "800"
        assert res["fields"]["check_sum"]["value"] == 950
        assert res["meta"]["healed"] is True
        assert res["meta"]["decision"] == "VERIFIED"
        bundle = export_proof(res, doc, invariants=raw["invariants"])
        ver = verify_proof(bundle, doc, pdf_data=pdf)
        assert ver["ok"] is True, ver["errors"]

    def test_invariants_evaluate_accounting_parentheses(self):
        invs = [("sum_eq", ["a", "b"], "total", 0.01)]
        bad = {
            "a": {"value": "1,800", "grounded": True},
            "b": {"value": "(200)", "grounded": True},
            "total": {"value": "1,900", "grounded": True},
        }
        assert len(check_invariants(bad, invs)) == 1
        good = {
            "a": {"value": "1,800", "grounded": True},
            "b": {"value": "(200)", "grounded": True},
            "total": {"value": "1,600", "grounded": True},
        }
        assert check_invariants(good, invs) == []
