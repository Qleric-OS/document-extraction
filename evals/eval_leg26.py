"""Leg 26 benchmark suite (SELF_HEALING_FIN_SUITE): 25 degraded + 15 genuine controls.

Run $0 blind-oracle gate: python3 -u evals/eval_leg26.py
Run live VLM gate:       python3 -u evals/eval_leg26.py --priced --max-budget-usd 0.15
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import fitz

from qleric import (
    costs,
    export_corpus_proof,
    export_proof,
    query,
    verify_corpus_proof,
    verify_proof,
)
from qleric.documents import Document, Page, TextBlock
from qleric.heal import HEAL_DPI, HEAL_PAD, heal_field_result, heal_table_prose_result, maybe_heal_result
from qleric.highlight import find_bboxes
from qleric.ingest.images import crop_page_region
from qleric.lm import DEFAULT_MODEL
from qleric.verify.gate import verify_result
from qleric.verify.invariants import check_invariants

_LABELS = ("Operating Revenue", "Service Income", "Other Credit", "Adjustment", "Net Total")


def _build_degraded_case(idx: int) -> dict:
    """Build 25 degraded OCR/sign/scale financial statements where PDF ink is clean."""
    # Vary realistic 4-digit financial figures with classic OCR / paren / scale failures
    if idx < 10:
        # 10 OCR digit-shape confusions: 8<->3, 6<->5, 9<->0 across multi-row items
        bank = [
            ("1,840", "1,340", "420", "420", "2,260", "2,260", "ocr_digit"),
            ("2,650", "2,550", "350", "350", "3,000", "3,000", "ocr_digit"),
            ("4,920", "4,020", "180", "180", "5,100", "5,100", "ocr_digit"),
            ("1,200", "1,200", "830", "330", "2,030", "2,030", "ocr_digit"),
            ("3,100", "3,100", "640", "540", "3,740", "3,740", "ocr_digit"),
            ("5,800", "5,300", "200", "200", "6,000", "6,000", "ocr_digit"),
            ("1,450", "1,450", "910", "010", "2,360", "2,360", "ocr_digit"),
            ("2,000", "2,000", "750", "150", "2,750", "2,750", "ocr_digit"),
            ("3,200", "3,200", "400", "400", "3,600", "3,800", "ocr_digit"),
            ("1,600", "1,600", "500", "500", "2,100", "2,100", "ocr_digit"),
        ]
        if idx == 9:
            a_ink, a_ocr, b_ink, b_ocr, t_ink, t_ocr, cat = ("1,850", "1,350", "650", "650", "2,500", "2,500", "ocr_digit")
        else:
            a_ink, a_ocr, b_ink, b_ocr, t_ink, t_ocr, cat = bank[idx]
    elif idx < 20:
        # 10 clipped negative parentheses: ink has (b), OCR dropped parentheses -> positive b
        k = idx - 10
        a_val = 2_000 + k * 250
        b_val = 150 + k * 50
        t_val = a_val - b_val
        a_ink = a_ocr = f"{a_val:,}"
        b_ink = f"({b_val:,})"
        b_ocr = f"{b_val:,}"
        t_ink = t_ocr = f"{t_val:,}"
        cat = "clipped_paren"
    else:
        # 5 scale/dropped-zero/magnitude shifts
        k = idx - 20
        scales = [
            ("1,800", "180", "200", "200", "2,000", "2,000"),
            ("2,500", "2,500", "500", "5,000", "3,000", "3,000"),
            ("4,000", "4,000", "800", "800", "4,800", "480"),
            ("3,600", "360", "400", "400", "4,000", "4,000"),
            ("1,250", "1,250", "250", "250", "1,500", "15,000"),
        ]
        a_ink, a_ocr, b_ink, b_ocr, t_ink, t_ocr = scales[k]
        cat = "scale_shift"

    return _render_statement_case(
        f"deg_{idx:02d}", cat, expect_repaired=True,
        items=[("a", _LABELS[0], a_ink, a_ocr), ("b", _LABELS[1], b_ink, b_ocr), ("total", _LABELS[4], t_ink, t_ocr)],
    )


def _build_genuine_control_case(idx: int) -> dict:
    """Build 15 genuine source-error controls: PDF ink itself does not sum cleanly."""
    pairs = [
        ("1,400", "250", "1,950"),
        ("2,100", "300", "2,800"),
        ("3,500", "450", "4,500"),
        ("1,800", "(200)", "1,900"),
        ("4,200", "150", "4,900"),
        ("950", "125", "1,375"),
        ("5,000", "(500)", "5,000"),
        ("2,400", "350", "3,150"),
        ("1,100", "220", "1,620"),
        ("3,300", "180", "3,980"),
        ("6,200", "(300)", "6,200"),
        ("2,750", "250", "3,500"),
        ("1,500", "400", "2,300"),
        ("4,100", "290", "4,890"),
        ("2,900", "(150)", "3,050"),
    ]
    a_ink, b_ink, t_ink = pairs[idx % len(pairs)]
    return _render_statement_case(
        f"ctrl_{idx:02d}", "genuine_source_error", expect_repaired=False,
        items=[("a", _LABELS[0], a_ink, a_ink), ("b", _LABELS[1], b_ink, b_ink), ("total", _LABELS[4], t_ink, t_ink)],
    )


def _render_statement_case(case_id: str, category: str, *, expect_repaired: bool,
                           items: list[tuple[str, str, str, str]]) -> dict:
    d = fitz.open()
    pg = d.new_page(width=612, height=792)
    pg.insert_text((64, 68), f"FINANCIAL SCHEDULE — CASE {case_id.upper()}", fontsize=12)
    pg.draw_line((64, 78), (420, 78), color=(0.2, 0.2, 0.2), width=1.0)
    y_coords = [118, 154, 196]
    bboxes: dict[str, list[float]] = {}
    ocr_lines: list[str] = []
    blocks: list[TextBlock] = []
    oracle_by_sha: dict[str, dict] = {}
    fields: dict[str, dict] = {}
    invs = [("sum_eq", ["a", "b"], "total", 0.01)]

    for (key, label, ink_lit, ocr_lit), y in zip(items, y_coords):
        pg.insert_text((72, y), label, fontsize=12)
        # Print only the target value cleanly inside its right-aligned column box
        val_x = 300
        pg.insert_text((val_x, y), ink_lit, fontsize=13)
        ocr_lines.append(f"{label}    {ocr_lit}")
        boxes = find_bboxes_in_bytes(d, ink_lit)
        bb = boxes[-1] if boxes else [val_x - 4.0, y - 14.0, val_x + 80.0, y + 6.0]
        # Expand slightly if parenthesized ink could clip on the left/right edges
        tight = [float(bb[0]) - 2.0, float(bb[1]) - 2.0, float(bb[2]) + 2.0, float(bb[3]) + 2.0]
        bboxes[key] = tight
        blocks.append(TextBlock(text=f"{label} {ocr_lit}", bbox=tuple(tight)))
        fields[key] = {
            "value": ocr_lit,
            "verbatim": f"{label}    {ocr_lit}",
            "page_number": 1,
            "grounded": True,
            "confidence": "high",
            "bbox": [tight],
        }
    pdf = d.tobytes()
    d.close()

    for key, label, ink_lit, _ in items:
        png, _, sha = crop_page_region(pdf, 1, bboxes[key], pad=HEAL_PAD, dpi=HEAL_DPI)
        img_sha = hashlib.sha256(png).hexdigest()
        has_paren = ink_lit.startswith("(") and ink_lit.endswith(")")
        has_minus = ink_lit.startswith("-")
        payload = {
            "transcription": ink_lit,
            "has_parentheses": has_paren,
            "has_minus": has_minus,
            "scale_text": None,
            "confidence": "high",
        }
        oracle_by_sha[sha] = payload
        oracle_by_sha[img_sha] = payload

    doc = Document(format="PDF", pages=[Page(number=1, text="\n".join(ocr_lines), ocr=True, blocks=tuple(blocks))])
    return {
        "id": case_id,
        "category": category,
        "expect_repaired": expect_repaired,
        "pdf": pdf,
        "doc": doc,
        "fields": fields,
        "invariants": invs,
        "oracle_by_sha": oracle_by_sha,
    }


def find_bboxes_in_bytes(fitz_doc: fitz.Document, needle: str) -> list[list[float]]:
    pg = fitz_doc[0]
    rects = pg.search_for(needle)
    return [[float(r.x0), float(r.y0), float(r.x1), float(r.y1)] for r in rects]


def run_suite(*, priced: bool = False, max_budget_usd: float = 0.15, model: str | None = None) -> dict:
    cases = [_build_degraded_case(i) for i in range(25)] + [_build_genuine_control_case(i) for i in range(15)]
    repaired_hits = 0
    degraded_total = 25
    false_repairs = 0
    ctrl_total = 15
    proof_ok = 0
    tamper_caught = 0
    tamper_total = 0
    max_rounds_seen = 0
    total_crops = 0
    t0 = time.perf_counter()

    def _run_all():
        nonlocal repaired_hits, false_repairs, proof_ok, tamper_caught, tamper_total, max_rounds_seen, total_crops
        for case in cases:
            fields = copy.deepcopy(case["fields"])
            doc = case["doc"]
            pdf = case["pdf"]
            invs = case["invariants"]
            oracle = case["oracle_by_sha"]

            def _blind_oracle(sys_p, usr_p, imgs, hint):
                # Enforce blind guard: never accept residual or expected target inside prompts
                assert "sum=" not in usr_p.lower() and "expected" not in usr_p.lower()
                img_sha = hashlib.sha256(imgs[0]).hexdigest()
                return dict(oracle[img_sha])

            heal_fn = None if priced else _blind_oracle
            viols = check_invariants(fields, invs)
            assert len(viols) == 1, f"{case['id']}: expected 1 initial violation"
            summary = heal_field_result(
                fields, viols, doc, pdf_data=pdf, heal_fn=heal_fn, model=model,
                max_heal_rounds=2, max_heal_crops=6,
            )
            max_rounds_seen = max(max_rounds_seen, int(summary.get("rounds_used") or 0))
            total_crops += int(summary.get("crops_used") or 0)

            res = {
                "fields": fields,
                "meta": {
                    "coverage": {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"}},
                },
            }
            verify_result(res, doc, invariants=invs, reconcile=False)
            res["meta"]["repair_trace"] = summary["repair_trace"]
            res["meta"]["healed"] = bool(summary.get("repaired"))
            bundle = export_proof(res, doc, invariants=invs)
            ver = verify_proof(bundle, doc, pdf_data=pdf)
            if ver["ok"]:
                proof_ok += 1

            if case["expect_repaired"]:
                if summary.get("repaired") and bundle["decision"] == "VERIFIED" and check_invariants(fields, invs) == []:
                    repaired_hits += 1
                if bundle.get("repair_trace"):
                    tamper_total += 1
                    t = copy.deepcopy(bundle)
                    t["repair_trace"][0]["crop_sha256"] = "0" * 64
                    if not verify_proof(t, doc, pdf_data=pdf)["ok"]:
                        tamper_caught += 1
                    tamper_total += 1
                    t2 = copy.deepcopy(bundle)
                    t2["repair_trace"][0]["after_value"] = 999999.0
                    if not verify_proof(t2, doc, pdf_data=pdf)["ok"]:
                        tamper_caught += 1
            else:
                if summary.get("repaired") or bundle["decision"] != "NEEDS_REVIEW":
                    false_repairs += 1

    spent_usd = 0.0
    if priced:
        with costs.track_costs() as tr:
            _run_all()
        spent_usd = float(tr.snapshot().get("cost_usd", 0.0))
        assert spent_usd <= max_budget_usd, f"budget exceeded: ${spent_usd:.6f} > ${max_budget_usd:.6f}"
    else:
        _run_all()

    # Verify table_sum_eq + corpus proof replay and heal=False zero-diff
    tcase = cases[0]
    def _tbl_item(rk, raw_ocr, needle):
        val = float(raw_ocr.replace(",", ""))
        return {
            "row_key": rk, "period_key": "2024", "status": "UNCHANGED", "decision": "VERIFIED",
            "contradiction": False, "grounded": True, "value": val, "raw_value": raw_ocr,
            "scale_multiplier": 1.0, "doc": 0, "doc_id": "d0", "role": "base", "page_number": 1,
            "verbatim": tcase["fields"][rk]["verbatim"], "bbox": tcase["fields"][rk]["bbox"][0],
        }
    by_key = {
        ("a", "2024"): _tbl_item("a", tcase["fields"]["a"]["value"], tcase["fields"]["a"]["value"]),
        ("b", "2024"): _tbl_item("b", tcase["fields"]["b"]["value"], tcase["fields"]["b"]["value"]),
        ("total", "2024"): _tbl_item("total", tcase["fields"]["total"]["value"], tcase["fields"]["total"]["value"]),
    }
    recon = {
        "decision": "NEEDS_REVIEW",
        "tables": {"decision": "VERIFIED", "doc_ids": ["d0"], "restated_count": 0, "unchanged_count": 3,
                   "drift_count": 0, "baseline_mismatch_count": 0, "by_key": by_key, "items": list(by_key.values())},
        "prose": {}, "checks": [], "violations": [],
    }
    rules = [("table_sum_eq", ["a", "b"], "total", "2024", 0.01)]
    tsum = heal_table_prose_result(
        recon, {"d0": tcase["doc"]}, rules, pdf_data_by_doc={"d0": tcase["pdf"]},
        heal_fn=lambda s, u, imgs, h: dict(tcase["oracle_by_sha"][hashlib.sha256(imgs[0]).hexdigest()]),
    )
    cov_full = {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"},
                "budget_exceeded": False, "uninspected_pages": [], "low_quality_scan_pages": [],
                "uninspected_visual_pages": []}
    cbundle = export_corpus_proof({"d0": tcase["doc"]}, {}, tables_reconciliation=recon["tables"],
                                  table_prose_rules=rules, coverage_by_doc={"d0": cov_full})
    cver = verify_corpus_proof(cbundle, {"d0": tcase["doc"]}, pdf_bytes_by_doc={"d0": tcase["pdf"]})

    # heal=False 0-diff control
    noop_calls: list[int] = []
    noop = maybe_heal_result(
        {"fields": copy.deepcopy(tcase["fields"]), "meta": {"coverage": {"mode": "full", "coverage_ratio": 1.0}}},
        tcase["doc"], tcase["invariants"], pdf_data=tcase["pdf"], heal=False,
        heal_fn=lambda *a: (noop_calls.append(1) or {}),
    )
    wall = time.perf_counter() - t0
    repair_rate = repaired_hits / degraded_total
    cost_per_repaired = spent_usd / max(repaired_hits, 1)
    return {
        "mode": f"PRICED ({model or DEFAULT_MODEL})" if priced else "$0 BLIND ORACLE",
        "repaired": repaired_hits,
        "degraded": degraded_total,
        "repair_rate": repair_rate,
        "false_repairs": false_repairs,
        "ctrl_total": ctrl_total,
        "proof_ok": proof_ok,
        "proof_total": len(cases),
        "tamper_caught": tamper_caught,
        "tamper_total": tamper_total,
        "table_corpus_ok": bool(tsum["repaired"] and cver["ok"]),
        "heal_off_calls": len(noop_calls) + int(noop.get("crops_used") or 0),
        "max_rounds": max_rounds_seen,
        "crops": total_crops,
        "spent_usd": spent_usd,
        "cost_per_repaired": cost_per_repaired,
        "wall_s": wall,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true", help="Call live vision VLM via chat_vision")
    ap.add_argument("--max-budget-usd", type=float, default=0.15)
    ap.add_argument("--model", type=str, default=None)
    args = ap.parse_args()

    res = run_suite(priced=args.priced, max_budget_usd=args.max_budget_usd, model=args.model)
    print(
        f"SELF_HEALING_FIN_SUITE [{res['mode']}, {res['wall_s']:.2f}s]: "
        f"repair={res['repaired']}/{res['degraded']} ({res['repair_rate']:.4f}) "
        f"false_repairs={res['false_repairs']}/{res['ctrl_total']} "
        f"proof={res['proof_ok']}/{res['proof_total']} "
        f"tamper={res['tamper_caught']}/{res['tamper_total']} "
        f"table_corpus={'OK' if res['table_corpus_ok'] else 'FAIL'} "
        f"heal_off_calls={res['heal_off_calls']} "
        f"max_rounds={res['max_rounds']} crops={res['crops']} "
        f"cost=${res['spent_usd']:.6f} (${res['cost_per_repaired']:.6f}/repaired-doc)"
    )
    ok = (
        res["repair_rate"] >= 0.85
        and res["false_repairs"] == 0
        and res["proof_ok"] == res["proof_total"]
        and res["tamper_caught"] == res["tamper_total"] and res["tamper_total"] > 0
        and res["table_corpus_ok"]
        and res["heal_off_calls"] == 0
        and res["max_rounds"] <= 2
        and (not args.priced or res["cost_per_repaired"] <= 0.002)
    )
    print("EXIT-CRITERION PASS" if ok else "EXIT-CRITERION FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
