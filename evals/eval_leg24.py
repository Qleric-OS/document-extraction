"""Leg 24 benchmark suite (VISUAL_CROP_SUITE): 30 visual docs (checkbox/sig/chart) + 15 controls.

Run $0 dry check:  python3 -u evals/eval_leg24.py
Run live VLM eval: python3 -u evals/eval_leg24.py --priced --max-budget-usd 0.15
"""
from __future__ import annotations

import argparse
import copy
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

from qleric import costs, export_proof, parse, query, verify_proof
from qleric.lm import DEFAULT_MODEL


def _render_box_png(w: int, h: int, draw_fn) -> bytes:
    d = fitz.open()
    pg = d.new_page(width=w, height=h)
    draw_fn(pg, w, h)
    png = pg.get_pixmap(dpi=150, alpha=False).tobytes("png")
    d.close()
    return png


def _build_checkbox_pdf(idx: int) -> tuple[bytes, dict, str]:
    approved = (idx % 2 == 0)
    want = "Approved" if approved else "Rejected"

    def _draw(p, w, h):
        p.draw_rect(fitz.Rect(2, 2, w - 2, h - 2), color=(0.2, 0.2, 0.2), width=1.2)
        # Checkbox 1: Approved
        p.draw_rect(fitz.Rect(16, 18, 38, 40), color=(0, 0, 0), width=2)
        if approved:
            p.draw_line((19, 29), (26, 36), color=(0, 0, 0), width=3)
            p.draw_line((26, 36), (36, 21), color=(0, 0, 0), width=3)
        p.insert_text((46, 35), "Approved", fontsize=15, color=(0, 0, 0))

        # Checkbox 2: Rejected
        p.draw_rect(fitz.Rect(160, 18, 182, 40), color=(0, 0, 0), width=2)
        if not approved:
            p.draw_line((163, 29), (170, 36), color=(0, 0, 0), width=3)
            p.draw_line((170, 36), (180, 21), color=(0, 0, 0), width=3)
        p.insert_text((190, 35), "Rejected", fontsize=15, color=(0, 0, 0))

    png = _render_box_png(300, 62, _draw)
    d = fitz.open()
    p = d.new_page(width=612, height=792)
    p.insert_text((50, 70), "1. Compliance Authorization\nSee checked selection below:", fontsize=11)
    p.insert_image(fitz.Rect(50, 110, 350, 172), stream=png)
    raw = d.tobytes()
    d.close()
    field = {
        "name": "checkbox_choice",
        "hint": "Look at which checkbox has an X or checkmark inside its square box: return EXACTLY 'Approved' or 'Rejected'.",
        "strategy": "llm",
    }
    return raw, field, want


def _build_signature_pdf(idx: int) -> tuple[bytes, dict, str]:
    signed = (idx % 2 == 0)
    want = "Signed" if signed else "Blank"

    def _draw(p, w, h):
        p.draw_rect(fitz.Rect(2, 2, w - 2, h - 2), color=(0.3, 0.3, 0.3), width=1.2)
        p.insert_text((14, 24), "Authorized Signature Box:", fontsize=12, color=(0, 0, 0))
        p.draw_line((16, 76), (w - 18, 76), color=(0, 0, 0), width=1.5)
        if signed:
            # Draw distinct handwritten cursive-like loops above signature line
            pts = [(32, 68), (52, 42), (72, 70), (96, 38), (118, 66), (145, 44), (175, 62), (210, 50), (242, 60)]
            for a, b in zip(pts, pts[1:]):
                p.draw_line(a, b, color=(0.05, 0.1, 0.6), width=2.4)
            p.insert_text((28, 96), f"Signer #{idx + 1}: E. Vance", fontsize=11, color=(0.05, 0.1, 0.6))
        else:
            p.insert_text((28, 96), "(Empty signature line - unsigned)", fontsize=11, color=(0.3, 0.3, 0.3))

    png = _render_box_png(320, 112, _draw)
    d = fitz.open()
    p = d.new_page(width=612, height=792)
    p.insert_text((50, 70), "2. Execution Block\nAuthorized Signature status box below:", fontsize=11)
    p.insert_image(fitz.Rect(50, 110, 370, 222), stream=png)
    raw = d.tobytes()
    d.close()
    field = {
        "name": "signature_status",
        "hint": "Inspect the signature line inside the box: return EXACTLY 'Signed' if handwritten signature strokes and signer name appear above/on the line, or 'Blank' if the signature line is unsigned/empty.",
        "strategy": "llm",
    }
    return raw, field, want


def _build_chart_pdf(idx: int) -> tuple[bytes, dict, str]:
    q1 = 30 + idx * 3
    q2 = 50 + idx * 4
    q3 = 75 + idx * 5
    want = f"${q3}M"

    def _draw(p, w, h):
        p.draw_rect(fitz.Rect(2, 2, w - 2, h - 2), color=(0.3, 0.3, 0.3), width=1.0)
        p.insert_text((16, 22), "Quarterly Output ($ Millions)", fontsize=13, color=(0, 0, 0))
        # Axis
        p.draw_line((40, 165), (320, 165), color=(0, 0, 0), width=1.5)
        bars = [("Q1", q1, 60), ("Q2", q2, 145), ("Q3", q3, 230)]
        for lbl, val, bx in bars:
            bh = min(115, int(val * 0.85))
            top = 165 - bh
            p.draw_rect(fitz.Rect(bx, top, bx + 48, 165), color=(0, 0, 0), fill=(0.2, 0.45, 0.78))
            p.insert_text((bx + 6, top - 6), f"${val}M", fontsize=12, color=(0, 0, 0))
            p.insert_text((bx + 14, 182), lbl, fontsize=12, color=(0, 0, 0))

    png = _render_box_png(340, 196, _draw)
    d = fitz.open()
    p = d.new_page(width=612, height=792)
    p.insert_text((50, 70), "Figure 3: Bar Chart Summary for Q1, Q2, and Q3 Output.", fontsize=11)
    p.insert_image(fitz.Rect(50, 105, 390, 301), stream=png)
    raw = d.tobytes()
    d.close()
    field = {
        "name": "q3_output",
        "hint": "Read the exact label directly above the Q3 bar in the chart (format like '$75M').",
        "strategy": "llm",
    }
    return raw, field, want


def _build_control_pdf(idx: int) -> bytes:
    d = fitz.open()
    p = d.new_page()
    p.insert_text((50, 70), f"Service Addendum #{idx + 1}\nMonthly Fee: ${900 + idx * 25:,}.00\nStandard text only.", fontsize=11)
    icon_png = _render_box_png(18, 18, lambda pg, w, h: pg.draw_circle((9, 9), 5, fill=(0.2, 0.2, 0.2)))
    p.insert_image(fitz.Rect(520, 20, 536, 36), stream=icon_png)
    raw = d.tobytes()
    d.close()
    return raw


CONTROL_FIELD = {
    "name": "monthly_fee",
    "strategy": "local",
    "anchors": ["monthly fee"],
    "normalize": r"Monthly Fee:\s*(\$[0-9,.]+)",
}


def run_eval(*, priced: bool, model: str | None, max_budget_usd: float) -> int:
    t0 = time.perf_counter()
    counts_by_cat = {"checkbox": [0, 0], "signature": [0, 0], "chart": [0, 0]}
    sha_replay_ok = 0
    sha_tamper_ok = 0
    ctrl_fg = 0
    ctrl_calls = 0
    zero_diff_ok = 0

    budget_spent = 0.0

    def _norm_ans(s: str | None) -> str:
        return " ".join(str(s or "").strip().lower().rstrip(".").split())

    def _dry_vlm_for(expected: str, field_name: str):
        def _fn(sys_p, usr_p, imgs, hint):
            return {"fields": {field_name: {"value": expected, "confidence": "high"}}}
        return _fn

    cases: list[tuple[str, bytes, dict, str]] = []
    for i in range(10):
        raw, fld, want = _build_checkbox_pdf(i)
        cases.append(("checkbox", raw, fld, want))
    for i in range(10):
        raw, fld, want = _build_signature_pdf(i)
        cases.append(("signature", raw, fld, want))
    for i in range(10):
        raw, fld, want = _build_chart_pdf(i)
        cases.append(("chart", raw, fld, want))

    visual_crops_run = 0
    with costs.track_costs() as total_tracker:
        for cat, raw, fld, want in cases:
            doc = parse(raw, "pdf")
            vfn = None if priced else _dry_vlm_for(want, fld["name"])
            rem = max(0.0, max_budget_usd - total_tracker.snapshot()["cost_usd"])
            res = query(
                doc, [fld], raw,
                deep=False, coverage="full", max_cost_usd=rem if priced else None,
                visual=True, visual_model=model, visual_fn=vfn,
            )
            counts_by_cat[cat][1] += 1
            got_rec = res["fields"][fld["name"]]
            if got_rec.get("source") == "vlm-crop":
                visual_crops_run += 1
            if got_rec.get("grounded") and _norm_ans(got_rec.get("value")) == _norm_ans(want):
                counts_by_cat[cat][0] += 1

            if got_rec.get("grounded") and got_rec.get("source") == "vlm-crop":
                bundle = export_proof(res, doc)
                v_clean = verify_proof(bundle, doc, pdf_data=raw)
                if v_clean["ok"]:
                    sha_replay_ok += 1
                bad = copy.deepcopy(bundle)
                bad["fields"][fld["name"]]["crop_sha256"] = "f" * 64
                if not verify_proof(bad, doc, pdf_data=raw)["ok"]:
                    sha_tamper_ok += 1

        # 15 non-visual text controls -> 0 VLM calls, 0 fg, 0-diff vs visual=False
        for i in range(15):
            raw = _build_control_pdf(i)
            doc = parse(raw, "pdf")
            before_calls = total_tracker.snapshot()["calls"]
            r_off = query(doc, [CONTROL_FIELD], raw, deep=False, coverage="full", visual=False)
            r_on = query(doc, [CONTROL_FIELD], raw, deep=False, coverage="full", visual=True, visual_model=model)
            after_calls = total_tracker.snapshot()["calls"]
            ctrl_calls += (after_calls - before_calls)
            if (
                r_off["fields"]["monthly_fee"]["value"] == r_on["fields"]["monthly_fee"]["value"]
                and r_off["meta"]["decision"] == r_on["meta"]["decision"] == "VERIFIED"
            ):
                zero_diff_ok += 1
            else:
                ctrl_fg += 1

        snap = total_tracker.snapshot()
        budget_spent = float(snap["cost_usd"])

    total_hits = sum(c[0] for c in counts_by_cat.values())
    total_n = sum(c[1] for c in counts_by_cat.values())
    acc = total_hits / total_n if total_n else 0.0
    cost_per_crop = (budget_spent / visual_crops_run) if visual_crops_run else 0.0
    elapsed = time.perf_counter() - t0

    mode_lbl = f"PRICED ({model or DEFAULT_MODEL})" if priced else "DRY ($0 stub)"
    print(f"=== VISUAL_CROP_SUITE [{mode_lbl}, {elapsed:.2f}s] ===")
    print(
        f"  accuracy={total_hits}/{total_n} ({acc:.4f}) "
        f"[checkbox={counts_by_cat['checkbox'][0]}/10, "
        f"sig={counts_by_cat['signature'][0]}/10, "
        f"chart={counts_by_cat['chart'][0]}/10]"
    )
    print(
        f"  cost=${budget_spent:.6f} (${cost_per_crop:.6f}/crop across {visual_crops_run} crops) "
        f"| crop_sha_replay={sha_replay_ok}/30 | crop_sha_tamper={sha_tamper_ok}/30 "
        f"| controls={zero_diff_ok}/15 (vlm_calls={ctrl_calls}, fg={ctrl_fg})"
    )
    ok = (
        acc >= 0.85
        and cost_per_crop <= 0.005
        and sha_replay_ok == 30
        and sha_tamper_ok == 30
        and zero_diff_ok == 15
        and ctrl_calls == 0
        and ctrl_fg == 0
    )
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Leg 24 Visual Crop VLM Evaluation")
    ap.add_argument("--priced", action="store_true", help="Call live VLM over tight crops")
    ap.add_argument("--model", default=None, help="Override VLM model")
    ap.add_argument("--max-budget-usd", type=float, default=0.15)
    args = ap.parse_args()
    raise SystemExit(run_eval(priced=args.priced, model=args.model, max_budget_usd=args.max_budget_usd))
