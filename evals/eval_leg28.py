"""Leg 28 benchmark (VECTOR_VISUAL_GAUNTLET): 45 vector PDFs + 15 clean controls.

15 vector checkbox/signature + 15 strikethrough-vs-underline + 15 vector
chart-plus-prose + 15 clean text controls. Dry mode uses $0 stubs; --priced
routes crops through the configured VLM.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import fitz

from qleric import (
    chart_value_field,
    costs,
    export_proof,
    parse,
    query,
    verify_proof,
)
from qleric.lm import DEFAULT_MODEL
from qleric.verify.invariants import check_invariants

import re as _re

_NUM_RE = _re.compile(r"[-+]?\d[\d,]*")
_WORD_RE = _re.compile(r"[a-z]+")


def _toks(s: object) -> set[str]:
    return set(_WORD_RE.findall(str(s or "").lower()))


def _canon_checkbox(s: object) -> str | None:
    t = _toks(s)
    if not t:
        return None
    neg = bool(t & {"not", "no", "never", "without", "un"})
    if t & {"unchecked", "unticked", "unmarked", "unselected"}:
        return "no"
    if t & {"checked", "ticked", "marked", "selected", "ticked"}:
        return "no" if neg or "unchecked" in str(s).lower() else "yes"
    if t & {"approved", "yes", "true", "present"}:
        return "no" if neg else "yes"
    if t & {"rejected", "reject", "declined", "denied"}:
        return "yes" if neg else "no"
    if t & {"blank", "empty", "absent", "missing", "unsigned"}:
        return "yes" if neg else "no"
    if t & {"no", "none", "null", "nobody"}:
        return "yes" if neg and "no" not in t else "no"
    if "check" in t or "tick" in t or "mark" in t or "box" in t:
        return "no" if neg or t & {"blank", "empty"} else "yes"
    return None


def _canon_sig(s: object) -> str | None:
    t = _toks(s)
    if not t:
        return None
    neg = bool(t & {"not", "no", "never", "without"})
    if t & {"unsigned", "blank", "empty", "absent", "missing"}:
        return "present" if neg else "null"
    if t & {"signed", "present", "signature", "sig"}:
        # "no signature" / "not signed" / "signature blank" all mean blank.
        if neg or t & {"blank", "empty", "absent", "missing"}:
            # "signature blank" has both signature+blank: blank wins above, but
            # "signature present" must stay present.
            if t & {"blank", "empty", "absent", "missing"} and "present" not in t:
                return "null"
            if neg:
                return "null"
        return "present"
    if t & {"yes", "true"}:
        return "null" if neg else "present"
    if t & {"no", "none", "null"}:
        return "present" if neg and len(t) > 1 else "null"
    return None


def _chart_num(cell: object) -> int | None:
    m = _NUM_RE.search(str(cell or ""))
    if not m:
        return None
    try:
        return int(float(m.group(0).replace(",", "")))
    except Exception:
        return None


def _row_numbers(cells: list) -> list[int]:
    out: list[int] = []
    for c in cells:
        for m in _NUM_RE.findall(str(c or "")):
            try:
                out.append(int(float(m.replace(",", ""))))
            except Exception:
                continue
    return out


def _vlm_quarter_values(rows: object) -> dict[str, int]:
    out: dict[str, int] = {}
    if not isinstance(rows, list):
        return out
    for r in rows:
        if not isinstance(r, list):
            continue
        lows = [str(c or "").lower() for c in r]
        tag = None
        for want in ("q1", "q2"):
            if any(want in c for c in lows):
                tag = want
                break
        if tag is None or tag in out:
            continue
        nums = [v for v in _row_numbers(r) if v not in (1, 2)]
        if not nums:
            nums = _row_numbers(r)
        if nums:
            out[tag] = max(nums)
    return out


def _checkbox_pdf(idx: int):
    checked = (idx % 2 == 0)
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), f"Form {idx}: Executive Approval Checkbox")
    pg.draw_rect(fitz.Rect(72, 100, 84, 112), width=1.2)
    if checked:
        pg.draw_line((74, 106), (79, 111), width=1.2)
        pg.draw_line((79, 111), (90, 100), width=1.2)
    raw = d.tobytes()
    d.close()
    fld = {"name": "approval_status", "hint": "checkbox approved yes or no", "strategy": "llm"}
    return raw, fld, ("Yes" if checked else "No")


def _sig_pdf(idx: int):
    signed = (idx % 2 == 0)
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), f"Agreement {idx}: Authorized signature below")
    pg.draw_line((72, 200), (250, 200), width=1.0)
    if signed:
        pg.draw_line((90, 195), (140, 185), width=1.0)
        pg.draw_line((140, 185), (180, 197), width=1.0)
    raw = d.tobytes()
    d.close()
    fld = {"name": "sig_status", "hint": "signature present or blank", "strategy": "llm"}
    return raw, fld, ("present" if signed else "null")


def _strike_pdf(idx: int):
    old_v, new_v = 100 + idx * 5, 200 + idx * 5
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 60), f"Section Heading {idx} Price Terms")
    pg.insert_text((72, 100), f"Old price ${old_v} per unit")
    pg.insert_text((72, 130), f"New price ${new_v} per unit")
    words = pg.get_text("words")
    for w in words:
        if w[1] < 75:
            x0, y0, x1, y1 = w[:4]
            pg.draw_line((x0, y1 + 1.0), (x1, y1 + 1.0), width=1.0)
    for w in words:
        if str(old_v) in w[4]:
            _, y0, _, y1 = w[:4]
            pg.draw_line((70, 0.5 * (y0 + y1)), (260, 0.5 * (y0 + y1)), width=1.0)
            break
    raw = d.tobytes()
    d.close()
    fld = {"name": "price", "strategy": "local", "anchors": ["price"],
           "normalize": r"\$[\d,]+", "match_first": True, "retrieve": ["price"]}
    return raw, fld, f"${new_v}"


def _chart_pdf(idx: int):
    q1, q2 = 100 + idx * 7, 120 + idx * 11
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 30), f"Quarterly sales chart {idx}")
    pg.draw_line((72, 300), (300, 300), width=1.0)
    pg.draw_line((72, 150), (72, 300), width=1.0)
    for i in range(2):
        x = 90 + i * 60
        pg.draw_rect(fitz.Rect(x, 300 - (50 + i * 20), x + 30, 300),
                     fill=(0.2, 0.4, 0.8), width=0.5)
        pg.insert_text((x, 310), f"Q{i + 1} {[q1, q2][i]}")
    pg.insert_text((72, 330), f"Total sales {q1 + q2}")
    raw = d.tobytes()
    d.close()
    pfld = {"name": "total", "strategy": "local", "anchors": ["total sales"],
            "normalize": r"Total sales\s*(\d+)", "match_first": True}
    return raw, pfld, (q1, q2, q1 + q2)


def _control_pdf(idx: int):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 72), f"Monthly Fee: $1,2{idx % 10:02d}.00\nRoutine text paragraph {idx}.")
    raw = d.tobytes()
    d.close()
    return raw


CONTROL_FIELD = {"name": "monthly_fee", "strategy": "local", "anchors": ["monthly fee"],
                 "normalize": r"Monthly Fee:\s*(\$[0-9,.]+)"}


def run_eval(*, priced: bool, model: str | None, max_budget_usd: float) -> int:
    t0 = time.perf_counter()
    box_hits = box_n = 0
    strike_hits = strike_n = 0
    under_fp = 0
    chart_hits = chart_n = 0
    sha_ok = sha_tamper = 0
    sha_total = 0
    ctrl_ok = ctrl_calls = ctrl_fg = 0
    crops_run = 0

    def _norm(s):
        return " ".join(str(s or "").strip().lower().rstrip(".").split())

    with costs.track_costs() as tot:
        # 15 checkbox/signature vector PDFs.
        for i in range(8):
            raw, fld, want = _checkbox_pdf(i)
            doc = parse(raw, "pdf")
            vfn = None if priced else (lambda sp, up, im, hh, _w=want, _n=fld["name"]:
                                       {"fields": {_n: {"value": _w, "confidence": "high"}}})
            res = query(doc, [fld], raw, deep=False, coverage="full",
                        visual=True, visual_model=model, visual_fn=vfn)
            box_n += 1
            got = res["fields"][fld["name"]]
            if got.get("source") == "vlm-crop":
                crops_run += 1
            want_c = "yes" if _norm(want) == "yes" else "no"
            got_c = _canon_checkbox(got.get("value")) if got.get("grounded") else None
            if got_c == want_c:
                box_hits += 1
            if got.get("grounded") and got.get("source") == "vlm-crop":
                sha_total += 1
                if verify_proof(export_proof(res, doc), doc, pdf_data=raw)["ok"]:
                    sha_ok += 1
                bad = copy.deepcopy(export_proof(res, doc))
                bad["fields"][fld["name"]]["crop_sha256"] = "e" * 64
                if not verify_proof(bad, doc, pdf_data=raw)["ok"]:
                    sha_tamper += 1
        for i in range(7):
            raw, fld, want = _sig_pdf(i)
            doc = parse(raw, "pdf")
            if want == "null":
                vfn = (None if priced else (lambda sp, up, im, hh, _n=fld["name"]:
                                            {"fields": {_n: {"value": None, "confidence": "high"}}}))
                res = query(doc, [fld], raw, deep=False, coverage="full",
                            visual=True, visual_model=model, visual_fn=vfn)
                box_n += 1
                got = res["fields"][fld["name"]]
                if got.get("source") == "vlm-crop":
                    crops_run += 1
                # Blank line: ungrounded null or grounded blank phrasing both count.
                if not got.get("grounded"):
                    box_hits += 1
                elif _canon_sig(got.get("value")) == "null":
                    box_hits += 1
                if got.get("grounded") and got.get("source") == "vlm-crop":
                    sha_total += 1
                    if verify_proof(export_proof(res, doc), doc, pdf_data=raw)["ok"]:
                        sha_ok += 1
                    bad = copy.deepcopy(export_proof(res, doc))
                    bad["fields"][fld["name"]]["crop_sha256"] = "e" * 64
                    if not verify_proof(bad, doc, pdf_data=raw)["ok"]:
                        sha_tamper += 1
                continue
            vfn = None if priced else (lambda sp, up, im, hh, _w=want, _n=fld["name"]:
                                       {"fields": {_n: {"value": _w, "confidence": "high"}}})
            res = query(doc, [fld], raw, deep=False, coverage="full",
                        visual=True, visual_model=model, visual_fn=vfn)
            box_n += 1
            got = res["fields"][fld["name"]]
            if got.get("source") == "vlm-crop":
                crops_run += 1
            if got.get("grounded") and _canon_sig(got.get("value")) == "present":
                box_hits += 1
            if got.get("grounded") and got.get("source") == "vlm-crop":
                sha_total += 1
                if verify_proof(export_proof(res, doc), doc, pdf_data=raw)["ok"]:
                    sha_ok += 1
                bad = copy.deepcopy(export_proof(res, doc))
                bad["fields"][fld["name"]]["crop_sha256"] = "e" * 64
                if not verify_proof(bad, doc, pdf_data=raw)["ok"]:
                    sha_tamper += 1

        # 15 strikethrough vs underline PDFs.
        for i in range(15):
            raw, fld, want = _strike_pdf(i)
            doc = parse(raw, "pdf", detect_strikethroughs=True)
            if not doc.meta.get("struck_spans"):
                under_fp += 1  # struck ink missed entirely
            res = query(doc, [dict(fld)], raw, deep=False, coverage="fast",
                        detect_strikethroughs=True)
            strike_n += 1
            got = res["fields"]["price"]
            if got.get("grounded") and got.get("value") == want:
                strike_hits += 1
            # Underline must never appear as struck.
            for s in doc.meta.get("struck_spans", []):
                if "heading" in str(s.get("text", "")).lower():
                    under_fp += 1

        # 15 vector chart-plus-prose PDFs.
        for i in range(15):
            raw, pfld, (q1, q2, tot_v) = _chart_pdf(i)
            doc = parse(raw, "pdf")
            if priced:
                cfn = None
            else:
                def _cfn(sp, up, im, hh, _q1=q1, _q2=q2):
                    return {"table": {"headers": ["Quarter", "Value"],
                                      "rows": [["Q1", str(_q1)], ["Q2", str(_q2)]]}}
                cfn = _cfn
            res = query(doc, [dict(pfld)], raw, deep=False, coverage="fast",
                        chart_tables=True, chart_fn=cfn, chart_model=model)
            chart_n += 1
            provs = res.get("meta", {}).get("chart_tables") or []
            if provs:
                crops_run += 1
            if not provs:
                continue
            # Score the VLM's own rows (never ground-truth vars): Q1/Q2 cells
            # must match the bars, and their sum must meet the prose total.
            vlm = _vlm_quarter_values(provs[0].get("rows"))
            pval = res["fields"]["total"].get("value")
            try:
                v1, v2 = vlm.get("q1"), vlm.get("q2")
                cells_ok = (v1 == int(q1) and v2 == int(q2))
                f1 = chart_value_field("q1", str(v1), provs[0]) if v1 is not None else {"value": None, "grounded": False}
                f2 = chart_value_field("q2", str(v2), provs[0]) if v2 is not None else {"value": None, "grounded": False}
                f3 = {"value": str(pval), "grounded": True, "verbatim": f"Total sales {pval}",
                      "page_number": 1}
                ok_inv = check_invariants({"q1": f1, "q2": f2, "total": f3},
                                          [("sum_eq", ["q1", "q2"], "total", 0.01)]) == []
            except Exception:
                cells_ok, ok_inv = False, False
            if cells_ok and ok_inv and str(pval) == str(tot_v):
                chart_hits += 1
            sha_total += 1
            bundle = export_proof(res, doc)
            if verify_proof(bundle, doc, pdf_data=raw)["ok"]:
                sha_ok += 1
            # Dual-key strictness: tampering either SHA alias alone must fail.
            both_rejected = False
            if bundle.get("chart_tables"):
                b1 = copy.deepcopy(bundle)
                b1["chart_tables"][0]["chart_crop_sha256"] = "d" * 64
                r1 = not verify_proof(b1, doc, pdf_data=raw)["ok"]
                b2 = copy.deepcopy(bundle)
                b2["chart_tables"][0]["crop_sha256"] = "e" * 64
                r2 = not verify_proof(b2, doc, pdf_data=raw)["ok"]
                both_rejected = bool(r1 and r2)
            if both_rejected:
                sha_tamper += 1

        # 15 clean controls: zero VLM, zero-diff, zero false regions.
        for i in range(15):
            raw = _control_pdf(i)
            doc = parse(raw, "pdf")
            before = tot.snapshot()["calls"]
            r_off = query(doc, [dict(CONTROL_FIELD)], raw, deep=False, coverage="full", visual=False)
            r_on = query(doc, [dict(CONTROL_FIELD)], raw, deep=False, coverage="full",
                         visual=True, visual_model=model)
            after = tot.snapshot()["calls"]
            ctrl_calls += (after - before)
            if (r_off["fields"]["monthly_fee"]["value"] == r_on["fields"]["monthly_fee"]["value"]
                    and r_off["meta"]["decision"] == r_on["meta"]["decision"] == "VERIFIED"
                    and not doc.meta.get("vector_regions")
                    and not doc.meta.get("struck_spans")):
                ctrl_ok += 1
            else:
                ctrl_fg += 1
        spent = float(tot.snapshot()["cost_usd"])

    box_acc = box_hits / box_n if box_n else 0.0
    strike_rec = strike_hits / strike_n if strike_n else 0.0
    chart_acc = chart_hits / chart_n if chart_n else 0.0
    per_crop = (spent / crops_run) if crops_run else 0.0
    elapsed = time.perf_counter() - t0
    mode = f"PRICED ({model or DEFAULT_MODEL})" if priced else "DRY ($0 stub)"
    print(f"=== VECTOR_VISUAL_GAUNTLET [{mode}, {elapsed:.2f}s] ===")
    print(f"  box_sig={box_hits}/{box_n} ({box_acc:.4f}) strike={strike_hits}/{strike_n} "
          f"({strike_rec:.4f}, under_fp={under_fp}) chart={chart_hits}/{chart_n} ({chart_acc:.4f})")
    print(f"  cost=${spent:.6f} (${per_crop:.6f}/crop across {crops_run} crops) "
          f"| sha_replay={sha_ok}/{sha_total} tamper={sha_tamper}/{sha_total} "
          f"| controls={ctrl_ok}/15 (calls={ctrl_calls}, fg={ctrl_fg})")
    ok = (strike_rec >= 0.95 and under_fp == 0 and box_acc >= 0.90 and chart_acc >= 0.85
          and per_crop <= 0.005 and sha_ok == sha_total and sha_tamper == sha_total
          and ctrl_ok == 15 and ctrl_calls == 0 and ctrl_fg == 0)
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Leg 28 Vector Visual Evaluation")
    ap.add_argument("--priced", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-budget-usd", type=float, default=5.0)
    args = ap.parse_args()
    raise SystemExit(run_eval(priced=args.priced, model=args.model,
                              max_budget_usd=args.max_budget_usd))
