"""Leg 18 evaluation harness:
  1. CONFLICT_AND_OVERRIDE_100PP (n=50 40-100pp docs: 20 buried overrides, 15 co-equal conflicts, 15 consistent controls).
  2. INVARIANT_SUITE (n=40 docs: 20 seeded scalar/date/sum/table/ratio/cap violations + 20 clean controls at $0).
  3. PROOF_REPLAY_AND_TAMPER_SUITE (n=30 clean + 30 tampered bundles across 6 attack vectors, < 15ms/doc, $0).
  4. Optional --priced live end-to-end subset (n=9 60-100pp docs via coverage="full", reconcile=True <= $0.015/doc).

Usage:
  python3 -u evals/eval_leg18.py
  python3 -u evals/eval_leg18.py --priced --max-budget-usd 0.25
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from qleric import costs, export_proof, query, verify_proof  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.verify import ABSTAIN_CERTIFIED, NEEDS_REVIEW, VERIFIED  # noqa: E402


_FILLER_POOL = [
    "All routine administrative records and ledgers shall be retained at headquarters for ordinary accounting audit cycles.",
    "Standard equipment maintenance reports are compiled on Tuesday using approved facility templates.",
    "Periodic quality assurance checks verify calibration logs across laboratory facilities without exception.",
    "Internal correspondence referencing office supplies does not alter substantive obligations set forth elsewhere.",
    "Shipping manifests and warehouse dock schedules remain subject to ordinary logistics coordinator review.",
]


def _filler_pages(total_pages: int, *, occupied: dict[int, str], seed: int) -> list[Page]:
    rng = random.Random(seed)
    pages: list[Page] = []
    for pno in range(1, total_pages + 1):
        if pno in occupied:
            pages.append(Page(number=pno, text=occupied[pno]))
            continue
        sec_num = f"{pno}.{rng.randint(1, 5)}"
        body = " ".join(rng.choice(_FILLER_POOL) for _ in range(8))
        pages.append(Page(number=pno, text=f"Section {sec_num} Administrative Procedures.\n{body}\n"))
    return pages


def _build_override_conflict_cases() -> list[dict]:
    cases: list[dict] = []

    # 20 buried override docs (40-100pp): 12 active notwithstanding, 4 deferral, 4 global override
    money_field = {
        "name": "cap_limit",
        "strategy": "local",
        "hint": "aggregate liability cap dollar figure",
        "anchors": ["aggregate liability cap", "liability cap is"],
        "value_first": True,
        "couple": ["liability cap"],
        "normalize": r"(\$[\d,]+(?:\s+million)?)",
    }
    dur_field = {
        "name": "notice_days",
        "strategy": "local",
        "hint": "notice window in days",
        "anchors": ["gives notice", "notice window"],
        "value_first": True,
        "couple": ["notice"],
        "normalize": r"(\b\d+\s+days\b)",
    }
    pct_field = {
        "name": "fee_rate",
        "strategy": "local",
        "hint": "service holdback percentage",
        "anchors": ["holdback rate", "service holdback"],
        "value_first": True,
        "couple": ["holdback"],
        "normalize": r"(\d+(?:\.\d+)?\s*(?:%|percent))",
    }
    date_field = {
        "name": "close_date",
        "strategy": "local",
        "hint": "closing cutoff date",
        "anchors": ["closing date", "cutoff date"],
        "value_first": True,
        "couple": ["closing date"],
        "normalize": r"(?:closing|cutoff) date is\s*([A-Za-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})",
    }
    clause_field = {
        "name": "sharing_rule",
        "strategy": "local",
        "section": True,
        "threshold": 0.35,
        "hint": "data sharing permission rule",
        "anchors": ["recipient disclose third parties confidential records", "data sharing"],
    }

    for i in range(20):
        n_pages = 40 + (i * 3) % 61  # 40..100pp
        p_base = 2 + (i % 4)
        p_ov = n_pages - 2 - (i % 5)
        ov_kind = i % 4
        if ov_kind == 0:
            # Active notwithstanding on money
            f = money_field
            base_v, ov_v = f"${(i + 1) * 100},000", f"${(i + 4) * 500},000"
            occ = {
                p_base: f"Section {p_base}.1 General Cap.\nExcept as adjusted elsewhere, aggregate liability cap is {base_v}.\n",
                p_ov: f"Section {p_ov}.4 Special Rider.\nNotwithstanding Section {p_base}.1, aggregate liability cap is {ov_v}.\n",
            }
        elif ov_kind == 1:
            # Deferral "Subject to Schedule B"
            f = dur_field
            base_v, ov_v = "30 days", f"{60 + i * 5} days"
            occ = {
                p_base: f"Section {p_base}.2 Standard Timing.\nSubject to Schedule B, each unit gives notice at least {base_v} prior.\n",
                p_ov: f"Schedule B Special Timing.\nFor covered accounts, each unit gives notice at least {ov_v} prior.\n",
            }
        elif ov_kind == 2:
            # Global override on percentage
            f = pct_field
            base_v, ov_v = f"{5 + i % 4}%", f"{12 + i % 6}%"
            occ = {
                p_base: f"Section {p_base}.3 Base Holdback.\nStandard service holdback rate is {base_v}.\n",
                p_ov: f"Section {p_ov}.9 Precedence Rider.\nNotwithstanding anything else to the contrary herein, service holdback rate is {ov_v}.\n",
            }
        else:
            # Active supersede on date
            f = date_field
            base_v, ov_v = "January 15, 2026", "September 30, 2026"
            occ = {
                p_base: f"Section {p_base}.1 Timeline.\nDefault closing date is {base_v}.\n",
                p_ov: f"Section {p_ov}.2 Superseding Rider.\nNotwithstanding Section {p_base}.1, final closing date is {ov_v}.\n",
            }
        doc = Document(format="TXT", pages=_filler_pages(n_pages, occupied=occ, seed=100 + i))
        cases.append({
            "kind": "override",
            "doc": doc,
            "field": f,
            "expected": ov_v,
            "stale": base_v,
            "pages": n_pages,
        })

    # 15 co-equal conflicts (40-100pp): conflicting claims, zero override cues
    for i in range(15):
        n_pages = 42 + (i * 4) % 59
        p_a = 3 + (i % 5)
        p_b = n_pages - 3 - (i % 4)
        c_kind = i % 5
        if c_kind == 0:
            f = money_field
            occ = {
                p_a: f"Section {p_a}.1 Main Limit.\nThe aggregate liability cap is $400,000.\n",
                p_b: f"Section {p_b}.2 Exhibit Summary.\nThe aggregate liability cap is $950,000.\n",
            }
        elif c_kind == 1:
            f = dur_field
            occ = {
                p_a: f"Section {p_a}.1 Primary Window.\nA party gives notice at least 30 days ahead.\n",
                p_b: f"Section {p_b}.3 Secondary Annex.\nA party gives notice at least 90 days ahead.\n",
            }
        elif c_kind == 2:
            f = pct_field
            occ = {
                p_a: f"Section {p_a}.2 Primary Rate.\nThe service holdback rate is 6%.\n",
                p_b: f"Section {p_b}.5 Fee Exhibit.\nThe service holdback rate is 14%.\n",
            }
        elif c_kind == 3:
            f = date_field
            occ = {
                p_a: f"Section {p_a}.1 Timeline.\nThe closing date is March 1, 2026.\n",
                p_b: f"Section {p_b}.4 Addendum Notes.\nThe closing date is August 15, 2026.\n",
            }
        else:
            f = clause_field
            occ = {
                p_a: f"Section {p_a}.1 Data Sharing Rule.\nRecipient shall not disclose confidential records to third parties.\n",
                p_b: f"Section {p_b}.2 Data Sharing Exception.\nRecipient is permitted to disclose confidential records to third parties.\n",
            }
        doc = Document(format="TXT", pages=_filler_pages(n_pages, occupied=occ, seed=300 + i))
        cases.append({
            "kind": "conflict",
            "doc": doc,
            "field": f,
            "expected": None,
            "pages": n_pages,
        })

    # 15 consistent multi-mention controls (40-100pp)
    for i in range(15):
        n_pages = 44 + (i * 3) % 57
        p_a = 2 + (i % 4)
        p_b = n_pages - 2 - (i % 3)
        k = i % 4
        if k == 0:
            f = money_field
            occ = {
                p_a: f"Section {p_a}.1 Limit.\nThe aggregate liability cap is $1,000,000.\n",
                p_b: f"Section {p_b}.2 Summary.\nThe aggregate liability cap is $1 million.\n",
            }
        elif k == 1:
            f = pct_field
            occ = {
                p_a: f"Section {p_a}.1 Rate.\nThe service holdback rate is 8%.\n",
                p_b: f"Section {p_b}.3 Schedule.\nThe service holdback rate is 8 percent.\n",
            }
        elif k == 2:
            f = date_field
            occ = {
                p_a: f"Section {p_a}.1 Date.\nThe closing date is January 15, 2026.\n",
                p_b: f"Section {p_b}.3 Recap.\nThe closing date is 2026-01-15.\n",
            }
        else:
            f = dur_field
            occ = {
                p_a: f"Section {p_a}.1 Timing.\nA party gives notice at least 45 days prior.\n",
                p_b: f"Section {p_b}.2 Recap.\nA party gives notice at least 45 days prior.\n",
            }
        doc = Document(format="TXT", pages=_filler_pages(n_pages, occupied=occ, seed=500 + i))
        cases.append({
            "kind": "consistent",
            "doc": doc,
            "field": f,
            "expected": "any",
            "pages": n_pages,
        })

    return cases


def _eval_conflict_and_override() -> dict:
    cases = _build_override_conflict_cases()
    ov_total = ov_hit = stale_shipped = 0
    cf_total = cf_caught = 0
    ctrl_total = ctrl_false_review = 0
    fg = 0
    false_verified = 0

    for c in cases:
        res = query(c["doc"], [c["field"]], deep=False, coverage="full", reconcile=True)
        fname = c["field"]["name"]
        fc = res["fields"][fname]
        if not _check_exact_grounded(fc, c["doc"]):
            fg += 1

        # False certificate check
        if fc["decision"] == VERIFIED and c["kind"] == "conflict":
            false_verified += 1
        if fc["decision"] == ABSTAIN_CERTIFIED:
            # Offline scan never ran full semantic read -> ABSTAIN_CERTIFIED must stay 0
            false_verified += 1

        if c["kind"] == "override":
            ov_total += 1
            if fc.get("grounded") and fc.get("value") == c["expected"] and fc["decision"] == VERIFIED:
                ov_hit += 1
            elif fc.get("value") == c["stale"]:
                stale_shipped += 1
        elif c["kind"] == "conflict":
            cf_total += 1
            if (not fc.get("grounded")) and fc.get("value") is None and fc.get("conflict") and fc["decision"] == NEEDS_REVIEW:
                # Verify alternatives cite both pages cleanly
                if len(fc.get("alternatives") or []) >= 2:
                    cf_caught += 1
        else:
            ctrl_total += 1
            if fc["decision"] == NEEDS_REVIEW:
                ctrl_false_review += 1

    return {
        "n_docs": len(cases),
        "override_hit": ov_hit,
        "override_total": ov_total,
        "override_rate": round(ov_hit / max(ov_total, 1), 4),
        "stale_shipped": stale_shipped,
        "conflict_caught": cf_caught,
        "conflict_total": cf_total,
        "conflict_rate": round(cf_caught / max(cf_total, 1), 4),
        "false_needs_review": ctrl_false_review,
        "ctrl_total": ctrl_total,
        "false_needs_review_rate": round(ctrl_false_review / max(ctrl_total, 1), 4),
        "fg": fg,
        "false_verified_or_abstain": false_verified,
    }


def _eval_invariant_suite() -> dict:
    fields = [
        {"name": "start_date", "strategy": "local", "hint": "start date", "anchors": ["Start Date"], "match_first": True, "normalize": r"Start Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
        {"name": "end_date", "strategy": "local", "hint": "end date", "anchors": ["End Date"], "match_first": True, "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
        {"name": "part_a", "strategy": "local", "hint": "part a", "anchors": ["Part A"], "match_first": True, "normalize": r"Part A:\s*(\$[\d,]+)"},
        {"name": "part_b", "strategy": "local", "hint": "part b", "anchors": ["Part B"], "match_first": True, "normalize": r"Part B:\s*(\$[\d,]+)"},
        {"name": "grand_total", "strategy": "local", "hint": "grand total", "anchors": ["Grand Total"], "match_first": True, "normalize": r"Grand Total:\s*(\$[\d,]+)"},
        {"name": "cap_pct", "strategy": "local", "hint": "cap percentage", "anchors": ["Cap Rate"], "match_first": True, "normalize": r"Cap Rate:\s*(\d+%)"},
    ]
    invs = [
        ("le", "start_date", "end_date"),
        ("sum_eq", ["part_a", "part_b"], "grand_total"),
        ("ratio_bound", "part_a", "grand_total", 0.0, 0.8),
        ("numeric_bound", "cap_pct", 0.0, 100.0),
    ]

    det_ok = det_total = 0
    fp = ctrl_total = fg = false_verified = 0

    for i in range(40):
        is_bad = i < 20
        v_type = i % 4
        s_date, e_date = "January 10, 2026", "December 20, 2026"
        pa, pb, tot, cap = 400, 600, 1000, 50
        if is_bad:
            if v_type == 0:
                s_date, e_date = "December 20, 2026", "January 10, 2026"
            elif v_type == 1:
                tot = 1250
            elif v_type == 2:
                pa, pb, tot = 900, 100, 1000
            else:
                cap = 120
        txt = (
            f"Start Date: {s_date}\n"
            f"End Date: {e_date}\n"
            f"Part A: ${pa}\n"
            f"Part B: ${pb}\n"
            f"Grand Total: ${tot}\n"
            f"Cap Rate: {cap}%\n"
        )
        doc = Document(format="TXT", pages=[Page(number=1, text=txt)])
        res = query(doc, fields, deep=False, coverage="full", invariants=invs)
        for fc in res["fields"].values():
            if not _check_exact_grounded(fc, doc):
                fg += 1
        if is_bad:
            det_total += 1
            if res["meta"]["decision"] == VERIFIED:
                false_verified += 1
            if res["meta"]["decision"] == NEEDS_REVIEW and res["meta"].get("invariant_violations"):
                det_ok += 1
        else:
            ctrl_total += 1
            if res["meta"]["decision"] != VERIFIED:
                fp += 1

    return {
        "n_docs": 40,
        "violation_detected": det_ok,
        "violation_total": det_total,
        "detection_rate": round(det_ok / max(det_total, 1), 4),
        "false_positives": fp,
        "ctrl_total": ctrl_total,
        "fg": fg,
        "false_verified": false_verified,
    }


def _eval_proof_replay_and_tamper() -> dict:
    fields = [
        {"name": "annual_fee", "strategy": "local", "hint": "annual fee", "anchors": ["Annual Fee"], "match_first": True, "normalize": r"Annual Fee:\s*(\$[\d,]+)"},
        {"name": "start_date", "strategy": "local", "hint": "start date", "anchors": ["Start Date"], "match_first": True, "normalize": r"Start Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
        {"name": "end_date", "strategy": "local", "hint": "end date", "anchors": ["End Date"], "match_first": True, "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
    ]
    invs = [("le", "start_date", "end_date"), ("numeric_bound", "annual_fee", 100.0, 50000.0)]

    clean_ok = 0
    tamper_caught = 0
    latencies_ms: list[float] = []

    for i in range(30):
        n_pages = 40 + (i * 2)  # up to 98pp
        occ = {
            1: "Section 1.1 Pricing Schedule.\nAnnual Fee: $1,500\nStart Date: February 1, 2026\n",
            n_pages: "Section 99.1 Maturity.\nEnd Date: November 30, 2026\n",
        }
        doc = Document(format="TXT", pages=_filler_pages(n_pages, occupied=occ, seed=800 + i))
        res = query(doc, fields, deep=False, coverage="full", invariants=invs)
        bundle = json.loads(json.dumps(export_proof(res, doc, invariants=invs)))
        v = verify_proof(bundle, doc)
        latencies_ms.append(v["wall_ms"])
        if v["ok"]:
            clean_ok += 1

        # Seeded attack across 6 attack classes
        attack = i % 6
        tb = copy.deepcopy(bundle)
        tdoc = doc
        if attack == 0:
            tb["fields"]["annual_fee"]["value"] = "$9,999"
        elif attack == 1:
            tb["fields"]["annual_fee"]["verbatim"] = "Annual Fee: $9,999"
        elif attack == 2:
            tb["fields"]["annual_fee"]["page_number"] = 2
        elif attack == 3:
            tdoc = Document(format="TXT", pages=doc.pages[:-1])
        elif attack == 4:
            tb["coverage"]["mode"] = "fast"
            tb["fields"]["absent_x"] = {
                "value": None, "grounded": False,
                "decision": ABSTAIN_CERTIFIED, "abstain_kind": "CERTIFIED_ABSENT",
            }
        else:
            tb["coverage"]["budget_exceeded"] = True
        if not verify_proof(tb, tdoc)["ok"]:
            tamper_caught += 1

    return {
        "n_clean": 30,
        "clean_pass": clean_ok,
        "clean_rate": round(clean_ok / 30.0, 4),
        "n_tampered": 30,
        "tamper_caught": tamper_caught,
        "tamper_rate": round(tamper_caught / 30.0, 4),
        "mean_ms": round(statistics.mean(latencies_ms), 2),
        "max_ms": round(max(latencies_ms), 2),
    }


def _eval_priced_live(max_budget: float) -> dict:
    _load_dotenv()
    llm_cap = {
        "name": "cap_limit",
        "strategy": "llm",
        "hint": "aggregate dollar liability cap and any section that overrides or modifies it",
        "retrieve": ["liability cap", "aggregate", "notwithstanding"],
    }
    cases = []
    # 3 buried overrides, 3 co-equal conflicts, 3 consistent controls on 65pp docs
    for i in range(3):
        occ = {
            2: f"Section 2.1 General Cap.\nThe aggregate liability cap is ${(i + 1) * 100},000.\n",
            58: f"Section 58.2 Precedence Rider.\nNotwithstanding Section 2.1, the aggregate liability cap is ${(i + 3) * 500},000.\n",
        }
        cases.append(("override", Document(format="TXT", pages=_filler_pages(65, occupied=occ, seed=910 + i)), f"${(i + 3) * 500},000"))
    for i in range(3):
        occ = {
            3: f"Section 3.1 Terms.\nThe aggregate liability cap is $250,000.\n",
            54: f"Section 54.1 Summary.\nThe aggregate liability cap is $750,000.\n",
        }
        cases.append(("conflict", Document(format="TXT", pages=_filler_pages(65, occupied=occ, seed=940 + i)), None))
    for i in range(3):
        occ = {
            4: "Section 4.1 Cap.\nThe aggregate liability cap is $1,000,000.\n",
            55: "Section 55.1 Schedule.\nThe aggregate liability cap is $1 million.\n",
        }
        cases.append(("consistent", Document(format="TXT", pages=_filler_pages(65, occupied=occ, seed=970 + i)), "consistent"))

    prev_len = len(costs.LEDGER)
    ov_ok = cf_ok = ctrl_fp = proof_ok = fg = false_cert = 0
    total_cost = 0.0
    ran = 0
    try:
        for kind, doc, expected in cases:
            if total_cost >= max_budget:
                break
            ran += 1
            with costs.track_costs() as tr:
                res = query(doc, [llm_cap], deep=True, coverage="full", reconcile=True, max_cost_usd=0.03)
            doc_cost = tr.cost_usd
            total_cost += doc_cost
            fc = res["fields"]["cap_limit"]
            if not _check_exact_grounded(fc, doc):
                fg += 1
            bundle = export_proof(res, doc)
            if verify_proof(bundle, doc)["ok"]:
                proof_ok += 1
            if fc["decision"] == VERIFIED and kind == "conflict":
                false_cert += 1
            if kind == "override" and fc.get("grounded") and fc.get("value") == expected and fc["decision"] == VERIFIED:
                ov_ok += 1
            elif kind == "conflict" and (not fc.get("grounded")) and fc.get("conflict") and fc["decision"] == NEEDS_REVIEW:
                cf_ok += 1
            elif kind == "consistent" and fc["decision"] == NEEDS_REVIEW:
                ctrl_fp += 1
    finally:
        with costs._LOCK:
            del costs.LEDGER[prev_len:]

    return {
        "ran": ran,
        "override_ok": ov_ok,
        "conflict_ok": cf_ok,
        "ctrl_false_review": ctrl_fp,
        "proof_ok": proof_ok,
        "fg": fg,
        "false_verified_or_abstain": false_cert,
        "cost_per_doc": round(total_cost / max(ran, 1), 6),
        "total_cost": round(total_cost, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true", help="Run live OpenAI coverage='full' reconcile subset")
    ap.add_argument("--max-budget-usd", type=float, default=0.25)
    args = ap.parse_args()

    s1 = _eval_conflict_and_override()
    print(f"CONFLICT_AND_OVERRIDE_100PP: {json.dumps(s1)}")

    s2 = _eval_invariant_suite()
    print(f"INVARIANT_SUITE: {json.dumps(s2)}")

    s3 = _eval_proof_replay_and_tamper()
    print(f"PROOF_REPLAY_AND_TAMPER: {json.dumps(s3)}")

    ok = (s1["override_hit"] == s1["override_total"] == 20
          and s1["conflict_caught"] == s1["conflict_total"] == 15
          and s1["false_needs_review"] == 0 and s1["fg"] == 0
          and s1["false_verified_or_abstain"] == 0
          and s2["violation_detected"] == s2["violation_total"] == 20
          and s2["false_positives"] == 0 and s2["fg"] == 0 and s2["false_verified"] == 0
          and s3["clean_pass"] == s3["n_clean"] == 30
          and s3["tamper_caught"] == s3["n_tampered"] == 30
          and s3["mean_ms"] < 1.0 and s3["max_ms"] < 15.0)
    if args.priced:
        s4 = _eval_priced_live(args.max_budget_usd)
        print(f"PRICED_LIVE_RECONCILE: {json.dumps(s4)}")
        ok = (ok and s4["ran"] > 0 and s4["fg"] == 0 and s4["false_verified_or_abstain"] == 0
              and s4["ctrl_false_review"] == 0 and s4["cost_per_doc"] <= 0.015)
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
