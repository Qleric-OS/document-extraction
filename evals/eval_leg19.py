"""Leg 19 evaluation harness (`STATELESS_SCHEMA_SUITE`):
  1. 4 brand-new unseen domains x 15 docs = 60 docs defined purely as external JSON schemas
     (0 Python edits, 0 pack imports): commercial_lease, insurance_policy, clinical_protocol, bank_statement.
  2. Invoice pure-JSON parity check vs qleric.packs.INVOICE_FIELDS local fields ($0).
  3. Optional --priced live coverage='full' + reconcile=True subset across all 4 unseen domains
     (with open-vocabulary clause fields <= $0.015/100pp).

Usage:
  python3 -u evals/eval_leg19.py
  python3 -u evals/eval_leg19.py --priced --max-budget-usd 0.20
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from qleric import costs, export_proof, load_schema, parse, query, query_schema, verify_proof  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.normalize.canonical import _canon_scalar  # noqa: E402
from qleric.packs import INVOICE_FIELDS  # noqa: E402
from qleric.verify import ABSTAIN_CERTIFIED, NEEDS_REVIEW, VERIFIED  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

_FILLER = [
    "Routine administrative ledger entries remain archived under standard quarterly schedules.",
    "Operational inspection records are maintained cleanly at the primary facility office.",
    "Standard communications and notices shall be delivered in writing during regular business hours.",
]


def _make_pages(occ: dict[int, str], total: int, seed: int) -> list[Page]:
    rng = random.Random(seed)
    out = []
    for pno in range(1, total + 1):
        if pno in occ:
            out.append(Page(number=pno, text=occ[pno]))
        else:
            txt = f"Section {pno}.1 Operations.\n" + " ".join(rng.choice(_FILLER) for _ in range(6)) + "\n"
            out.append(Page(number=pno, text=txt))
    return out


# Pure JSON schemas for 4 unseen domains (ZERO Python pack code)
LEASE_SCHEMA_JSON = json.dumps({
    "schema_version": "1.0",
    "domain_id": "commercial_lease.v1",
    "policy": {"coverage": "full", "reconcile": True, "deep": False},
    "fields": [
        {"name": "lease_id", "type": "id", "anchors": ["Lease ID"], "normalize": r"Lease ID:\s*([A-Z0-9\-]+)", "match_first": True},
        {"name": "commencement_date", "type": "date", "anchors": ["Commencement Date"], "normalize": r"Commencement Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
        {"name": "maturity_date", "type": "date", "anchors": ["Maturity Date"], "normalize": r"Maturity Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
        {"name": "base_rent", "type": "money", "anchors": ["Base Rent"], "normalize": r"Base Rent:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "cam_charge", "type": "money", "anchors": ["CAM Charge"], "normalize": r"CAM Charge:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "total_monthly", "type": "money", "anchors": ["Total Monthly"], "normalize": r"Total Monthly:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "building_class", "type": "enum", "values": ["Class A", "Class B", "Class C"], "anchors": ["Building Class"], "normalize": r"Building Class:\s*(Class [A-C])", "match_first": True},
    ],
    "invariants": [
        ["le", "commencement_date", "maturity_date"],
        ["sum_eq", ["base_rent", "cam_charge"], "total_monthly"],
        ["ratio_bound", "cam_charge", "total_monthly", 0.0, 0.5],
    ],
})

INSURANCE_SCHEMA_JSON = json.dumps({
    "schema_version": "1.0",
    "domain_id": "insurance_declarations.v1",
    "policy": {"coverage": "full", "reconcile": True, "deep": False},
    "fields": [
        {"name": "policy_id", "type": "id", "anchors": ["Policy Number"], "normalize": r"Policy Number:\s*([A-Z0-9\-]+)", "match_first": True},
        {"name": "issue_date", "type": "date", "anchors": ["Issue Date"], "normalize": r"Issue Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
        {"name": "end_date", "type": "date", "anchors": ["End Date"], "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
        {"name": "deductible", "type": "money", "anchors": ["Deductible"], "normalize": r"Deductible:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "coverage_limit", "type": "money", "anchors": ["Coverage Limit"], "normalize": r"Coverage Limit:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "annual_premium", "type": "money", "anchors": ["Annual Premium"], "normalize": r"Annual Premium:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "policy_tier", "type": "enum", "values": ["Standard", "Preferred", "Umbrella"], "anchors": ["Policy Tier"], "normalize": r"Policy Tier:\s*(Standard|Preferred|Umbrella)", "match_first": True},
    ],
    "invariants": [
        ["le", "issue_date", "end_date"],
        ["le", "deductible", "coverage_limit"],
        ["numeric_bound", "annual_premium", 100.0, 500000.0],
    ],
})

CLINICAL_SCHEMA_JSON = json.dumps({
    "schema_version": "1.0",
    "domain_id": "clinical_protocol.v1",
    "policy": {"coverage": "full", "reconcile": False, "deep": False},
    "fields": [
        {"name": "protocol_id", "type": "id", "anchors": ["Protocol ID"], "normalize": r"Protocol ID:\s*([A-Z0-9\-]+)", "match_first": True},
        {"name": "trial_phase", "type": "enum", "values": ["Phase I", "Phase II", "Phase III"], "anchors": ["Trial Phase"], "normalize": r"Trial Phase:\s*(Phase (?:III|II|I))", "match_first": True},
        {"name": "min_age", "type": "number", "anchors": ["Minimum Age"], "normalize": r"Minimum Age:\s*(\d+)", "match_first": True},
        {"name": "max_age", "type": "number", "anchors": ["Maximum Age"], "normalize": r"Maximum Age:\s*(\d+)", "match_first": True},
        {"name": "site_grant", "type": "money", "anchors": ["Site Grant"], "normalize": r"Site Grant:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "study_duration", "type": "dur", "anchors": ["Study Duration"], "normalize": r"Study Duration:\s*(\d+\s+(?:days|weeks|months|years))", "match_first": True},
    ],
    "invariants": [
        ["le", "min_age", "max_age"],
        ["numeric_bound", "site_grant", 1000.0, 5000000.0],
    ],
})

BANK_SCHEMA_JSON = json.dumps({
    "schema_version": "1.0",
    "domain_id": "bank_statement.v1",
    "policy": {"coverage": "full", "reconcile": False, "deep": False},
    "fields": [
        {"name": "account_id", "type": "id", "anchors": ["Account ID"], "normalize": r"Account ID:\s*([A-Z0-9\-]+)", "match_first": True},
        {"name": "period_start", "type": "date", "anchors": ["Period Start"], "normalize": r"Period Start:\s*(\d{4}-\d{2}-\d{2})", "match_first": True},
        {"name": "period_end", "type": "date", "anchors": ["Period End"], "normalize": r"Period End:\s*(\d{4}-\d{2}-\d{2})", "match_first": True},
        {"name": "opening_balance", "type": "money", "anchors": ["Opening Balance"], "normalize": r"Opening Balance:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "net_change", "type": "money", "anchors": ["Net Change"], "normalize": r"Net Change:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
        {"name": "closing_balance", "type": "money", "anchors": ["Closing Balance"], "normalize": r"Closing Balance:\s*(\$[\d,]+(?:\.\d{2})?)", "match_first": True},
    ],
    "invariants": [
        ["le", "period_start", "period_end"],
        ["sum_eq", ["opening_balance", "net_change"], "closing_balance"],
    ],
})


def _build_domain_cases() -> list[dict]:
    cases: list[dict] = []

    # 1. Lease (15 docs: 10 clean incl. 3 buried overrides, 5 invariant violations)
    for i in range(15):
        bad = i >= 10
        s_dt, e_dt = ("December 1, 2028", "January 1, 2026") if (bad and i == 10) else ("January 1, 2026", "December 31, 2029")
        base, cam, tot = (4000, 4500, 8500) if (bad and i == 11) else ((4000, 1000, 6000) if (bad and i >= 12) else (4000 + i * 100, 500, 4500 + i * 100))
        occ = {
            1: (
                f"Section 1.1 Abstract.\n"
                f"Lease ID: LS-{1000 + i}\n"
                f"Commencement Date: {s_dt}\n"
                f"Maturity Date: {e_dt}\n"
                f"Base Rent: ${base:,}\n"
                f"CAM Charge: ${cam:,}\n"
                f"Total Monthly: ${tot:,}\n"
                f"Building Class: Class {'ABC'[i % 3]}\n"
            )
        }
        exp = {
            "lease_id": f"LS-{1000 + i}",
            "commencement_date": s_dt,
            "maturity_date": e_dt,
            "base_rent": f"${base:,}",
            "cam_charge": f"${cam:,}",
            "total_monthly": f"${tot:,}",
            "building_class": f"Class {'ABC'[i % 3]}",
        }
        if not bad and i < 3:
            # Buried Section 8.2 overrides base_rent + total_monthly stays consistent in Section 8.2
            new_base = base + 500
            new_tot = new_base + cam
            occ[1] = (
                f"Section 1.1 Abstract.\n"
                f"Lease ID: LS-{1000 + i}\n"
                f"Commencement Date: {s_dt}\n"
                f"Maturity Date: {e_dt}\n"
                f"CAM Charge: ${cam:,}\n"
                f"Building Class: Class {'ABC'[i % 3]}\n"
                f"Base Rent: ${base:,}\n"
                f"Total Monthly: ${tot:,}\n"
            )
            occ[9] = (
                f"Section 8.2 Rent Rider.\n"
                f"Notwithstanding Section 1.1, Base Rent: ${new_base:,}\n"
                f"Notwithstanding Section 1.1, Total Monthly: ${new_tot:,}\n"
            )
            exp["base_rent"] = f"${new_base:,}"
            exp["total_monthly"] = f"${new_tot:,}"
        doc = Document(format="TXT", pages=_make_pages(occ, 10 if i < 3 else 4, 100 + i))
        cases.append({"domain": "commercial_lease", "schema_raw": LEASE_SCHEMA_JSON, "doc": doc, "expected": exp, "expect_inv_fail": bad})

    # 2. Insurance (15 docs: 10 clean, 5 invariant violations)
    for i in range(15):
        bad = i >= 10
        ded = 150000 if (bad and i % 2 == 0) else 2500
        lim = 100000 if bad else 500000
        prem = 600000 if (bad and i % 2 == 1) else 4200 + i * 100
        occ = {
            1: (
                f"Section 1.1 Declarations.\n"
                f"Policy Number: POL-{2000 + i}\n"
                f"Issue Date: February 1, 2026\n"
                f"End Date: February 1, 2027\n"
                f"Deductible: ${ded:,}\n"
                f"Coverage Limit: ${lim:,}\n"
                f"Annual Premium: ${prem:,}\n"
                f"Policy Tier: {['Standard', 'Preferred', 'Umbrella'][i % 3]}\n"
            )
        }
        exp = {
            "policy_id": f"POL-{2000 + i}",
            "issue_date": "February 1, 2026",
            "end_date": "February 1, 2027",
            "deductible": f"${ded:,}",
            "coverage_limit": f"${lim:,}",
            "annual_premium": f"${prem:,}",
            "policy_tier": ["Standard", "Preferred", "Umbrella"][i % 3],
        }
        cases.append({"domain": "insurance_policy", "schema_raw": INSURANCE_SCHEMA_JSON, "doc": Document(format="TXT", pages=_make_pages(occ, 4, 200 + i)), "expected": exp, "expect_inv_fail": bad})

    # 3. Clinical Protocol (15 docs: 10 clean, 5 invariant violations)
    for i in range(15):
        bad = i >= 10
        min_a, max_a = (70, 50) if (bad and i % 2 == 0) else (18, 65)
        grant = 250 if (bad and i % 2 == 1) else 250000 + i * 5000
        occ = {
            1: (
                f"Section 1.1 Study Synopsis.\n"
                f"Protocol ID: PRO-{3000 + i}\n"
                f"Trial Phase: {['Phase I', 'Phase II', 'Phase III'][i % 3]}\n"
                f"Minimum Age: {min_a}\n"
                f"Maximum Age: {max_a}\n"
                f"Site Grant: ${grant:,}\n"
                f"Study Duration: {12 + i} months\n"
            )
        }
        exp = {
            "protocol_id": f"PRO-{3000 + i}",
            "trial_phase": ["Phase I", "Phase II", "Phase III"][i % 3],
            "min_age": str(min_a),
            "max_age": str(max_a),
            "site_grant": f"${grant:,}",
            "study_duration": f"{12 + i} months",
        }
        cases.append({"domain": "clinical_protocol", "schema_raw": CLINICAL_SCHEMA_JSON, "doc": Document(format="TXT", pages=_make_pages(occ, 4, 300 + i)), "expected": exp, "expect_inv_fail": bad})

    # 4. Bank Statement (15 docs: 10 clean, 5 invariant violations)
    for i in range(15):
        bad = i >= 10
        ps, pe = ("2026-04-01", "2026-03-01") if (bad and i == 10) else ("2026-03-01", "2026-03-31")
        ob, nc = 10000 + i * 250, 2500
        cb = ob + nc + (999 if (bad and i > 10) else 0)
        occ = {
            1: (
                f"Section 1.1 Account Summary.\n"
                f"Account ID: ACCT-{4000 + i}\n"
                f"Period Start: {ps}\n"
                f"Period End: {pe}\n"
                f"Opening Balance: ${ob:,}.00\n"
                f"Net Change: ${nc:,}.00\n"
                f"Closing Balance: ${cb:,}.00\n"
            )
        }
        exp = {
            "account_id": f"ACCT-{4000 + i}",
            "period_start": ps,
            "period_end": pe,
            "opening_balance": f"${ob:,}.00",
            "net_change": f"${nc:,}.00",
            "closing_balance": f"${cb:,}.00",
        }
        cases.append({"domain": "bank_statement", "schema_raw": BANK_SCHEMA_JSON, "doc": Document(format="TXT", pages=_make_pages(occ, 4, 400 + i)), "expected": exp, "expect_inv_fail": bad})

    return cases


def _eval_unseen_domains() -> tuple[bool, dict]:
    cases = _build_domain_cases()
    tp = fp = fn = fg = false_cert = inv_hit = inv_tot = ctrl_fp = 0
    proof_ok = tamper_caught = 0
    latencies: list[float] = []
    by_domain: dict[str, dict[str, int]] = {}

    for idx, c in enumerate(cases):
        dom = c["domain"]
        dstats = by_domain.setdefault(dom, {"tp": 0, "tot": 0, "fg": 0})
        compiled = load_schema(c["schema_raw"])
        res = query_schema(c["doc"], compiled)

        for fc in res["fields"].values():
            if not _check_exact_grounded(fc, c["doc"]):
                fg += 1
                dstats["fg"] += 1

        if res["meta"]["decision"] == ABSTAIN_CERTIFIED:
            false_cert += 1
        if c["expect_inv_fail"]:
            inv_tot += 1
            if res["meta"]["decision"] == VERIFIED:
                false_cert += 1
            if res["meta"]["decision"] == NEEDS_REVIEW and res["meta"].get("invariant_violations"):
                inv_hit += 1
        else:
            if res["meta"]["decision"] != VERIFIED:
                ctrl_fp += 1

        for fn_k, exp_v in c["expected"].items():
            dstats["tot"] += 1
            got = res["fields"].get(fn_k, {})
            if got.get("grounded") and got.get("value") is not None:
                if _canon_scalar(str(got["value"])) == _canon_scalar(str(exp_v)):
                    tp += 1
                    dstats["tp"] += 1
                else:
                    fp += 1
            else:
                fn += 1

        bundle = json.loads(json.dumps(export_proof(res, c["doc"], invariants=compiled.invariants)))
        vr = verify_proof(bundle, c["doc"])
        latencies.append(vr["wall_ms"])
        if vr["ok"]:
            proof_ok += 1

        tb = copy.deepcopy(bundle)
        first_fn = next(iter(c["expected"]))
        if idx % 2 == 0:
            tb["fields"][first_fn]["value"] = "TAMPERED_VAL"
        else:
            tb["coverage"]["budget_exceeded"] = True
            tb["decision"] = VERIFIED
        if not verify_proof(tb, c["doc"])["ok"]:
            tamper_caught += 1

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    dom_summary = {d: round(s["tp"] / max(s["tot"], 1), 4) for d, s in by_domain.items()}
    summary = {
        "docs": len(cases),
        "domains": 4,
        "micro_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "domain_acc": dom_summary,
        "inv_caught": f"{inv_hit}/{inv_tot}",
        "ctrl_fp": ctrl_fp,
        "fg": fg,
        "false_cert": false_cert,
        "proof_clean": f"{proof_ok}/{len(cases)}",
        "proof_tamper": f"{tamper_caught}/{len(cases)}",
        "proof_mean_ms": round(statistics.mean(latencies), 3),
        "cost_usd": 0.0,
    }
    ok = (
        f1 >= 0.90
        and inv_hit == inv_tot
        and ctrl_fp == 0
        and fg == 0
        and false_cert == 0
        and proof_ok == len(cases)
        and tamper_caught == len(cases)
    )
    return ok, summary


def _eval_invoice_json_parity() -> tuple[bool, dict]:
    """Express INVOICE_FIELDS local fields purely as JSON SchemaSpec v1 and verify parity."""
    from evals.eval import match as eval_match

    corpus_dir = ROOT / "samples" / "corpus"
    corpus_path = corpus_dir / "corpus.jsonl"
    rows = [json.loads(ln) for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    inv_rows = [r for r in rows if r.get("pack") == "invoice"]
    local_names = ("invoice_number", "invoice_date", "due_date", "total_amount", "tax_amount")
    pack_local = [f for f in INVOICE_FIELDS if f["name"] in local_names]

    inv_schema = {
        "schema_version": "1.0",
        "domain_id": "invoice_local_parity.v1",
        "policy": {"coverage": "fast", "deep": False},
        "fields": [
            {"name": "invoice_number", "type": "id", "hint": "invoice or reference number",
             "anchors": ["invoice number", "invoice no", "invoice #", "inv", "reference", "ref no", "bill no", "order no"]},
            {"name": "invoice_date", "type": "date", "hint": "date of issue",
             "anchors": ["invoice date", "date of issue", "dated", "issued"],
             "normalize": r"([0-9]{1,2}[/\-.][0-9]{1,2}[/\-.][0-9]{2,4}|[0-9]{4}[/\-.][0-9]{1,2}[/\-.][0-9]{1,2})"},
            {"name": "due_date", "type": "date", "hint": "payment due date",
             "anchors": ["due date", "payment due", "pay by", "due on", "net terms", "terms"],
             "normalize": r"([0-9]{1,2}[/\-.][0-9]{1,2}[/\-.][0-9]{2,4}|[0-9]{4}[/\-.][0-9]{1,2}[/\-.][0-9]{1,2})"},
            {"name": "total_amount", "type": "money", "hint": "grand total",
             "anchors": ["total due", "grand total", "amount due", "total amount", "balance due"]},
            {"name": "tax_amount", "type": "money", "hint": "tax or VAT amount",
             "anchors": ["tax", "vat", "gst", "sales tax", "vat included", "tax included"]},
        ],
    }

    pack_hit = schema_hit = tot = fg = 0
    for r in inv_rows:
        pdf_p = Path(r["pdf"])
        if not pdf_p.is_absolute():
            pdf_p = corpus_dir / Path(r["pdf"]).name
        pdf_bytes = pdf_p.read_bytes()
        doc = parse(pdf_bytes, "pdf")
        res_p = query(doc, pack_local, pdf_bytes, deep=False)
        res_s = query_schema(doc, inv_schema, pdf_bytes)
        truth = r.get("expected") or {}
        for fn in local_names:
            if fn not in truth or truth[fn] is None:
                continue
            tot += 1
            vp = res_p["fields"].get(fn, {})
            vs = res_s["fields"].get(fn, {})
            if not _check_exact_grounded(vs, doc):
                fg += 1
            if eval_match(fn, vp.get("value"), truth[fn]):
                pack_hit += 1
            if eval_match(fn, vs.get("value"), truth[fn]):
                schema_hit += 1
    out = {"docs": len(inv_rows), "fields": tot, "pack_hit": pack_hit, "schema_hit": schema_hit, "fg": fg}
    return (schema_hit == pack_hit == tot and fg == 0), out


def _eval_priced_live(max_budget: float) -> tuple[bool, dict]:
    _load_dotenv()
    schemas = [
        {
            "schema_version": "1.0",
            "domain_id": "lease_live.v1",
            "policy": {"coverage": "full", "reconcile": True, "deep": True, "max_cost_usd": 0.03},
            "fields": [
                {"name": "lease_id", "type": "id", "anchors": ["Lease ID"], "normalize": r"Lease ID:\s*([A-Z0-9\-]+)", "match_first": True},
                {"name": "cure_window", "type": "clause", "hint": "tenant default cure notice period duration", "retrieve": ["cure", "default", "notice"]},
            ],
            "_doc": Document(format="TXT", pages=_make_pages({
                1: "Section 1.1 Abstract.\nLease ID: LS-901\n",
                48: "Section 48.2 Remedies.\nTenant shall have fifteen (15) days after written notice to cure any monetary shortfall.\n",
            }, 60, 901)),
            "_expect_val": "15 days",
            "_expect_sub": "fifteen (15) days",
        },
        {
            "schema_version": "1.0",
            "domain_id": "insurance_live.v1",
            "policy": {"coverage": "full", "reconcile": True, "deep": True, "max_cost_usd": 0.03},
            "fields": [
                {"name": "policy_id", "type": "id", "anchors": ["Policy Number"], "normalize": r"Policy Number:\s*([A-Z0-9\-]+)", "match_first": True},
                {"name": "waiting_period", "type": "clause", "hint": "business interruption waiting period hours", "retrieve": ["waiting period", "interruption", "hours"]},
            ],
            "_doc": Document(format="TXT", pages=_make_pages({
                1: "Section 1.1 Policy.\nPolicy Number: POL-902\n",
                44: "Section 44.3 Coverage Conditions.\nCoverage commences after a continuous seventy-two (72) hour waiting period.\n",
            }, 60, 902)),
            "_expect_val": "72",
            "_expect_sub": "seventy-two (72) hour",
        },
        {
            "schema_version": "1.0",
            "domain_id": "clinical_live.v1",
            "policy": {"coverage": "full", "reconcile": True, "deep": True, "max_cost_usd": 0.03},
            "fields": [
                {"name": "protocol_id", "type": "id", "anchors": ["Protocol ID"], "normalize": r"Protocol ID:\s*([A-Z0-9\-]+)", "match_first": True},
                {"name": "washout", "type": "clause", "hint": "minimum prior therapy washout window", "retrieve": ["washout", "prior therapy", "weeks"]},
            ],
            "_doc": Document(format="TXT", pages=_make_pages({
                1: "Section 1.1 Header.\nProtocol ID: PRO-903\n",
                51: "Section 51.1 Eligibility Exclusion.\nSubjects require a minimum four (4) week washout interval prior to baseline dosing.\n",
            }, 60, 903)),
            "_expect_val": "4 weeks",
            "_expect_sub": "four (4) week",
        },
        {
            "schema_version": "1.0",
            "domain_id": "bank_live.v1",
            "policy": {"coverage": "full", "reconcile": True, "deep": True, "max_cost_usd": 0.03},
            "fields": [
                {"name": "account_id", "type": "id", "anchors": ["Account ID"], "normalize": r"Account ID:\s*([A-Z0-9\-]+)", "match_first": True},
                {"name": "overdraft_fee", "type": "clause", "hint": "returned item overdraft fee cap per day", "retrieve": ["overdraft", "fee", "per day"]},
            ],
            "_doc": Document(format="TXT", pages=_make_pages({
                1: "Section 1.1 Account.\nAccount ID: ACCT-904\n",
                46: "Section 46.4 Fee Schedule.\nMaximum overdraft charge is $35 per item capped at three items per calendar day.\n",
            }, 60, 904)),
            "_expect_val": "$35",
            "_expect_sub": "$35",
        },
    ]

    prev_len = len(costs.LEDGER)
    ran = hits = proof_ok = fg = false_cert = 0
    tot_cost = 0.0
    try:
        for item in schemas:
            if tot_cost >= max_budget:
                break
            doc = item.pop("_doc")
            exp_sub = item.pop("_expect_sub")
            item.pop("_expect_val")
            compiled = load_schema(item)
            with costs.track_costs() as tr:
                res = query_schema(doc, compiled)
            tot_cost += tr.cost_usd
            ran += 1
            for fc in res["fields"].values():
                if not _check_exact_grounded(fc, doc):
                    fg += 1
            # Both id + buried clause must be grounded + VERIFIED
            id_fn = compiled.fields[0]["name"]
            cl_fn = compiled.fields[1]["name"]
            if res["fields"][id_fn].get("grounded") and res["fields"][id_fn]["decision"] == VERIFIED:
                hits += 1
            cl_res = res["fields"][cl_fn]
            if cl_res.get("grounded") and cl_res["decision"] == VERIFIED and exp_sub.lower() in (cl_res.get("verbatim") or "").lower():
                hits += 1
            if res["meta"]["decision"] == ABSTAIN_CERTIFIED:
                false_cert += 1
            bundle = export_proof(res, doc, invariants=compiled.invariants)
            if verify_proof(bundle, doc)["ok"]:
                proof_ok += 1
    finally:
        with costs._LOCK:
            del costs.LEDGER[prev_len:]

    recall = hits / max(2 * ran, 1)
    cost_100pp = (tot_cost / max(ran * 60, 1)) * 100.0
    out = {
        "docs": ran,
        "field_recall": f"{hits}/{2 * ran} ({recall:.4f})",
        "proof_ok": f"{proof_ok}/{ran}",
        "fg": fg,
        "false_cert": false_cert,
        "cost_per_100pp": round(cost_100pp, 6),
        "total_cost": round(tot_cost, 6),
    }
    ok = recall >= 0.90 and proof_ok == ran and fg == 0 and false_cert == 0 and cost_100pp <= 0.015
    return ok, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true", help="Run live coverage='full' open-vocab subset")
    ap.add_argument("--max-budget-usd", type=float, default=0.20)
    args = ap.parse_args()

    ok1, s1 = _eval_unseen_domains()
    print(f"STATELESS_SCHEMA_SUITE: {json.dumps(s1)}")

    ok2, s2 = _eval_invoice_json_parity()
    print(f"INVOICE_JSON_PARITY: {json.dumps(s2)}")

    ok_all = ok1 and ok2
    if args.priced:
        ok3, s3 = _eval_priced_live(args.max_budget_usd)
        print(f"PRICED_SCHEMA_LIVE: {json.dumps(s3)}")
        ok_all = ok_all and ok3

    print("EXIT-CRITERION", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
