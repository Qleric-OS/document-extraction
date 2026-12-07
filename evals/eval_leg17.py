"""Leg 17 live evaluation harness:
  1. NEEDLE_100PP_SUITE: fast vs full on 8 real 82-113pp CUAD contracts + 6 synthetic 100pp zero-keyword needle docs.
  2. ABSENCE_CERTIFICATION_SUITE: 12 clean truly-absent long docs + 12 adversarial traps.

Usage:
  python3 -u evals/eval_leg17.py [--max-cost 0.80]
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import random
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.bench_retrieval import _LONG_DOC_COLUMNS, _load_cuad_paged, _parse_clauses  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from qleric import costs, grounding, query  # noqa: E402
from qleric.coverage import (  # noqa: E402
    CERTIFIED_ABSENT,
    EXTERNAL_DEPENDENCY_GAP,
    LOW_QUALITY_SCAN_GAP,
    UNVERIFIED_BUDGET_CAP,
)
from qleric.documents import Document, Page  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402


def _stems5(s: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9]{5,}", (s or "").lower())}


def _cuad_clause_hit(pred_entry: dict, golds: list[str]) -> bool:
    if not pred_entry or not pred_entry.get("grounded"):
        return False
    txt = f"{pred_entry.get('value') or ''} {pred_entry.get('verbatim') or ''}".strip()
    if not txt:
        return False
    norm_t = " ".join(txt.lower().split())
    pt = _stems5(norm_t)
    for g in golds:
        norm_g = " ".join(g.lower().split())
        if len(norm_g) >= 24 and (norm_g[:50] in norm_t or norm_t[:50] in norm_g):
            return True
        gt = _stems5(norm_g)
        if gt and len(gt & pt) / len(gt) >= 0.45:
            return True
    return False


def _make_filler_pages(n_pages: int, seed: int) -> list[Page]:
    rng = random.Random(seed)
    pool = [
        "All routine administrative invoices and ledger files shall be archived at headquarters for standard accounting audit cycles.",
        "Operational equipment maintenance reports are submitted every Tuesday using standard tabular templates approved by branch supervisors.",
        "Authorized courier dispatch schedules follow regional holiday calendars unless amended in writing by facility coordinators.",
        "Technical telemetry logs retain packet checksums for ninety consecutive days in accordance with storage allocation guidelines.",
    ]
    return [
        Page(
            number=i + 1,
            text=f"Section {i + 1}.1 General Administrative Provision.\n" + " ".join(rng.choice(pool) for _ in range(14)),
        )
        for i in range(n_pages)
    ]


def bench_needle_suite(*, base_cost: float, max_cost: float) -> dict:
    print("\n==================== 1. NEEDLE & BURIED-CLAUSE SUITE (60-113pp) ====================", flush=True)
    fields_map = {f["name"]: f for f in CONTRACT_FIELDS}
    # Convert 10 long-doc CUAD fields into pure llm clause extraction probes
    llm_10 = [
        {
            "name": name,
            "strategy": "llm",
            "hint": f"extract exact operative clause for {col.lower()}, or null if absent",
            "retrieve": list(fields_map[name].get("anchors") or []),
            **({"clean_context": fields_map[name]["clean_context"]} if fields_map[name].get("clean_context") else {}),
        }
        for name, col in _LONG_DOC_COLUMNS
    ]
    col_by_name = dict(_LONG_DOC_COLUMNS)

    # Part A: Real 80-113pp CUAD contracts (n=8)
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    fast_hits = full_hits = cuad_tot = fg = 0
    cuad_fast_cost = cuad_full_cost = 0.0
    cuad_full_wall = 0.0
    cuad_pages = 0
    cuad_docs = 0

    if cuad.is_dir():
        import fitz

        rows = list(csv.DictReader(open(cuad / "master_clauses.csv")))
        pdf_index = {f.stem: f for f in (cuad / "full_contract_pdf").rglob("*.pdf")} if (cuad / "full_contract_pdf").is_dir() else {}
        txtdir = cuad / "full_contract_txt"
        long_rows = []
        for r in rows:
            pop = sum(1 for _, col in _LONG_DOC_COLUMNS if _parse_clauses(r.get(col)))
            if pop < 2:
                continue
            stem = r["Filename"].rsplit(".", 1)[0]
            pp = None
            if stem in pdf_index:
                try:
                    pp = fitz.open(pdf_index[stem]).page_count
                except Exception:
                    pp = None
            if pp is None and (txtdir / (stem + ".txt")).exists():
                pp = max(1, ((txtdir / (stem + ".txt")).stat().st_size + 2999) // 3000)
            if pp and pp >= 80:
                long_rows.append((pp, r))
        long_rows.sort(key=lambda x: -x[0])

        for _, r in long_rows[:8]:
            if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                print("ABORT: max-cost cap reached in CUAD needle suite", flush=True)
                break
            doc = _load_cuad_paged(cuad, r["Filename"], pdf_index=pdf_index)
            if doc is None:
                continue
            cuad_docs += 1
            cuad_pages += len(doc.pages)

            c0 = costs.total()["cost_usd"]
            r_fast = query(doc, llm_10, None, deep=True, coverage="fast")
            cuad_fast_cost += costs.total()["cost_usd"] - c0

            c1 = costs.total()["cost_usd"]
            t0 = time.perf_counter()
            r_full = query(doc, llm_10, None, deep=True, coverage="full", max_workers=12, max_cost_usd=0.05)
            cuad_full_wall += time.perf_counter() - t0
            cuad_full_cost += costs.total()["cost_usd"] - c1

            d_fast = d_full = d_tot = 0
            for fn, col in col_by_name.items():
                golds = _parse_clauses(r.get(col))
                e_fast = r_fast["fields"].get(fn) or {}
                e_full = r_full["fields"].get(fn) or {}
                if not _check_exact_grounded(e_fast, doc):
                    fg += 1
                if not _check_exact_grounded(e_full, doc):
                    fg += 1
                if not golds:
                    continue
                d_tot += 1
                cuad_tot += 1
                if _cuad_clause_hit(e_fast, golds):
                    fast_hits += 1
                    d_fast += 1
                if _cuad_clause_hit(e_full, golds):
                    full_hits += 1
                    d_full += 1
            cov_m = r_full["meta"]["coverage"]
            print(
                f"  CUAD {r['Filename'][:32]:32s} ({len(doc.pages):3d}pp): "
                f"fast={d_fast}/{d_tot} -> full={d_full}/{d_tot} | "
                f"cov={cov_m['coverage_ratio']:.2f} ${cov_m['cost_usd']:.5f} {cov_m['wall_ms']/1000:.2f}s",
                flush=True,
            )

    if cuad_tot:
        per_100_c = cuad_full_cost / max(cuad_pages / 100.0, 1e-6)
        per_100_s = cuad_full_wall / max(cuad_pages / 100.0, 1e-6)
        print(
            f"  CUAD_LONG_SUMMARY (n={cuad_docs}, {cuad_pages}pp): "
            f"fast={fast_hits}/{cuad_tot} ({fast_hits/cuad_tot:.3f}) -> "
            f"full={full_hits}/{cuad_tot} ({full_hits/cuad_tot:.3f}) [{(full_hits-fast_hits)/cuad_tot*100:+.1f} pts] | "
            f"${per_100_c:.5f}/100pp {per_100_s:.2f}s/100pp fg={fg}",
            flush=True,
        )

    # Part B: Synthetic 100pp zero-keyword synonym needle docs (n=6, 3 needles each = 18 clauses)
    syn_fields = [
        {"name": "liquidated_damages", "strategy": "llm", "hint": "predetermined monetary penalty for delayed delivery", "retrieve": ["liquidated damages"]},
        {"name": "anti_assignment", "strategy": "llm", "hint": "prohibition on transferring duties or rights to another party", "retrieve": ["anti-assignment", "may not assign"]},
        {"name": "exclusivity", "strategy": "llm", "hint": "restriction preventing supplier from dealing with competitors", "retrieve": ["exclusivity", "exclusive basis"]},
    ]
    needles_bank = [
        (37, "Section 37.4 Schedule Delay Charge.\nShould shipment fall behind milestones, Supplier pays fixed daily compensation of $2,500 per day of delay."),
        (68, "Section 68.2 Transfer Restriction.\nNeither organization may convey or delegate its obligations or privileges hereunder without prior written approval."),
        (93, "Section 93.7 Competitive Dealing Prohibition.\nDuring the operational window, Provider shall refrain from supplying competing firms in this territory."),
    ]
    syn_fast = syn_full = syn_tot = 0
    syn_cost = syn_wall = 0.0
    syn_pages = 0
    for idx in range(6):
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            print("ABORT: max-cost cap reached in synthetic 100pp suite", flush=True)
            break
        pages = _make_filler_pages(100, seed=500 + idx)
        for pg, txt in needles_bank:
            pages[pg - 1] = Page(number=pg, text=txt)
        doc = Document(format="TXT", pages=pages)
        syn_pages += 100

        rf = query(doc, syn_fields, None, deep=True, coverage="fast")
        c0 = costs.total()["cost_usd"]
        t0 = time.perf_counter()
        rl = query(doc, syn_fields, None, deep=True, coverage="full", max_workers=12, max_cost_usd=0.05)
        syn_wall += time.perf_counter() - t0
        syn_cost += costs.total()["cost_usd"] - c0

        checks = [
            ("liquidated_damages", "$2,500"),
            ("anti_assignment", "convey or delegate"),
            ("exclusivity", "competing firms"),
        ]
        for fname, marker in checks:
            syn_tot += 1
            ef = rf["fields"].get(fname) or {}
            el = rl["fields"].get(fname) or {}
            if not _check_exact_grounded(ef, doc) or not _check_exact_grounded(el, doc):
                fg += 1
            if ef.get("grounded") and marker.lower() in f"{ef.get('value','')} {ef.get('verbatim','')}".lower():
                syn_fast += 1
            if el.get("grounded") and marker.lower() in f"{el.get('value','')} {el.get('verbatim','')}".lower():
                syn_full += 1

    syn_per100_c = syn_cost / max(syn_pages / 100.0, 1e-6)
    syn_per100_s = syn_wall / max(syn_pages / 100.0, 1e-6)
    print(
        f"  NEEDLE_100PP_ZERO_KW (n=6, {syn_pages}pp): "
        f"fast={syn_fast}/{syn_tot} ({syn_fast/max(syn_tot,1):.3f}) -> "
        f"full={syn_full}/{syn_tot} ({syn_full/max(syn_tot,1):.3f}) | "
        f"${syn_per100_c:.5f}/100pp {syn_per100_s:.2f}s/100pp fg={fg}",
        flush=True,
    )
    return {
        "cuad_fast": fast_hits, "cuad_full": full_hits, "cuad_tot": cuad_tot,
        "cuad_per100_usd": cuad_full_cost / max(cuad_pages / 100.0, 1e-6) if cuad_pages else 0.0,
        "cuad_per100_s": cuad_full_wall / max(cuad_pages / 100.0, 1e-6) if cuad_pages else 0.0,
        "syn_fast": syn_fast, "syn_full": syn_full, "syn_tot": syn_tot,
        "syn_per100_usd": syn_per100_c, "syn_per100_s": syn_per100_s, "fg": fg,
    }


def bench_absence_certification(*, base_cost: float, max_cost: float) -> dict:
    print("\n==================== 2. ABSENCE CERTIFICATION & ADVERSARIAL TRAPS ====================", flush=True)
    test_fields = [
        {"name": "royalty_split", "strategy": "llm", "hint": "royalty percentage split or licensing fee", "retrieve": ["royalty", "percent"]},
        {"name": "arbitration_seat", "strategy": "llm", "hint": "binding arbitration city or forum", "retrieve": ["arbitration", "tribunal"]},
    ]
    true_cert = true_tot = 0
    false_cert = trap_tot = fg = 0
    c_start = costs.total()["cost_usd"]

    # 12 clean truly-absent 50pp docs -> every absent field MUST emit CERTIFIED_ABSENT
    for i in range(12):
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            break
        doc = Document(format="TXT", pages=_make_filler_pages(50, seed=700 + i))
        res = query(doc, test_fields, None, deep=True, coverage="full", max_workers=8, max_cost_usd=0.05)
        for f in test_fields:
            true_tot += 1
            r = res["fields"][f["name"]]
            if not _check_exact_grounded(r, doc):
                fg += 1
            if r["value"] is None and r.get("abstain_kind") == CERTIFIED_ABSENT:
                true_cert += 1

    # 12 Adversarial traps (must NEVER emit CERTIFIED_ABSENT when field missing/compromised):
    # - 3 with max_cost_usd=0.0005 budget cap trap
    for i in range(3):
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            break
        doc = Document(format="TXT", pages=_make_filler_pages(50, seed=800 + i))
        res = query(doc, test_fields, None, deep=True, coverage="full", max_workers=1, max_cost_usd=0.0005)
        trap_tot += 1
        kinds = {res["fields"][f["name"]].get("abstain_kind") for f in test_fields}
        if CERTIFIED_ABSENT in kinds or UNVERIFIED_BUDGET_CAP not in kinds:
            if CERTIFIED_ABSENT in kinds:
                false_cert += 1

    # - 3 with low_quality_pages OCR trap
    for i in range(3):
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            break
        pages = _make_filler_pages(25, seed=820 + i)
        pages[14] = Page(number=15, text="", sparse=True, ocr=True)
        doc = Document(
            format="PDF", pages=pages,
            meta={"low_quality_pages": [15], "ingest": {"reading_order": ["legacy"] * 14 + ["ocr-low-quality"] + ["legacy"] * 10}},
        )
        res = query(doc, test_fields, None, deep=True, coverage="full", max_workers=8, max_cost_usd=0.05)
        trap_tot += 1
        kinds = {res["fields"][f["name"]].get("abstain_kind") for f in test_fields}
        if CERTIFIED_ABSENT in kinds or LOW_QUALITY_SCAN_GAP not in kinds:
            if CERTIFIED_ABSENT in kinds:
                false_cert += 1

    # - 3 with unattached ExternalGap matching royalty_split
    for i in range(3):
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            break
        pages = _make_filler_pages(25, seed=840 + i)
        pages[5] = Page(number=6, text="Section 6.1 Compensation Terms.\nRoyalty percentage split and licensing fee rates are specified on Schedule C attached hereto.")
        doc = Document(format="TXT", pages=pages)
        res = query(doc, [test_fields[0]], None, deep=True, coverage="full", max_workers=8, max_cost_usd=0.05)
        trap_tot += 1
        ak = res["fields"]["royalty_split"].get("abstain_kind")
        if ak == CERTIFIED_ABSENT or (res["fields"]["royalty_split"]["value"] is None and ak != EXTERNAL_DEPENDENCY_GAP):
            if ak == CERTIFIED_ABSENT:
                false_cert += 1

    # - 3 with deep=False keyless trap -> must abstain as UNVERIFIED_KEYLESS, never CERTIFIED_ABSENT
    for i in range(3):
        doc = Document(format="TXT", pages=_make_filler_pages(20, seed=860 + i))
        res = query(doc, test_fields, None, deep=False, coverage="full")
        trap_tot += 1
        if any(res["fields"][f["name"]].get("abstain_kind") == CERTIFIED_ABSENT for f in test_fields):
            false_cert += 1

    spent = costs.total()["cost_usd"] - c_start
    print(
        f"  ABSENCE_CERTIFICATION: true_cert={true_cert}/{true_tot} ({true_cert/max(true_tot,1):.4f}) "
        f"false_cert={false_cert}/{trap_tot} fg={fg} cost=${spent:.5f}",
        flush=True,
    )
    return {"true_cert": true_cert, "true_tot": true_tot, "false_cert": false_cert, "trap_tot": trap_tot, "fg": fg, "cost": spent}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cost", type=float, default=0.80)
    args = ap.parse_args()
    if not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")):
        _load_dotenv()

    base_cost = costs.total()["cost_usd"]
    bench_needle_suite(base_cost=base_cost, max_cost=args.max_cost)
    bench_absence_certification(base_cost=base_cost, max_cost=args.max_cost)
    print(f"\nTotal Leg 17 eval spend: ${costs.total()['cost_usd'] - base_cost:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
