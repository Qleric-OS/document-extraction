"""Held-out evaluation of qleric.compile (Leg 8) on VRDU ad-buy-form + Kleister NDA.

Strict train/test isolation (k=15 train seeds, n=50 disjoint unseen test docs):
  1. Compiles plain-English [{name, hint}] schema via compile_pack (<= $0.05).
  2. Evaluates pure llm-small vs compiled pack + Leg 5 calibrated router on the
     same 50 unseen test docs (accuracy ratio >= 85%, cost ratio <= 30%,
     $0 latency < 150ms/doc, 0.00 false grounds).

Usage:
  python3 evals/eval_compile.py [--domains vrdu,kleister] [--k 15] [--n 50] [--seed 42]
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import time
import urllib.parse

socket.setdefaulttimeout(25)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_abstention import _check_exact_grounded, _ensure_kleister, _load_dotenv  # noqa: E402
from evals.eval_vrdu import (  # noqa: E402
    BASE_URL as VRDU_BASE_URL,
    CACHE as VRDU_CACHE,
    _download as vrdu_download,
    _match_value as vrdu_match_value,
)
from qleric import costs, grounding, parse, query  # noqa: E402
from qleric.compile import codegen_pack, compile_pack  # noqa: E402
from qleric.compile.induce import _norm_ws, _parse_date_tuple, _parse_duration_tuple  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

VRDU_SCHEMA = [
    {"name": "advertiser", "hint": "name of the advertiser, client, or sponsor purchasing the advertising time"},
    {"name": "agency", "hint": "name of the advertising or media buying agency placing the order"},
    {"name": "contract_num", "hint": "order number, contract number, or revision identifier"},
    {"name": "flight_from", "hint": "start date of the broadcast flight or campaign schedule"},
    {"name": "flight_to", "hint": "end date of the broadcast flight or campaign schedule"},
    {"name": "gross_amount", "hint": "gross dollar total amount for the advertising order"},
    {"name": "product", "hint": "product description or campaign name being advertised"},
    {"name": "property", "hint": "TV station call letters, channel, or media property name"},
    {"name": "tv_address", "hint": "remittance, station, or billing mailing street address"},
]

KLEISTER_SCHEMA = [
    {"name": "effective_date", "hint": "effective date on which this agreement is dated or enters into force"},
    {"name": "jurisdiction", "hint": "state, commonwealth, or country whose laws govern and construe this agreement (short geographic name only, e.g. 'New York' or 'Delaware')"},
    {"name": "term", "hint": "finite duration length of this agreement itself (e.g. '2 years', '36 months'); ignore confidentiality survival or non-compete periods, return null if indefinite or unstated"},
    {"name": "party", "hint": "full legal name of a primary signatory contracting company or individual entering into this agreement"},
]


def _load_vrdu_split(k: int, n: int, seed: int):
    vrdu_download(f"{VRDU_BASE_URL}/dataset.jsonl.gz", VRDU_CACHE / "dataset.jsonl.gz")
    vrdu_download(f"{VRDU_BASE_URL}/meta.json", VRDU_CACHE / "meta.json")
    meta = json.loads((VRDU_CACHE / "meta.json").read_text())
    match_funcs = meta["entity_name_to_match_func"]
    recs = [json.loads(ln) for ln in gzip.open(VRDU_CACHE / "dataset.jsonl.gz", "rt")]
    order = list(recs)
    random.Random(seed).shuffle(order)

    pdfs_dir = VRDU_CACHE / "pdfs"
    items = []
    keys = {s["name"] for s in VRDU_SCHEMA}
    for rec in order:
        if len(items) >= k + n:
            break
        fn = rec["filename"]
        pdf_path = pdfs_dir / fn
        if not pdf_path.exists():
            try:
                vrdu_download(f"{VRDU_BASE_URL}/pdfs/{urllib.parse.quote(fn)}", pdf_path)
            except Exception:
                continue
        raw = pdf_path.read_bytes()
        try:
            doc = parse(raw, "pdf")
        except Exception:
            continue
        if not any(p.blocks for p in doc.pages) or any(p.ocr for p in doc.pages):
            continue
        gt_map: dict[str, list[str]] = {}
        for fld, vals in rec["annotations"]:
            if isinstance(fld, str) and fld in keys:
                gt_map[fld] = [x[0].strip() for x in vals if x and isinstance(x[0], str) and x[0].strip()]
        items.append((fn, doc, raw, gt_map))

    if len(items) < k + n:
        raise RuntimeError(f"VRDU only yielded {len(items)} born-digital docs, needed {k + n}")
    return items[:k], items[k:k + n], match_funcs


def _load_kleister_split(k: int, n: int, seed: int):
    exp_lines, in_lines = _ensure_kleister()
    rows = list(zip(exp_lines, in_lines))
    random.Random(seed).shuffle(rows)
    if len(rows) < k + n:
        raise RuntimeError(f"Kleister NDA only has {len(rows)} docs, needed {k + n}")

    items = []
    for exp_ln, in_ln in rows[:k + n]:
        cols = in_ln.split("\t")
        fname = cols[0]
        raw_text = cols[2].replace("\\n", "\n") if len(cols) > 2 else ""
        chunks = [raw_text[i:i + 3500] for i in range(0, len(raw_text), 3500)] or [""]
        doc = Document(format="TXT", pages=[Page(number=i + 1, text=c) for i, c in enumerate(chunks)])
        gt_map: dict[str, list[str]] = {}
        for kv in exp_ln.split():
            fld, val = kv.split("=", 1)
            gt_map.setdefault(fld, []).append(val.replace("_", " ").strip())
        items.append((fname, doc, None, gt_map))
    return items[:k], items[k:k + n]


def _kleister_match(field: str, pred: str, gts: list[str]) -> bool:
    for gt in gts:
        if field == "effective_date":
            pd, gd = _parse_date_tuple(pred), _parse_date_tuple(gt)
            if pd and gd and pd == gd:
                return True
        elif field == "term":
            pt, gt_d = _parse_duration_tuple(pred), _parse_duration_tuple(gt)
            if pt and gt_d and pt == gt_d:
                return True
        elif field == "jurisdiction":
            pn = re.sub(r"^(?:state|commonwealth)\s+of\s+", "", _norm_ws(pred)).strip(" .,\"'")
            gn = re.sub(r"^(?:state|commonwealth)\s+of\s+", "", _norm_ws(gt)).strip(" .,\"'")
            if pn == gn or (gn and gn in pn and len(pn.split()) <= len(gn.split()) + 3):
                return True
        elif field == "party":
            pa = re.sub(r"[^a-z0-9]+", " ", pred.lower()).strip()
            ga = re.sub(r"[^a-z0-9]+", " ", gt.lower()).strip()
            if pa == ga:
                return True
            if pa and ga and (pa in ga or ga in pa) and len(pa.split()) >= 2 and len(ga.split()) >= 2:
                return True
    return False


def _score_run(
    name: str,
    fields: list[dict],
    test_items: list[tuple],
    match_fn,
    *,
    max_total_cost: float,
    base_cost: float,
    calibrate: bool,
) -> dict:
    keys = [f["name"] for f in fields]
    per_field = {k: {"tp": 0, "fp": 0, "fn": 0, "llm": 0, "z0": 0} for k in keys}
    false_grounds = 0
    llm_field_calls = 0
    z0_field_hits = 0
    total_field_evals = 0

    c0 = costs.total()["cost_usd"]
    calls0 = costs.total()["calls"]
    t_wall0 = time.perf_counter()

    for doc_i, (_, doc, raw, gt_map) in enumerate(test_items, 1):
        if (costs.total()["cost_usd"] - base_cost) >= max_total_cost:
            raise RuntimeError(f"Aborted eval during {name}: safety cost cap ${max_total_cost:.2f} reached")
        if calibrate:
            res = query(doc, fields, pdf_data=raw, deep=True, min_confidence="high", escalate_low=True)
        else:
            res = query(doc, fields, pdf_data=raw, deep=True, min_confidence="high")
        if doc_i % 10 == 0 or doc_i == len(test_items):
            print(
                f"  [{name}] {doc_i}/{len(test_items)} docs  cost=${costs.total()['cost_usd'] - c0:.5f}",
                flush=True,
            )
        out = res["fields"]
        for k in keys:
            entry = out.get(k) or {}
            if not _check_exact_grounded(entry, doc):
                false_grounds += 1
            src = str(entry.get("source") or "")
            total_field_evals += 1
            if src.startswith("llm"):
                per_field[k]["llm"] += 1
                llm_field_calls += 1
            elif entry.get("grounded") and src in ("kv", "table", "local", "pii"):
                per_field[k]["z0"] += 1
                z0_field_hits += 1
            pred = entry.get("value")
            gts = gt_map.get(k, [])
            if pred is None and not gts:
                continue
            if pred is not None and gts and match_fn(k, str(pred), gts):
                per_field[k]["tp"] += 1
            elif pred is not None:
                per_field[k]["fp"] += 1
            elif gts:
                per_field[k]["fn"] += 1

    wall_s = time.perf_counter() - t_wall0
    spent = round(costs.total()["cost_usd"] - c0, 6)
    api_calls = costs.total()["calls"] - calls0
    tp_tot = sum(s["tp"] for s in per_field.values())
    fp_tot = sum(s["fp"] for s in per_field.values())
    fn_tot = sum(s["fn"] for s in per_field.values())
    micro_p = tp_tot / max(tp_tot + fp_tot, 1)
    micro_r = tp_tot / max(tp_tot + fn_tot, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9)
    f1s = []
    for k, s in per_field.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f1s.append(2 * p * r / max(p + r, 1e-9))
    macro_f1 = sum(f1s) / max(len(f1s), 1)
    return {
        "n_docs": len(test_items),
        "micro_p": micro_p,
        "micro_r": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "false_grounds": false_grounds,
        "cost_usd": spent,
        "cost_per_doc": spent / max(len(test_items), 1),
        "api_calls": api_calls,
        "wall_s": wall_s,
        "z0_hits": z0_field_hits,
        "llm_hits": llm_field_calls,
        "total_evals": total_field_evals,
        "per_field": per_field,
    }


def _measure_z0_latency(compiled_fields: list[dict], test_items: list[tuple]) -> float:
    t0 = time.perf_counter()
    for _, doc, raw, _ in test_items:
        query(doc, compiled_fields, pdf_data=raw, deep=False, min_confidence="high")
    dt = time.perf_counter() - t0
    return dt / max(len(test_items), 1) * 1000.0


def _eval_domain(
    domain_name: str,
    schema: list[dict[str, str]],
    train_items: list[tuple],
    test_items: list[tuple],
    match_fn,
    *,
    max_compile_cost: float,
    max_total_cost: float,
    base_cost: float,
) -> bool:
    print(f"\n==================== {domain_name} (train={len(train_items)}, test={len(test_items)}) ====================")
    train_docs = [it[1] for it in train_items]
    train_pdfs = [it[2] for it in train_items]
    compiled, report = compile_pack(
        train_docs,
        schema,
        pdf_datas=train_pdfs,
        max_cost_usd=max_compile_cost,
    )
    validate_fields(compiled)
    src = codegen_pack(compiled, var_name=f"{domain_name.upper()}_FIELDS")
    ast.parse(src)
    compile_cost = report["compile_cost_usd"]
    print(f"COMPILE: docs={report['docs_processed']} cost=${compile_cost:.6f} budget_hit={report['budget_hit']} codegen_bytes={len(src)}")
    for fr in report["fields"]:
        print(
            f"  {fr['name']:<14} strat={fr['strategy']:<5} shape={fr['shape']:<13} "
            f"pres={fr['presence']:<5} P_loo={fr['p_loo']:.3f} R_loo={fr['r_loo']:.3f} "
            f"esc_miss={fr['escalate_miss']} budget={fr['context_budget']}"
        )
    for spec in compiled:
        if spec["strategy"] != "llm":
            print(f"  -> {spec['name']} [{spec['strategy']}]: anchors={spec.get('anchors', spec.get('columns'))[:5]} dirs={spec.get('directions')} norm={bool(spec.get('normalize'))}")
    sys.stdout.flush()

    pure_llm = [{"name": s["name"], "strategy": "llm", "hint": s["hint"]} for s in schema]
    base_res = _score_run(
        f"{domain_name}_pure_llm",
        pure_llm,
        test_items,
        match_fn,
        max_total_cost=max_total_cost,
        base_cost=base_cost,
        calibrate=False,
    )
    comp_res = _score_run(
        f"{domain_name}_compiled",
        compiled,
        test_items,
        match_fn,
        max_total_cost=max_total_cost,
        base_cost=base_cost,
        calibrate=True,
    )
    z0_ms = _measure_z0_latency(compiled, test_items)

    print("\nHeld-Out Per-Field Comparison (Pure llm-small vs Compiled Hybrid):")
    for s in schema:
        k = s["name"]
        b = base_res["per_field"][k]
        c = comp_res["per_field"][k]
        bf1 = 2 * b["tp"] / max(2 * b["tp"] + b["fp"] + b["fn"], 1)
        cf1 = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
        print(
            f"  {k:<14} LLM(tp={b['tp']:>2} fp={b['fp']:>2} fn={b['fn']:>2} F1={bf1:.3f}) | "
            f"COMP(tp={c['tp']:>2} fp={c['fp']:>2} fn={c['fn']:>2} F1={cf1:.3f} z0={c['z0']} llm={c['llm']})"
        )

    acc_ratio = comp_res["micro_f1"] / max(base_res["micro_f1"], 1e-9)
    cost_ratio = comp_res["cost_per_doc"] / max(base_res["cost_per_doc"], 1e-9)
    fg = comp_res["false_grounds"]

    print(
        f"\nSUMMARY {domain_name}:"
        f"\n  Pure llm-small : micro_F1={base_res['micro_f1']:.4f} macro_F1={base_res['macro_f1']:.4f} "
        f"cost=${base_res['cost_usd']:.6f} (${base_res['cost_per_doc']:.6f}/doc) calls={base_res['api_calls']} fg={base_res['false_grounds']}"
        f"\n  Compiled pack  : micro_F1={comp_res['micro_f1']:.4f} macro_F1={comp_res['macro_f1']:.4f} "
        f"cost=${comp_res['cost_usd']:.6f} (${comp_res['cost_per_doc']:.6f}/doc) calls={comp_res['api_calls']} "
        f"fg={fg} z0_ms={z0_ms:.2f}ms/doc"
        f"\n  Ratios         : acc_ratio={acc_ratio:.4f} (need >=0.85) | cost_ratio={cost_ratio:.4f} (need <=0.30) "
        f"| compile=${compile_cost:.6f} (need <=0.05) | fg={fg}"
    )

    ok = (
        compile_cost <= max_compile_cost
        and acc_ratio >= 0.85
        and cost_ratio <= 0.30
        and z0_ms < 150.0
        and fg == 0
    )
    print(f"GATE {domain_name}:", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="vrdu,kleister")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-compile-cost", type=float, default=0.05)
    ap.add_argument("--max-total-cost", type=float, default=0.25)
    args = ap.parse_args()

    if not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        _load_dotenv()

    base_cost = costs.total()["cost_usd"]
    wanted = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
    all_ok = True

    if "vrdu" in wanted:
        tr_v, te_v, mf = _load_vrdu_split(args.k, args.n, args.seed)
        ok_v = _eval_domain(
            "VRDU_ADBUY",
            VRDU_SCHEMA,
            tr_v,
            te_v,
            lambda fld, pred, gts: vrdu_match_value(pred, gts, mf.get(fld, "GeneralStringMatch")),
            max_compile_cost=args.max_compile_cost,
            max_total_cost=args.max_total_cost,
            base_cost=base_cost,
        )
        all_ok = all_ok and ok_v

    if "kleister" in wanted:
        tr_k, te_k = _load_kleister_split(args.k, args.n, args.seed)
        ok_k = _eval_domain(
            "KLEISTER_NDA",
            KLEISTER_SCHEMA,
            tr_k,
            te_k,
            _kleister_match,
            max_compile_cost=args.max_compile_cost,
            max_total_cost=args.max_total_cost,
            base_cost=base_cost,
        )
        all_ok = all_ok and ok_k

    tot = costs.total()
    print(f"\nTOTAL LEDGER: calls={tot['calls']} cost=${tot['cost_usd']:.6f}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
