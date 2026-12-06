"""Head-to-head benchmark of gpt-6-luna vs gpt-6.2-sol vs gpt-6.2-astra
on the CUAD expiration_date hard-tail residual (n=100, seed=7, 93 gradeable).

Stages:
  0. Keyless $0 calibrated router (min_confidence="high").
  1. Tier-1 gpt-6-luna ($0.10/$0.50) on Stage 0 "low"/"none" misses.
  2. Post-luna misses partitioned into IN_CTX vs WIN_MISS and
     LUNA_NULL_OR_UNGRD vs LUNA_GRD_WRONG, then evaluated head-to-head with
     gpt-6.2-sol ($2/$10) and gpt-6.2-astra ($8/$40).

Usage:
  python3 -u evals/bench_big_tier.py [--n 100] [--seed 7] [--max-cost 1.50]
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval import match  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from evals.validate_field_blind import (  # noqa: E402
    CUAD,
    _clause_present,
    _make_llm_probe,
    _require_cuad,
    _truth_variants,
    load_doc,
    ungradeable,
)
from qleric import costs, query  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.span.scoring import score  # noqa: E402


def _ledger_slice_stats(start_idx: int) -> dict:
    entries = costs.LEDGER[start_idx:]
    return {
        "calls": len(entries),
        "prompt_tokens": sum(e["prompt_tokens"] for e in entries),
        "completion_tokens": sum(e["completion_tokens"] for e in entries),
        "cost_usd": round(sum(e["cost_usd"] for e in entries), 6),
    }


def _run_model(doc, probe: dict, model_name: str) -> tuple[dict, dict]:
    prev_model = os.environ.get("MODEL")
    idx0 = len(costs.LEDGER)
    try:
        os.environ["MODEL"] = model_name
        res = query(doc, [probe], None, deep=True)
    finally:
        if prev_model is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev_model
    stats = _ledger_slice_stats(idx0)
    entry = res["fields"].get(probe["name"]) or {}
    return entry, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-cost", type=float, default=1.50)
    args = ap.parse_args()

    _require_cuad()
    if not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        _load_dotenv()

    exp_field = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")
    probe_luna = _make_llm_probe(exp_field, "expiration_date")
    probe_esc = {**probe_luna, "nullable": True}

    column = "Expiration Date-Answer"
    clause_col = "Expiration Date"
    rows = list(csv.DictReader(open(os.path.join(CUAD, "master_clauses.csv"))))
    seen_files = {r["Filename"] for r in rows[:12]}
    txtdir0 = os.path.join(CUAD, "full_contract_txt")
    seen_files |= {f for f in os.listdir(txtdir0) if f.startswith(("Cybergy", "Euromedia", "Fulucai"))}
    pool = [
        r for r in rows
        if r["Filename"] not in seen_files
        and (r.get(column) or "").strip()
        and (r.get(column) or "").strip() != "[]"
    ]
    sample = random.Random(args.seed).sample(pool, min(args.n, len(pool)))

    base_cost = costs.total()["cost_usd"]
    total = skipped = 0
    s0_hits = s0_fps = 0
    s1_routed = 0
    s1_hits = s1_fgs = 0
    luna_tot = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    sol_tot = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    astra_tot = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    sol_fgs = astra_fgs = 0

    residual_rows: list[dict] = []

    print(f"CUAD expiration_date head-to-head (sample={len(sample)}, seed={args.seed}, cap=${args.max_cost:.2f})", flush=True)

    for r in sample:
        exp = (r.get(column) or "").strip()
        if ungradeable(exp):
            skipped += 1
            continue
        doc = load_doc(r["Filename"])
        if doc is None:
            skipped += 1
            continue
        total += 1
        exp_vars = _truth_variants(exp)

        # Stage 0: keyless $0 calibrated router (min_confidence="high")
        res0 = query(doc, [exp_field], None, deep=False, min_confidence="high")
        e0 = res0["fields"].get("expiration_date") or {}
        v0 = e0.get("value")
        if v0 is not None:
            if any(match("expiration_date", v0, ev) for ev in exp_vars):
                s0_hits += 1
            else:
                s0_fps += 1
            continue

        # Stage 1: Tier 1 gpt-6-luna on Stage 0 "low"/"none" miss
        if (costs.total()["cost_usd"] - base_cost) >= args.max_cost:
            print("ABORT: max-cost cap reached in Stage 1", flush=True)
            break
        s1_routed += 1
        e1, st1 = _run_model(doc, probe_luna, "gpt-6-luna")
        for k in luna_tot:
            luna_tot[k] += st1[k]
        if not _check_exact_grounded(e1, doc):
            s1_fgs += 1
        v1 = e1.get("value")
        l_hit = bool(v1 is not None and e1.get("grounded") and any(match("expiration_date", v1, ev) for ev in exp_vars))
        if l_hit:
            s1_hits += 1
            continue

        # Post-luna miss -> partition & run Stage 2 (Sol vs Astra)
        ctx, _ = _targeted_context(doc, [probe_esc], scorer=score, radius=300, snap=False, budget=12000, fair=True)
        in_ctx = _clause_present(r.get(clause_col) or "", ctx)
        ctx_bucket = "IN_CTX" if in_ctx else "WIN_MISS"
        luna_state = "NULL_OR_UNGRD" if (v1 is None or not e1.get("grounded")) else "GRD_WRONG"

        if (costs.total()["cost_usd"] - base_cost) >= args.max_cost:
            print("ABORT: max-cost cap reached before Stage 2", flush=True)
            break
        e_sol, st_sol = _run_model(doc, probe_esc, "gpt-6.2-sol")
        for k in sol_tot:
            sol_tot[k] += st_sol[k]
        if not _check_exact_grounded(e_sol, doc):
            sol_fgs += 1
        v_sol = e_sol.get("value")
        sol_ok = bool(v_sol is not None and e_sol.get("grounded") and any(match("expiration_date", v_sol, ev) for ev in exp_vars))

        if (costs.total()["cost_usd"] - base_cost) >= args.max_cost:
            print("ABORT: max-cost cap reached mid Stage 2", flush=True)
            break
        e_ast, st_ast = _run_model(doc, probe_esc, "gpt-6.2-astra")
        for k in astra_tot:
            astra_tot[k] += st_ast[k]
        if not _check_exact_grounded(e_ast, doc):
            astra_fgs += 1
        v_ast = e_ast.get("value")
        ast_ok = bool(v_ast is not None and e_ast.get("grounded") and any(match("expiration_date", v_ast, ev) for ev in exp_vars))

        row = {
            "doc": r["Filename"][:36],
            "ctx_bucket": ctx_bucket,
            "luna_state": luna_state,
            "exp": exp[:22],
            "luna": str(v1)[:20],
            "sol": str(v_sol)[:20],
            "astra": str(v_ast)[:20],
            "sol_ok": sol_ok,
            "astra_ok": ast_ok,
            "sol_cost": st_sol["cost_usd"],
            "astra_cost": st_ast["cost_usd"],
        }
        residual_rows.append(row)
        print(
            f"| {row['doc']:36s} | {ctx_bucket:8s} | {luna_state:13s} | exp={row['exp']:22s} | "
            f"luna={row['luna']:20s} | sol={'Y' if sol_ok else 'n'}:{row['sol']:18s} | "
            f"ast={'Y' if ast_ok else 'n'}:{row['astra']:18s} |",
            flush=True,
        )

    # Scorecard
    print("\n================ BUCKET SCORECARD ================")
    for bkt in ("IN_CTX", "WIN_MISS"):
        sub = [x for x in residual_rows if x["ctx_bucket"] == bkt]
        sh = sum(1 for x in sub if x["sol_ok"])
        ah = sum(1 for x in sub if x["astra_ok"])
        print(f"  {bkt:<10} (n={len(sub):>2}): Sol={sh}/{len(sub)}  Astra={ah}/{len(sub)}  (delta={ah - sh:+d})")
    for lst in ("NULL_OR_UNGRD", "GRD_WRONG"):
        sub = [x for x in residual_rows if x["luna_state"] == lst]
        sh = sum(1 for x in sub if x["sol_ok"])
        ah = sum(1 for x in sub if x["astra_ok"])
        print(f"  {lst:<14} (n={len(sub):>2}): Sol={sh}/{len(sub)}  Astra={ah}/{len(sub)}  (delta={ah - sh:+d})")
    in_null = [x for x in residual_rows if x["ctx_bucket"] == "IN_CTX" and x["luna_state"] == "NULL_OR_UNGRD"]
    print(
        f"  IN_CTX+NULL_OR_UNGRD (n={len(in_null):>2}): "
        f"Sol={sum(1 for x in in_null if x['sol_ok'])}/{len(in_null)}  "
        f"Astra={sum(1 for x in in_null if x['astra_ok'])}/{len(in_null)}"
    )

    # Fleet amortization across all gradeable contracts
    n_res = max(len(residual_rows), 1)
    print(f"\n================ AMORTIZED {total}-DOC FLEET ================")
    print(f"  Stage 0 ($0 min_conf=high): hits={s0_hits}/{total} ({s0_hits/max(total,1):.1%}), fps={s0_fps}, cost=$0.000000 ($0/doc)")
    t1_hits = s0_hits + s1_hits
    print(
        f"  Stage 0+1 ($0 -> luna)    : hits={t1_hits}/{total} ({t1_hits/max(total,1):.1%}), "
        f"calls={luna_tot['calls']}, fg={s1_fgs}, cost=${luna_tot['cost_usd']:.6f} (${luna_tot['cost_usd']/max(total,1):.6f}/doc)"
    )

    for label, subset_fn in (
        ("escalate=NULL_OR_UNGRD", lambda x: x["luna_state"] == "NULL_OR_UNGRD"),
        ("escalate=ALL_RESIDUAL", lambda x: True),
    ):
        sub = [x for x in residual_rows if subset_fn(x)]
        sol_add = sum(1 for x in sub if x["sol_ok"])
        ast_add = sum(1 for x in sub if x["astra_ok"])
        sol_c = round(luna_tot["cost_usd"] + sum(x["sol_cost"] for x in sub), 6)
        ast_c = round(luna_tot["cost_usd"] + sum(x["astra_cost"] for x in sub), 6)
        print(f"  [{label} (esc_n={len(sub)}/{total} = {len(sub)/max(total,1):.1%})]")
        print(
            f"    -> Sol  : hits={t1_hits + sol_add}/{total} ({(t1_hits + sol_add)/max(total,1):.1%}), "
            f"+{sol_add} hits, fleet=${sol_c:.6f} (${sol_c/max(total,1):.6f}/doc), "
            f"¢/new_hit={(sol_c - luna_tot['cost_usd'])*100/max(sol_add,1):.2f}¢"
        )
        print(
            f"    -> Astra: hits={t1_hits + ast_add}/{total} ({(t1_hits + ast_add)/max(total,1):.1%}), "
            f"+{ast_add} hits, fleet=${ast_c:.6f} (${ast_c/max(total,1):.6f}/doc), "
            f"¢/new_hit={(ast_c - luna_tot['cost_usd'])*100/max(ast_add,1):.2f}¢"
        )

    print("\n================ TOKEN & GROUNDING TELEMETRY ================")
    for name, tot_d, fg_c in (("luna", luna_tot, s1_fgs), ("sol", sol_tot, sol_fgs), ("astra", astra_tot, astra_fgs)):
        c_n = max(tot_d["calls"], 1)
        print(
            f"  {name:<6}: calls={tot_d['calls']:>2} avg_pt={tot_d['prompt_tokens']/c_n:>7.1f} "
            f"avg_ct={tot_d['completion_tokens']/c_n:>6.1f} cost=${tot_d['cost_usd']:.6f} "
            f"(${tot_d['cost_usd']/c_n:.6f}/call) fg={fg_c}"
        )
    print(f"  Skipped={skipped}, Total benchmark spend=${costs.total()['cost_usd'] - base_cost:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
