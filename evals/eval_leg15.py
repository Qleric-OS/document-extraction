"""Leg 15 evaluation harness:
  1. compress: compact=False vs compact=True token/cost compression on BLB SPA, VRDU, Kleister NDA.
  2. escalate: CUAD expiration_date n=93 cascade ($0 -> gpt-6-luna -> surgical Sol vs Astra)
               + BLB SPA 5 hard multi-clause fields (Sol vs Astra).
  3. nli: ContractNLI (test.json 60+60) + eval_contested control FA check under deep=True.

Usage:
  python3 -u evals/eval_leg15.py [--section all|compress|escalate|nli] [--max-cost 1.50]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "_private"))

from evals.eval import match as eval_match  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from evals.eval_compile import (  # noqa: E402
    KLEISTER_SCHEMA,
    VRDU_SCHEMA,
    _kleister_match,
    _load_kleister_split,
    _load_vrdu_split,
    vrdu_match_value,
)
from evals.eval_contested import FIELDS as CONTESTED_FIELDS, _load as contested_load  # noqa: E402
from evals.eval_contractnli import CACHE as CNLI_CACHE, HYP_SPECS, _doc as cnli_doc, _ensure_data as cnli_data  # noqa: E402
from evals.validate_field_blind import (  # noqa: E402
    CUAD,
    _clause_present,
    _make_llm_probe,
    _truth_variants,
    load_doc,
    ungradeable,
)
from qleric import costs, grounding, parse, query  # noqa: E402
from qleric.core import _is_uncertain_llm_claim  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.resolve import detect_contradictions  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.span.scoring import score as span_score  # noqa: E402


def _ledger_slice(idx0: int) -> dict:
    entries = costs.LEDGER[idx0:]
    return {
        "calls": len(entries),
        "pt": sum(e["prompt_tokens"] for e in entries),
        "ct": sum(e["completion_tokens"] for e in entries),
        "cost": sum(e["cost_usd"] for e in entries),
    }


def _run_with_model(doc, fields, pdf_bytes, model: str, *, compact: bool) -> tuple[dict, dict]:
    prev = os.environ.get("MODEL")
    idx0 = len(costs.LEDGER)
    try:
        os.environ["MODEL"] = model
        res = query(doc, fields, pdf_bytes, deep=True, min_confidence="high", compact=compact)
    finally:
        if prev is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev
    return res, _ledger_slice(idx0)


def bench_compress(*, base_cost: float, max_cost: float, n_sub: int = 25) -> dict:
    print("\n==================== 1. SPAN-ID COMPRESSION A/B (compact=False vs True) ====================", flush=True)
    out_summary: dict = {}

    # 1A. BLB SPA Brady 109pp
    from score_spa import COL_OF as SPA_COL_OF, CSV as SPA_CSV, DOC as SPA_DOC, score_field as spa_score_field  # noqa: E402
    from spa_adapter import SPA_FIELDS  # noqa: E402

    pdf_path = Path(SPA_DOC)
    if pdf_path.is_file() and Path(SPA_CSV).is_file():
        truth = [r for r in csv.DictReader(open(SPA_CSV)) if pdf_path.name in r["Documents"]][0]
        raw_bytes = pdf_path.read_bytes()
        spa_doc = parse(raw_bytes, "pdf")
        spa_res = {}
        for mode_label, cmp_flag in (("legacy", False), ("compact", True)):
            if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                raise RuntimeError("Cost cap reached before BLB SPA")
            res, st = _run_with_model(spa_doc, SPA_FIELDS, raw_bytes, "gpt-6-luna", compact=cmp_flag)
            hits = miss = abst = fg = 0
            for f in SPA_FIELDS:
                name = f["name"]
                if name not in SPA_COL_OF:
                    continue
                r = res["fields"].get(name, {})
                val = r.get("value")
                verdict = spa_score_field(name, val, truth[SPA_COL_OF[name]])
                hits += verdict == "HIT"
                miss += verdict == "MISS"
                abst += verdict == "abstain-ok"
                if not _check_exact_grounded(r, spa_doc):
                    fg += 1
            tot = hits + miss + abst
            acc = (hits + abst) / max(tot, 1)
            spa_res[mode_label] = {
                "hits": hits, "abst": abst, "tot": tot, "acc": acc,
                "pt": st["pt"], "ct": st["ct"], "cost": st["cost"], "fg": fg,
            }
            print(
                f"  BLB SPA [{mode_label:7s}]: HIT+abst={hits}+{abst}/{tot} ({acc:.3f}) "
                f"pt={st['pt']} ct={st['ct']} cost=${st['cost']:.5f} fg={fg}",
                flush=True,
            )
        if "legacy" in spa_res and "compact" in spa_res:
            ct_red = 1.0 - spa_res["compact"]["ct"] / max(spa_res["legacy"]["ct"], 1)
            cost_red = 1.0 - spa_res["compact"]["cost"] / max(spa_res["legacy"]["cost"], 1e-9)
            print(f"  BLB SPA DELTA: ct_reduction={ct_red*100:+.1f}% cost_reduction={cost_red*100:+.1f}%", flush=True)
        out_summary["blb_spa"] = spa_res
    else:
        print("  BLB SPA: SKIP (not cached)", flush=True)

    # 1B & 1C. VRDU + Kleister NDA held-out slices (pure llm schema)
    def _eval_schema_ab(label: str, items: list, schema: list[dict], match_fn) -> dict:
        llm_schema = [{**f, "strategy": "llm"} for f in schema]
        keys = [f["name"] for f in llm_schema]
        mode_stats = {}
        for mode_label, cmp_flag in (("legacy", False), ("compact", True)):
            tp = fp = fn = fg = 0
            pt = ct = calls = 0
            cost = 0.0
            for _, doc, raw, gt_map in items:
                if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                    raise RuntimeError(f"Cost cap reached during {label}")
                res, st = _run_with_model(doc, llm_schema, raw, "gpt-6-luna", compact=cmp_flag)
                pt += st["pt"]
                ct += st["ct"]
                calls += st["calls"]
                cost += st["cost"]
                out = res["fields"]
                for k in keys:
                    entry = out.get(k) or {}
                    if not _check_exact_grounded(entry, doc):
                        fg += 1
                    pred = entry.get("value")
                    gts = gt_map.get(k, [])
                    if pred is None and not gts:
                        continue
                    if pred is not None and gts and match_fn(k, str(pred), gts):
                        tp += 1
                    elif pred is not None:
                        fp += 1
                    elif gts:
                        fn += 1
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            n_docs = max(len(items), 1)
            mode_stats[mode_label] = {
                "n_docs": len(items), "micro_f1": f1, "p": p, "r": r,
                "pt": pt, "ct": ct, "calls": calls, "cost": cost, "per_doc": cost / n_docs, "fg": fg,
            }
            print(
                f"  {label:12s} [{mode_label:7s}] (n={len(items)}): F1={f1:.4f} (P={p:.3f} R={r:.3f}) "
                f"pt={pt} ct={ct} (${cost/n_docs:.6f}/doc) fg={fg}",
                flush=True,
            )
        ct_red = 1.0 - mode_stats["compact"]["ct"] / max(mode_stats["legacy"]["ct"], 1)
        cost_red = 1.0 - mode_stats["compact"]["per_doc"] / max(mode_stats["legacy"]["per_doc"], 1e-9)
        print(f"  {label:12s} DELTA: ct_reduction={ct_red*100:+.1f}% cost_reduction={cost_red*100:+.1f}%", flush=True)
        return mode_stats

    try:
        _, vrdu_test, vrdu_match_funcs = _load_vrdu_split(15, n_sub, 42)
        out_summary["vrdu"] = _eval_schema_ab(
            "VRDU_ADBUY", vrdu_test, VRDU_SCHEMA,
            lambda k, p, gts: vrdu_match_value(p, gts, vrdu_match_funcs[k]),
        )
    except Exception as e:
        print(f"  VRDU_ADBUY: SKIP ({e})", flush=True)

    try:
        _, kl_test = _load_kleister_split(15, n_sub, 42)
        out_summary["kleister"] = _eval_schema_ab("KLEISTER_NDA", kl_test, KLEISTER_SCHEMA, _kleister_match)
    except Exception as e:
        print(f"  KLEISTER_NDA: SKIP ({e})", flush=True)

    # 1D. Real-world CUAD Clause-Quoting Schema (5 clause fields on n=15 CUAD docs)
    cuad_csv = Path(CUAD) / "master_clauses.csv"
    if cuad_csv.is_file():
        import re as _re

        clause_cols = [
            ("termination_for_convenience", "Termination For Convenience",
             "quote the exact clause governing termination for convenience without cause, or null"),
            ("anti_assignment", "Anti-Assignment",
             "quote the exact anti-assignment / change-of-control restriction clause, or null"),
            ("cap_on_liability", "Cap On Liability",
             "quote the exact clause limiting aggregate liability / damages cap, or null"),
            ("insurance", "Insurance",
             "quote the exact insurance coverage requirements clause, or null"),
        ]
        cfields = []
        for fname, _, hint in clause_cols:
            cf = next(f for f in CONTRACT_FIELDS if f["name"] == fname)
            cfields.append({
                "name": fname,
                "strategy": "llm",
                "hint": hint,
                "retrieve": list(cf.get("anchors") or [])[:6],
                "clean_context": cf.get("clean_context"),
            })
        for cf in cfields:
            if cf.get("clean_context") is None:
                cf.pop("clean_context", None)

        rows = list(csv.DictReader(open(cuad_csv)))
        seen = {r["Filename"] for r in rows[:12]}
        # Pick 15 contracts with at least 2 of the 4 clause columns populated
        pool = [
            r for r in rows
            if r["Filename"] not in seen
            and sum(1 for _, col, _ in clause_cols if (r.get(col) or "").strip() not in ("", "[]")) >= 2
        ]
        csample = random.Random(19).sample(pool, min(15, len(pool)))
        cdocs = []
        for r in csample:
            doc = load_doc(r["Filename"])
            if doc is not None:
                gt = {}
                for fn, col, _ in clause_cols:
                    raw_c = (r.get(col) or "").strip()
                    if raw_c and raw_c != "[]":
                        gt[fn] = [raw_c]
                cdocs.append((r["Filename"], doc, None, gt))

        def _cuad_clause_match(_k: str, pred: str, gts: list[str]) -> bool:
            def _stems(s: str) -> set[str]:
                return {w[:5] for w in _re.findall(r"[a-z]{5,}", s.lower())}
            vp = _stems(pred)
            for g in gts:
                tg = _stems(g)
                if tg and len(tg & vp) / len(tg) >= 0.45:
                    return True
            return False

        if cdocs:
            out_summary["cuad_clauses"] = _eval_schema_ab("CUAD_CLAUSES", cdocs, cfields, _cuad_clause_match)

    return out_summary


def bench_escalate(*, base_cost: float, max_cost: float, seed: int = 7) -> dict:
    print("\n==================== 2. SURGICAL BIG-TIER ESCALATION & SOL vs ASTRA ====================", flush=True)
    exp_field = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")
    probe_base = _make_llm_probe(exp_field, "expiration_date")
    probe_esc = {**probe_base, "nullable": True}

    rows = list(csv.DictReader(open(os.path.join(CUAD, "master_clauses.csv"))))
    seen = {r["Filename"] for r in rows[:12]} | {
        f for f in os.listdir(os.path.join(CUAD, "full_contract_txt"))
        if f.startswith(("Cybergy", "Euromedia", "Fulucai"))
    }
    pool = [
        r for r in rows
        if r["Filename"] not in seen
        and (r.get("Expiration Date-Answer") or "").strip() not in ("", "[]")
    ]
    sample = random.Random(seed).sample(pool, min(100, len(pool)))

    total = s0_hits = s0_fps = s1_hits = s1_fgs = 0
    luna_cost = 0.0
    luna_calls = 0
    luna_fgs = 0
    candidates: list[dict] = []

    for r in sample:
        exp = (r.get("Expiration Date-Answer") or "").strip()
        if ungradeable(exp):
            continue
        doc = load_doc(r["Filename"])
        if doc is None:
            continue
        total += 1
        exp_vars = _truth_variants(exp)

        res0 = query(doc, [exp_field], None, deep=False, min_confidence="high")["fields"]["expiration_date"]
        v0 = res0.get("value")
        if v0 is not None:
            if any(eval_match("expiration_date", v0, ev) for ev in exp_vars):
                s0_hits += 1
            else:
                s0_fps += 1
            continue

        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            print("ABORT in Stage 1: cost cap reached", flush=True)
            break

        r1, st1 = _run_with_model(doc, [probe_base], None, "gpt-6-luna", compact=False)
        luna_cost += st1["cost"]
        luna_calls += st1["calls"]
        e1 = r1["fields"]["expiration_date"]
        if not _check_exact_grounded(e1, doc):
            s1_fgs += 1
        v1 = e1.get("value")
        l_grd = bool(v1 is not None and e1.get("grounded"))
        l_hit = bool(l_grd and any(eval_match("expiration_date", v1, ev) for ev in exp_vars))
        if l_hit:
            s1_hits += 1

        f_stats = ((r1.get("meta", {}).get("retrieval") or {}).get("fields") or {}).get("expiration_date", {})
        uncertain = _is_uncertain_llm_claim(probe_base, e1)
        has_ev = bool(f_stats.get("has_evidence"))
        best_sc = float(f_stats.get("best_score", 0.0))

        ctx, _ = _targeted_context(doc, [probe_esc], scorer=span_score, radius=300, snap=False, budget=12000, fair=True)
        in_ctx = _clause_present(r.get("Expiration Date") or "", ctx)

        # Evaluate Sol vs Astra on Stage 1 misses + uncertain hits that have retrieval evidence
        if (not l_hit) or uncertain:
            candidates.append({
                "fname": r["Filename"],
                "doc": doc,
                "exp": exp,
                "exp_vars": exp_vars,
                "l_hit": l_hit,
                "l_grd": l_grd,
                "uncertain": uncertain,
                "has_ev": has_ev,
                "best_sc": best_sc,
                "in_ctx": in_ctx,
                "v1": v1,
            })

    # Score Sol vs Astra head-to-head on candidates passing evidence check (plus track WIN_MISS skips)
    sol_fgs = astra_fgs = 0
    for c in candidates:
        if not c["has_ev"]:
            c["sol_ok"] = False
            c["ast_ok"] = False
            c["sol_cost"] = 0.0
            c["ast_cost"] = 0.0
            c["sol_grd"] = False
            c["ast_grd"] = False
            continue
        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            print("ABORT in Stage 2: cost cap reached", flush=True)
            c["sol_ok"] = False
            c["ast_ok"] = False
            c["sol_cost"] = 0.0
            c["ast_cost"] = 0.0
            c["sol_grd"] = False
            c["ast_grd"] = False
            continue
        r_s, st_s = _run_with_model(c["doc"], [probe_esc], None, "gpt-6.2-sol", compact=False)
        e_s = r_s["fields"]["expiration_date"]
        if not _check_exact_grounded(e_s, c["doc"]):
            sol_fgs += 1
        vs = e_s.get("value")
        c["sol_grd"] = bool(vs is not None and e_s.get("grounded"))
        c["sol_ok"] = bool(c["sol_grd"] and any(eval_match("expiration_date", vs, ev) for ev in c["exp_vars"]))
        c["sol_cost"] = st_s["cost"]

        if (costs.total()["cost_usd"] - base_cost) >= max_cost:
            print("ABORT mid Stage 2 (Astra): cost cap reached", flush=True)
            c["ast_ok"] = False
            c["ast_cost"] = 0.0
            c["ast_grd"] = False
            continue
        r_a, st_a = _run_with_model(c["doc"], [probe_esc], None, "gpt-6.2-astra", compact=False)
        e_a = r_a["fields"]["expiration_date"]
        if not _check_exact_grounded(e_a, c["doc"]):
            astra_fgs += 1
        va = e_a.get("value")
        c["ast_grd"] = bool(va is not None and e_a.get("grounded"))
        c["ast_ok"] = bool(c["ast_grd"] and any(eval_match("expiration_date", va, ev) for ev in c["exp_vars"]))
        c["ast_cost"] = st_a["cost"]

        print(
            f"  | {c['fname'][:34]:34s} | sc={c['best_sc']:5.1f} in={int(c['in_ctx'])} "
            f"l_ok={int(c['l_hit'])} unc={int(c['uncertain'])} | "
            f"luna={str(c['v1'])[:14]:14s} | "
            f"sol={int(c['sol_ok'])}:${c['sol_cost']:.4f} ast={int(c['ast_ok'])}:${c['ast_cost']:.4f} |",
            flush=True,
        )

    base_hits = s0_hits + s1_hits
    print(f"\n  Stage 0 ($0): {s0_hits}/{total} (fps={s0_fps})", flush=True)
    print(
        f"  Stage 0+1 ($0->luna): {base_hits}/{total} ({base_hits/max(total,1)*100:.1f}%) "
        f"calls={luna_calls} cost=${luna_cost:.5f} (${luna_cost/max(total,1):.6f}/doc) fg={s1_fgs}",
        flush=True,
    )

    policies = [
        ("miss_only (has_ev & !l_grd)", lambda c: c["has_ev"] and not c["l_grd"]),
        ("surgical_hi (has_ev & (!l_grd | (unc & sc>=40)))", lambda c: c["has_ev"] and ((not c["l_grd"]) or (c["uncertain"] and c["best_sc"] >= 40.0))),
        ("uncertain_all (has_ev & unc)", lambda c: c["has_ev"] and c["uncertain"]),
    ]
    pareto_rows = []
    for pname, pred_fn in policies:
        sub = [c for c in candidates if pred_fn(c)]
        esc_rate = len(sub) / max(total, 1)
        for mlabel, ok_key, grd_key, c_key in (
            ("gpt-6.2-sol", "sol_ok", "sol_grd", "sol_cost"),
            ("gpt-6.2-astra", "ast_ok", "ast_grd", "ast_cost"),
        ):
            # If big tier ran: if l_hit was True and big grounded a wrong answer, does it replace?
            # In miss_only, l_grd is False so l_hit is False. In uncertain, big updates grounded answers if grounded!
            new_hits = 0
            lost_hits = 0
            for c in sub:
                if c["l_hit"]:
                    if c.get(grd_key) and not c.get(ok_key):
                        lost_hits += 1
                else:
                    if c.get(ok_key):
                        new_hits += 1
            tot_hits = base_hits + new_hits - lost_hits
            tot_cost = luna_cost + sum(c.get(c_key, 0.0) for c in sub)
            pareto_rows.append({
                "policy": pname, "model": mlabel, "esc_n": len(sub), "esc_rate": esc_rate,
                "hits": tot_hits, "total": total, "acc": tot_hits / max(total, 1),
                "net_gain": new_hits - lost_hits, "cost": tot_cost, "per_doc": tot_cost / max(total, 1),
            })
            print(
                f"  [{pname}] -> {mlabel:13s}: hits={tot_hits}/{total} ({tot_hits/max(total,1)*100:.1f}%) "
                f"esc={len(sub)}/{total} ({esc_rate*100:.1f}%) net={new_hits - lost_hits:+d} "
                f"blended=${tot_cost/max(total,1):.6f}/doc",
                flush=True,
            )

    # Probe 5 hard BLB SPA multi-clause fields with Sol vs Astra under compact=True
    from score_spa import COL_OF as SPA_COL_OF, CSV as SPA_CSV, DOC as SPA_DOC, score_field as spa_score_field  # noqa: E402
    from spa_adapter import SPA_FIELDS  # noqa: E402

    hard_names = ("closing_deliverables", "conditions_precedent", "termination_buyer", "termination_seller", "fees_expenses")
    hard_fields = [f for f in SPA_FIELDS if f["name"] in hard_names]
    pdf_path = Path(SPA_DOC)
    if pdf_path.is_file() and Path(SPA_CSV).is_file() and (costs.total()["cost_usd"] - base_cost) < max_cost:
        truth = [r for r in csv.DictReader(open(SPA_CSV)) if pdf_path.name in r["Documents"]][0]
        raw_bytes = pdf_path.read_bytes()
        spa_doc = parse(raw_bytes, "pdf")
        print("\n  BLB SPA 5-hard-clause probe (compact=True):", flush=True)
        for bm in ("gpt-6.2-sol", "gpt-6.2-astra"):
            r_b, st_b = _run_with_model(spa_doc, hard_fields, raw_bytes, bm, compact=True)
            bh = bfg = 0
            for f in hard_fields:
                ent = r_b["fields"].get(f["name"], {})
                if not _check_exact_grounded(ent, spa_doc):
                    bfg += 1
                if spa_score_field(f["name"], ent.get("value"), truth[SPA_COL_OF[f["name"]]]) == "HIT":
                    bh += 1
            print(f"    {bm:13s}: {bh}/5 HITs ct={st_b['ct']} cost=${st_b['cost']:.5f} fg={bfg}", flush=True)

    return {
        "total": total, "s0_hits": s0_hits, "s1_hits": s1_hits, "base_hits": base_hits,
        "luna_cost": luna_cost, "sol_fgs": sol_fgs, "astra_fgs": astra_fgs, "pareto": pareto_rows,
    }


def bench_nli(*, base_cost: float, max_cost: float) -> dict:
    print("\n==================== 3. OPT-IN SEMANTIC NLI (ContractNLI 60+60) ====================", flush=True)
    data = cnli_data()
    labels = {k: v["hypothesis"] for k, v in data["labels"].items()}
    rng = random.Random(7)

    pos_ok = pos_tot = fa = ctrl_tot = fg = 0
    idx0 = len(costs.LEDGER)
    per_hyp: dict = {}

    for hid, (base_field, pol_fn) in HYP_SPECS.items():
        field = {**base_field, "hint": labels.get(hid, base_field["name"])}
        ent, con = [], []
        for d in data["documents"]:
            txt, spans = d["text"], d["spans"]
            ann = d["annotation_sets"][0]["annotations"][hid]
            sids = ann.get("spans", [])
            if not sids:
                continue
            frag = "\n".join(txt[spans[i][0]:spans[i][1]].strip() for i in sids).strip()
            if len(frag) < 20:
                continue
            if ann["choice"] == "Entailment":
                ent.append(frag)
            elif ann["choice"] == "Contradiction":
                con.append(frag)
        rng.shuffle(ent)
        rng.shuffle(con)

        h_pos = h_fa = 0
        for i in range(15):
            if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                raise RuntimeError("Cost cap reached during ContractNLI")
            t1, t2 = ent[i % len(ent)], con[i % len(con)]
            docs = [cnli_doc(t1), cnli_doc(t2)]
            res = detect_contradictions(docs, field, roles=["peer", "peer"], polarity=pol_fn, deep=True)
            if res.get("contradiction"):
                for alt in res.get("alternatives", []):
                    if not grounding.locate(alt["verbatim"], docs[alt["doc"]].pages, exact=True):
                        fg += 1
            hit = bool(res.get("contradiction") and res.get("abstained") and res.get("value") is None)
            pos_tot += 1
            if hit:
                pos_ok += 1
                h_pos += 1

        for i in range(15):
            if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                raise RuntimeError("Cost cap reached during ContractNLI ctrl")
            pool = ent if i < 8 else con
            ia = (i * 2) % len(pool)
            ib = (i * 2 + 1) % len(pool)
            if ia == ib:
                ib = (ia + 1) % len(pool)
            docs = [cnli_doc(pool[ia]), cnli_doc(pool[ib])]
            res = detect_contradictions(docs, field, roles=["peer", "peer"], polarity=pol_fn, deep=True)
            is_fa = bool(res.get("contradiction") or res.get("abstained"))
            ctrl_tot += 1
            if is_fa:
                fa += 1
                h_fa += 1
        per_hyp[hid] = {"pos": f"{h_pos}/15", "fa": f"{h_fa}/15"}
        print(f"  {hid:<8}: abstain={h_pos}/15 FA={h_fa}/15", flush=True)

    st = _ledger_slice(idx0)
    per_pair = st["cost"] / max(pos_tot + ctrl_tot, 1)
    print(
        f"  CONTRACTNLI deep=True (n={pos_tot}+{ctrl_tot}): "
        f"abstain={pos_ok}/{pos_tot} ({pos_ok/max(pos_tot,1):.4f}) "
        f"FA={fa}/{ctrl_tot} ({fa/max(ctrl_tot,1):.4f}) "
        f"calls={st['calls']} cost=${st['cost']:.5f} (${per_pair:.6f}/pair) fg={fg}",
        flush=True,
    )

    # Also verify samples/contested_corpus (30+20) keeps 30/30 abstain and <= 5% FA under deep=True
    c_manifest = Path("samples/contested_corpus/contested_corpus.jsonl")
    c_pos = c_pos_tot = c_fa = c_ctrl_tot = c_fg = 0
    if c_manifest.is_file():
        c_rows = [json.loads(ln) for ln in c_manifest.read_text().splitlines() if ln.strip()]
        for cr in c_rows:
            if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                break
            cf = CONTESTED_FIELDS[cr["field"]]
            cdocs = [contested_load(d["pdf"]) for d in cr["docs"]]
            croles = [d["role"] for d in cr["docs"]]
            cres = detect_contradictions(cdocs, cf, roles=croles, deep=True)
            if cres.get("contradiction"):
                for alt in cres.get("alternatives") or []:
                    di = alt.get("doc")
                    if di is None or not grounding.locate(alt.get("verbatim") or "", cdocs[di].pages, exact=True):
                        c_fg += 1
            if cr["contradiction"]:
                c_pos_tot += 1
                if cres.get("contradiction") and cres.get("abstained") and cres.get("value") is None:
                    c_pos += 1
            else:
                c_ctrl_tot += 1
                if cres.get("contradiction") or cres.get("abstained"):
                    c_fa += 1
        print(
            f"  CONTESTED_CORPUS deep=True (n={c_pos_tot}+{c_ctrl_tot}): "
            f"abstain={c_pos}/{c_pos_tot} FA={c_fa}/{c_ctrl_tot} fg={c_fg}",
            flush=True,
        )

    return {
        "pos_ok": pos_ok, "pos_tot": pos_tot, "fa": fa, "ctrl_tot": ctrl_tot,
        "cost": st["cost"], "per_pair": per_pair, "fg": fg, "per_hyp": per_hyp,
        "contested_deep": {"pos": c_pos, "pos_tot": c_pos_tot, "fa": c_fa, "ctrl_tot": c_ctrl_tot, "fg": c_fg},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["all", "compress", "escalate", "nli"], default="all")
    ap.add_argument("--max-cost", type=float, default=1.50)
    args = ap.parse_args()

    if not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        _load_dotenv()

    base_cost = costs.total()["cost_usd"]
    if args.section in ("all", "compress"):
        bench_compress(base_cost=base_cost, max_cost=args.max_cost)
    if args.section in ("all", "escalate"):
        bench_escalate(base_cost=base_cost, max_cost=args.max_cost)
    if args.section in ("all", "nli"):
        bench_nli(base_cost=base_cost, max_cost=args.max_cost)

    tot_spent = costs.total()["cost_usd"] - base_cost
    print(f"\nTotal Leg 15 eval spend: ${tot_spent:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
