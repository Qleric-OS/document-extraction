"""Leg 11 evaluation harness: MMLongBench-Doc retrieval, AzulSa 111pp lazy speedup, CUAD expiration_date."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval import match  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from evals.validate_field_blind import (  # noqa: E402
    CUAD,
    _clause_present,
    _make_llm_probe,
    _truth_variants,
    load_doc,
    ungradeable,
)
from qleric import costs, parse, query  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.span.scoring import score  # noqa: E402

MM_DIR = Path(os.getenv("MMLONGBENCH_DIR", "/tmp/mmlongbench"))
_PAGE_RE = re.compile(r"\[Page\s+(\d+)\]")


def eval_mmlongbench() -> dict | None:
    parquet = MM_DIR / "train.parquet"
    docs_dir = MM_DIR / "documents"
    if not (parquet.is_file() and docs_dir.is_dir()):
        print("MMLongBench-Doc: SKIP (cached dataset not present at /tmp/mmlongbench)")
        return None
    try:
        import pandas as pd
    except ImportError:
        print("MMLongBench-Doc: SKIP (pandas not installed)")
        return None

    df = pd.read_parquet(parquet)
    avail = set(os.listdir(docs_dir))
    sub = df[
        df["doc_id"].isin(avail)
        & df["evidence_sources"].apply(lambda x: "text" in str(x) or "table" in str(x) or "layout" in str(x))
    ].head(75)
    doc_cache: dict[str, object] = {}
    flat_pg = struct_pg = pg_den = 0
    flat_ans = struct_ans = ans_den = 0
    flat_chars = struct_chars = n_eval = 0

    for _, row in sub.iterrows():
        pdf_path = docs_dir / str(row["doc_id"])
        if not pdf_path.is_file():
            continue
        if row["doc_id"] not in doc_cache:
            try:
                doc_cache[row["doc_id"]] = parse(pdf_path.read_bytes(), "pdf")
            except Exception:
                doc_cache[row["doc_id"]] = None
        doc = doc_cache[row["doc_id"]]
        if doc is None:
            continue
        q = str(row["question"])
        keys = [w.strip("?.,:;\"'()[]") for w in q.split() if len(w.strip("?.,:;\"'()[]")) >= 4]
        probe = {"name": "q", "strategy": "llm", "retrieve": keys[:8] or [q]}
        ctx_flat, _ = _targeted_context(doc, [probe], scorer=score, radius=300, snap=False, budget=10500, fair=False, structural=False)
        ctx_struct, _ = _targeted_context(doc, [probe], scorer=score, radius=300, snap=True, budget=10500, fair=True, structural=True)
        flat_chars += len(ctx_flat)
        struct_chars += len(ctx_struct)
        n_eval += 1

        ev_pages = row.get("evidence_pages")
        if hasattr(ev_pages, "tolist"):
            ev_pages = ev_pages.tolist()
        elif isinstance(ev_pages, str):
            try:
                ev_pages = json.loads(ev_pages)
            except Exception:
                ev_pages = []
        if ev_pages:
            ev_set = {int(p) for p in ev_pages}
            p_flat = {int(m) for m in _PAGE_RE.findall(ctx_flat)}
            p_struct = {int(m) for m in _PAGE_RE.findall(ctx_struct)}
            pg_den += 1
            if ev_set & p_flat:
                flat_pg += 1
            if ev_set & p_struct:
                struct_pg += 1

        ans = str(row.get("answer") or "").strip()
        if ans and ans.lower() not in ("not answerable", "unanswerable", "none") and len(ans) <= 80:
            ans_den += 1
            alow = " ".join(ans.lower().split())
            if alow in " ".join(ctx_flat.lower().split()):
                flat_ans += 1
            if alow in " ".join(ctx_struct.lower().split()):
                struct_ans += 1

    print(
        f"MMLongBench-Doc (n={n_eval}): "
        f"page_recall flat={flat_pg}/{pg_den} ({flat_pg/max(pg_den,1):.3f}) -> "
        f"struct={struct_pg}/{pg_den} ({struct_pg/max(pg_den,1):.3f}) "
        f"[{(struct_pg - flat_pg)/max(pg_den,1)*100:+.1f} pts]; "
        f"ans_recall {flat_ans}/{ans_den} -> {struct_ans}/{ans_den}; "
        f"avg_chars {flat_chars//max(n_eval,1)} -> {struct_chars//max(n_eval,1)}"
    )
    return {
        "n": n_eval,
        "flat_pg": flat_pg,
        "struct_pg": struct_pg,
        "pg_den": pg_den,
        "flat_ans": flat_ans,
        "struct_ans": struct_ans,
        "ans_den": ans_den,
    }


def eval_azulsa() -> dict | None:
    p111 = Path(CUAD) / "full_contract_pdf/Part_I/Maintenance/AzulSa_20170303_F-1A_EX-10.3_9943903_EX-10.3_Maintenance Agreement1.pdf"
    if not p111.is_file():
        print(f"AzulSa 111pp: SKIP ({p111} not found)")
        return None
    raw = p111.read_bytes()
    f10 = CONTRACT_FIELDS[:10]
    t0 = time.perf_counter()
    de = parse(raw, "pdf", lazy=False)
    t1 = time.perf_counter()
    re_ = query(de, f10, raw, deep=False)
    t2 = time.perf_counter()

    dl = parse(raw, "pdf", lazy=True)
    t3 = time.perf_counter()
    rl = query(dl, f10, raw, deep=False)
    t4 = time.perf_counter()

    eager_ms = (t2 - t0) * 1000.0
    lazy_ms = (t4 - t2) * 1000.0
    speedup = eager_ms / max(lazy_ms, 1e-6)
    diffs = [
        f["name"]
        for f in f10
        if (
            re_["fields"][f["name"]].get("value"),
            re_["fields"][f["name"]].get("verbatim"),
            re_["fields"][f["name"]].get("page_number"),
            re_["fields"][f["name"]].get("bbox"),
        )
        != (
            rl["fields"][f["name"]].get("value"),
            rl["fields"][f["name"]].get("verbatim"),
            rl["fields"][f["name"]].get("page_number"),
            rl["fields"][f["name"]].get("bbox"),
        )
    ]
    print(
        f"AzulSa 111pp (10 fields): Eager parse={(t1-t0)*1000:.0f}ms query={(t2-t1)*1000:.0f}ms total={eager_ms:.0f}ms | "
        f"Lazy parse={(t3-t2)*1000:.0f}ms query={(t4-t3)*1000:.0f}ms total={lazy_ms:.0f}ms | "
        f"speedup={speedup:.2f}x diffs={len(diffs)}"
    )
    return {"eager_ms": eager_ms, "lazy_ms": lazy_ms, "speedup": speedup, "diffs": diffs}


def eval_cuad_expiration(*, priced: bool, n: int = 100, seed: int = 7, max_cost: float = 0.05) -> dict | None:
    if not Path(CUAD).is_dir():
        print(f"CUAD expiration_date: SKIP ({CUAD} not found)")
        return None
    if priced and not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")):
        _load_dotenv()

    exp_field = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")
    probe = _make_llm_probe(exp_field, "expiration_date")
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
    sample = random.Random(seed).sample(pool, min(n, len(pool)))

    base_cost = costs.total()["cost_usd"]
    total = s0_hits = s0_fps = win_miss = s1_hits = s1_fgs = 0
    prev_model = os.environ.get("MODEL")
    try:
        for r in sample:
            exp = (r.get("Expiration Date-Answer") or "").strip()
            if ungradeable(exp):
                continue
            doc = load_doc(r["Filename"])
            if doc is None:
                continue
            total += 1
            vars_ = _truth_variants(exp)
            res0 = query(doc, [exp_field], None, deep=False, min_confidence="high")["fields"]["expiration_date"]
            v0 = res0.get("value")
            if v0 is not None:
                if any(match("expiration_date", v0, vr) for vr in vars_):
                    s0_hits += 1
                else:
                    s0_fps += 1
                continue

            ctx, _ = _targeted_context(doc, [probe], scorer=score, radius=300, snap=False, budget=12000, fair=True)
            if not _clause_present(r.get("Expiration Date") or "", ctx):
                win_miss += 1

            if priced:
                if (costs.total()["cost_usd"] - base_cost) >= max_cost:
                    print(f"ABORT priced stage: max_cost ${max_cost:.2f} reached", flush=True)
                    break
                os.environ["MODEL"] = "gpt-6-luna"
                res1 = query(doc, [probe], None, deep=True)["fields"]["expiration_date"]
                if not _check_exact_grounded(res1, doc):
                    s1_fgs += 1
                v1 = res1.get("value")
                if v1 is not None and res1.get("grounded") and any(match("expiration_date", v1, vr) for vr in vars_):
                    s1_hits += 1
    finally:
        if prev_model is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev_model

    spent = costs.total()["cost_usd"] - base_cost
    comb_hits = s0_hits + s1_hits
    per_doc = spent / max(total, 1)
    print(
        f"CUAD expiration_date (n={total}): Stage0 hits={s0_hits}/{total} s0_fps={s0_fps} win_miss={win_miss}"
        + (
            f" | $0->gpt-6-luna: {comb_hits}/{total} ({comb_hits/max(total,1)*100:.1f}%) "
            f"fg={s1_fgs} cost=${spent:.5f} (${per_doc:.5f}/doc)"
            if priced else ""
        )
    )
    return {
        "total": total,
        "s0_hits": s0_hits,
        "s0_fps": s0_fps,
        "win_miss": win_miss,
        "combined_hits": comb_hits,
        "false_grounds": s1_fgs,
        "cost_usd": spent,
        "per_doc_usd": per_doc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true")
    ap.add_argument("--max-cost", type=float, default=0.05)
    args = ap.parse_args()
    eval_mmlongbench()
    eval_azulsa()
    eval_cuad_expiration(priced=args.priced, max_cost=args.max_cost)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
