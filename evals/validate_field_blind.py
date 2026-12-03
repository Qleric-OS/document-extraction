"""Blind field validation on unseen CUAD docs, keyless.

Same protocol as the original law validator, parameterized by field:
sampling (seed, exclusions), txt/PDF assembly, mechanism attribution.

Modes:
  value  - compare extracted value to truth with evals.match (law-style)
  flag   - truth is Yes/No; hit iff (value found) == (truth Yes)

Usage:
  python3 evals/validate_field_blind.py governing_law "Governing Law-Answer" 100 7
  python3 evals/validate_field_blind.py termination_for_convenience "Termination For Convenience-Answer" 100 7 --flag
"""
from __future__ import annotations

import ast
import csv
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qleric import costs, grounding, parse, query  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.span.scoring import score  # noqa: E402
from evals.eval import match  # noqa: E402

CUAD = os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1"))


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _make_llm_probe(field: dict, field_name: str) -> dict:
    if field.get("strategy", "llm") == "llm":
        return field
    probe = {
        "name": field["name"],
        "strategy": "llm",
        "hint": (
            f"{field.get('hint', field_name)}. Return the exact expiration date "
            "(or 'perpetual' if indefinite/until terminated) if stated or directly "
            "computable from the term clause, else null."
            if field_name == "expiration_date"
            else f"{field.get('hint', field_name)}. Return the exact scalar value if stated, else null."
        ),
        "retrieve": list(dict.fromkeys(
            list(field.get("retrieve") or [])
            + list(field.get("anchors") or [])
            + (["initial term", "term of this agreement", "commence", "effective date"]
               if field_name == "expiration_date" else [])
        )),
    }
    if field.get("clean_context"):
        probe["clean_context"] = field["clean_context"]
    return probe


def _clause_present(raw_clause: str, ctx: str) -> bool:
    clauses = _truth_variants(raw_clause) if raw_clause.strip() else []
    if not clauses:
        return True
    norm_ctx = " ".join(ctx.lower().split())
    ctx_words = set(re.findall(r"[a-z0-9]{4,}", norm_ctx))
    for c in clauses:
        nc = " ".join(c.lower().split())
        if nc[:60] and nc[:60] in norm_ctx:
            return True
        words = re.findall(r"[a-z0-9]{4,}", nc)
        if words and sum(1 for w in words if w in ctx_words) / len(words) >= 0.70:
            return True
    return False


def _require_cuad() -> None:
    if not os.path.isdir(CUAD):
        print(f"CUAD corpus not found at {CUAD}. Set CUAD_DIR to a CUAD_v1 checkout to run blind validation.")
        raise SystemExit(2)


def load_doc(relpath: str) -> Document | None:
    txtdir = os.path.join(CUAD, "full_contract_txt")
    stem = relpath.rsplit(".", 1)[0]
    exact = stem + ".txt"
    if exact in os.listdir(txtdir):
        parts = [exact]
    else:
        parts = sorted(f for f in os.listdir(txtdir) if f.startswith(stem))
    if parts:  # one txt (or several parts): assemble in order, track pages
        pages = []
        for p in parts:
            with open(os.path.join(txtdir, p), "rb") as fh:
                t = fh.read().decode("utf-8", "replace")
            pages.append(Page(number=len(pages) + 1, text=t))
        return Document(format="TXT", pages=pages)
    pdfdir = os.path.join(CUAD, "full_contract_pdf")
    cand = next((f for f in os.listdir(pdfdir) if f.startswith(stem[:30])), None)
    if not cand:
        return None
    with open(os.path.join(pdfdir, cand), "rb") as fh:
        data = fh.read()
    ext = "pdf" if cand.lower().endswith(".pdf") else "txt"
    try:
        return parse(data, ext)  # type: ignore[arg-type]
    except ValueError:
        return Document(format="TXT", pages=[Page(number=1, text=data.decode("utf-8", "replace"))])


def ungradeable(exp: str) -> bool:
    return (not exp or "[]" in exp or "[*" in exp or "WHICH" in exp.upper()
            or "_" in exp or "[●]" in exp or exp.lstrip().startswith(","))


def _truth_variants(exp: str) -> list[str]:
    """CUAD date columns store alternative phrasings as a list literal
    ("['8th day of May 2014', 'May 8, 2014']"). A hit on any variant counts."""
    exp = exp.strip()
    if exp.startswith("[") and exp.endswith("]"):
        try:
            import ast as _ast
            vals = _ast.literal_eval(exp)
            if isinstance(vals, list):
                return [str(v).strip() for v in vals if str(v).strip()]
        except (ValueError, SyntaxError):
            pass
    return [exp]


def main(field_name: str, column: str, n: int = 20, seed: int = 7, flag: bool = False,
         expect_null: bool = False, deep: bool = False, only_misses: bool = False,
         max_cost: float = 0.10, min_confidence: str = "low", auto_route: bool = False) -> None:
    _require_cuad()
    if (deep or auto_route) and not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
                                     or os.getenv("ANTHROPIC_API_KEY")):
        _load_dotenv()
    field = next(f for f in CONTRACT_FIELDS if f["name"] == field_name)
    probe = _make_llm_probe(field, field_name) if deep else None
    clause_col = column[:-7] if column.endswith("-Answer") else column
    rows = list(csv.DictReader(open(os.path.join(CUAD, "master_clauses.csv"))))
    seen_files = {r["Filename"] for r in rows[:12]}
    # individually debugged during development
    txtdir0 = os.path.join(CUAD, "full_contract_txt")
    seen_files |= {f for f in os.listdir(txtdir0)
                   if f.startswith(("Cybergy", "Euromedia", "Fulucai"))}
    pool = [r for r in rows
            if r["Filename"] not in seen_files
            and ((r.get(column) or "").strip() or expect_null)
            and (r.get(column) or "").strip() != "[]"]
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))
    print(f"pool={len(pool)} sampled={len(sample)} (seed {seed})")
    print()
    print("| doc | expected | got | grounded | method |")
    print("|---|---|---|---|---|")
    hits = total = skipped = claimed = 0
    tp = fp = tn = fn = 0
    llm_calls = 0
    conf_counts: dict[str, int] = {}
    methods: dict[str, int] = {}
    probe_buckets: dict[str, int] = {}
    probe_rows: list[tuple[str, str, str, str, str]] = []
    false_grounds = 0
    budget_stopped = False
    for r in sample:
        exp = (r.get(column) or "").strip()
        if not exp and expect_null:
            pass  # empty truth means no such clause: null is the right answer
        elif ungradeable(exp):
            skipped += 1
            continue  # redacted / template-variable truth: ungradeable
        doc = load_doc(r["Filename"])
        if doc is None:
            print(f"  SKIP {r['Filename'][:40]} (no text or pdf)")
            skipped += 1
            continue
        os.environ["QLERIC_DEBUG"] = "1"
        use_deep = False
        if auto_route and costs.total()["cost_usd"] < max_cost:
            use_deep = True
        elif auto_route:
            budget_stopped = True
        prev_calls = costs.total()["calls"]
        res = query(doc, [field], None, deep=use_deep, min_confidence=min_confidence)
        if costs.total()["calls"] > prev_calls:
            llm_calls += 1
        got = res["fields"].get(field_name) or {}
        val = got.get("value")
        conf = got.get("confidence", "none")
        conf_counts[conf] = conf_counts.get(conf, 0) + 1
        if auto_route and val is not None:
            gverb = got.get("verbatim") or ""
            parts = [p.strip() for p in gverb.split(" ; ") if p.strip()]
            use_exact = str(got.get("source", "")).startswith("llm")
            exact_ok = bool(parts) and (
                bool(grounding.locate(gverb, doc.pages, exact=use_exact))
                or all(grounding.locate(p, doc.pages, exact=use_exact) for p in parts)
            )
            if not got.get("grounded") or not exact_ok:
                false_grounds += 1
        if val is not None:
            claimed += 1
        if not exp and expect_null:
            hit = val is None
        elif flag:
            found = val is not None
            want = exp.lower() == "yes"
            hit = found == want
            tp += found and want
            fp += found and not want
            tn += (not found) and (not want)
            fn += (not found) and want
        else:
            exp_variants = _truth_variants(exp)
            hit = any(match(field_name, val, e) for e in exp_variants)
        total += 1
        hits += hit
        mech = ",".join(res.get("meta", {}).get("debug", {}).get("mechanisms", {}).get(field_name, []))
        method = ("resolve:" if got.get("resolved_reference") else "") + (mech or got.get("source", "null"))
        methods[method] = methods.get(method, 0) + 1
        mark = "Y" if hit else "n"
        flat = str(val).replace(chr(10), " ")[:28]
        print(f"| {r['Filename'][:38]} | {exp[:28]} | "
              f"{flat} | {mark} | {method} |")
        if deep and probe is not None and (not only_misses or not hit):
            if costs.total()["cost_usd"] >= max_cost:
                budget_stopped = True
                continue
            ctx, _ = _targeted_context(doc, [probe], scorer=score, radius=300,
                                       snap=False, budget=12000, fair=True)
            in_ctx = _clause_present(r.get(clause_col) or "", ctx)
            lres = query(doc, [probe], None, deep=True)
            lgot = lres["fields"].get(field_name) or {}
            lval = lgot.get("value")
            lverb = lgot.get("verbatim") or ""
            if lval is not None:
                parts = [p.strip() for p in lverb.split(" ; ") if p.strip()]
                exact_ok = bool(parts) and (
                    bool(grounding.locate(lverb, doc.pages, exact=True))
                    or all(grounding.locate(p, doc.pages, exact=True) for p in parts)
                )
                if not lgot.get("grounded") or not exact_ok:
                    false_grounds += 1
                    print(f"  [FALSE_GROUND] {r['Filename'][:36]} grounded={lgot.get('grounded')} v={lverb!r}")
            if not exp and expect_null:
                lhit = lval is None
            elif flag:
                lhit = (lval is not None) == (exp.lower() == "yes")
            else:
                lhit = any(match(field_name, lval, e) for e in _truth_variants(exp))
            if lhit and (lval is None or lgot.get("grounded")):
                bucket = "LLM_HIT"
            elif not in_ctx:
                bucket = "WIN_MISS"
            elif lval is None or (val is not None and lval is not None and match(field_name, lval, str(val))):
                bucket = "AGREE_LOCAL_OR_NULL"
            else:
                bucket = "LLM_WRONG_IN_CTX"
            probe_buckets[bucket] = probe_buckets.get(bucket, 0) + 1
            probe_rows.append((r["Filename"][:36], bucket, exp[:22], str(val)[:20], str(lval)[:22]))
    print()
    print(f"BLIND {field_name}: {hits}/{total} = {hits/max(total,1):.2f} "
          f"(skipped={skipped}), methods={methods}")
    if min_confidence != "low" or auto_route:
        prec = hits / max(claimed, 1)
        fp_cnt = claimed - hits
        c_tot = costs.total()
        cost_usd = c_tot.get("cost_usd", 0.0)
        print(
            f"ROUTER min_confidence={min_confidence} auto_route={auto_route}: "
            f"claimed={claimed}/{total} precision={hits}/{claimed}={prec:.2f} fp={fp_cnt} "
            f"llm_calls={llm_calls}/{total} ({llm_calls/max(total,1):.2%}) "
            f"false_grounds={false_grounds} budget_stopped={budget_stopped} "
            f"cost=${cost_usd:.6f} (${cost_usd/max(total,1):.6f}/doc) conf={conf_counts}"
        )
    if flag:
        print(f"confusion: TP={tp} FP={fp} TN={tn} FN={fn}")
    if deep:
        print()
        print("### Priced Probe Partition")
        for fn_s, bkt, e_s, lv_s, llm_s in probe_rows:
            print(f"| {fn_s:36s} | {bkt:20s} | exp={e_s:22s} | local={lv_s:20s} | llm={llm_s:22s} |")
        c = costs.total()
        print(f"PROBE buckets={probe_buckets} false_grounds={false_grounds} "
              f"budget_stopped={budget_stopped} cost={c}")


if __name__ == "__main__":
    raw_args = sys.argv[1:]
    max_cost = 0.10
    min_confidence = "low"
    clean_args = []
    i = 0
    while i < len(raw_args):
        if raw_args[i] == "--max-cost" and i + 1 < len(raw_args):
            max_cost = float(raw_args[i + 1])
            i += 2
            continue
        if raw_args[i] == "--min-confidence" and i + 1 < len(raw_args):
            min_confidence = raw_args[i + 1]
            i += 2
            continue
        if raw_args[i] in ("--flag", "--expect-null", "--deep", "--only-misses", "--auto-route"):
            i += 1
            continue
        clean_args.append(raw_args[i])
        i += 1
    _field = clean_args[0] if len(clean_args) > 0 else "governing_law"
    _column = clean_args[1] if len(clean_args) > 1 else "Governing Law-Answer"
    _n = int(clean_args[2]) if len(clean_args) > 2 else 20
    _seed = int(clean_args[3]) if len(clean_args) > 3 else 7
    main(_field, _column, _n, _seed, flag="--flag" in raw_args,
         expect_null="--expect-null" in raw_args,
         deep="--deep" in raw_args,
         only_misses="--only-misses" in raw_args,
         max_cost=max_cost,
         min_confidence=min_confidence,
         auto_route="--auto-route" in raw_args)
