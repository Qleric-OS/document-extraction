"""Retrieval bench: window scoring cost + T0 meter time. A meter, not a test.

Usage: python3 evals/bench_retrieval.py
Baseline (2026-11-26, this machine): T0 meter ~0.4s for 24 docs;
dense 61-page probe ~1.0s end-to-end (parse + retrieval), of which
_targeted_context ~50ms (fuzzy scoring is noise next to parse).
"""
from __future__ import annotations

import ast
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


_LONG_DOC_COLUMNS = [
    ("termination_for_convenience", "Termination For Convenience"),
    ("renewal_term", "Renewal Term"),
    ("notice_period_to_terminate_renewal", "Notice Period To Terminate Renewal"),
    ("non_compete", "Non-Compete"),
    ("no_solicit_employees", "No-Solicit Of Employees"),
    ("no_solicit_customers", "No-Solicit Of Customers"),
    ("exclusivity", "Exclusivity"),
    ("anti_assignment", "Anti-Assignment"),
    ("cap_on_liability", "Cap On Liability"),
    ("insurance", "Insurance"),
]


def _parse_clauses(raw: str | None) -> list[str]:
    s = (raw or "").strip()
    if not s or s == "[]":
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            vals = ast.literal_eval(s)
            if isinstance(vals, list):
                return [str(v).strip() for v in vals if str(v).strip()]
        except (ValueError, SyntaxError):
            pass
    return [s]


def _load_cuad_paged(cuad: Path, filename: str, pdf_index: dict[str, Path] | None = None):
    """Load CUAD doc via native PDF when available, else chunk txt into ~3k-char pages."""
    from qleric import parse
    from qleric.documents import Document, Page

    stem = filename.rsplit(".", 1)[0]
    if pdf_index is not None:
        pdf_path = pdf_index.get(stem)
        if pdf_path is not None:
            try:
                return parse(pdf_path.read_bytes(), "pdf")
            except Exception:
                pass
    else:
        pdfdir = cuad / "full_contract_pdf"
        if pdfdir.is_dir():
            for f in pdfdir.rglob("*.pdf"):
                if f.stem == stem or f.name.startswith(stem[:30]):
                    try:
                        return parse(f.read_bytes(), "pdf")
                    except Exception:
                        break
    txtdir = cuad / "full_contract_txt"
    exact = txtdir / (stem + ".txt")
    parts = [exact] if exact.exists() else sorted(txtdir.glob(stem + "*"))
    if not parts:
        return None
    full = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in parts)
    chunks = [full[i:i + 3000] for i in range(0, len(full), 3000)] or [""]
    return Document(format="TXT", pages=[Page(number=i + 1, text=c) for i, c in enumerate(chunks)])


def _clause_in_context(clause: str, norm_ctx: str, ctx_words: set[str]) -> tuple[bool, bool]:
    """Return (strict_80_hit, token_overlap_75_hit) for one gold clause."""
    norm_c = " ".join(clause.lower().split())
    strict = bool(norm_c[:80]) and norm_c[:80] in norm_ctx
    words = [w for w in re.findall(r"[a-z0-9]{4,}", norm_c)]
    if not words:
        return strict, strict
    overlap = sum(1 for w in words if w in ctx_words) / len(words)
    return strict, overlap >= 0.75


def run_long_docs(*, reranker=None, budget: int = 12000) -> dict:
    from qleric.packs import CONTRACT_FIELDS
    from qleric.retrieval import _targeted_context
    from qleric.span.scoring import score

    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    if not cuad.is_dir():
        print(f"CUAD corpus not found at {cuad}")
        raise SystemExit(2)

    fields_map = {f["name"]: f for f in CONTRACT_FIELDS}
    fields_10 = [fields_map[name] for name, _ in _LONG_DOC_COLUMNS]
    rows = list(csv.DictReader(open(cuad / "master_clauses.csv")))

    by_bucket: dict[str, list[tuple[dict, object]]] = {"1-20": [], "20-60": [], "60+": []}
    # Pre-filter candidate sizes via txt size / pdf lookup to avoid parsing 510 PDFs blindly.
    txtdir = cuad / "full_contract_txt"
    pdf_index = {f.stem: f for f in (cuad / "full_contract_pdf").rglob("*.pdf")} if (cuad / "full_contract_pdf").is_dir() else {}

    candidates_1_20, candidates_20_60, candidates_60_plus = [], [], []
    import fitz
    for r in rows:
        has_any = any(_parse_clauses(r.get(col)) for _, col in _LONG_DOC_COLUMNS)
        if not has_any:
            continue
        stem = r["Filename"].rsplit(".", 1)[0]
        pp = None
        if stem in pdf_index:
            try:
                pp = fitz.open(pdf_index[stem]).page_count
            except Exception:
                pp = None
        if pp is None:
            txt_p = txtdir / (stem + ".txt")
            if txt_p.exists():
                pp = max(1, (txt_p.stat().st_size + 2999) // 3000)
        if pp is None:
            continue
        if pp <= 20:
            candidates_1_20.append((pp, r))
        elif pp < 60:
            candidates_20_60.append((pp, r))
        else:
            candidates_60_plus.append((pp, r))

    rng = random.Random(7)
    picked = (
        [("1-20", r) for _, r in rng.sample(candidates_1_20, min(10, len(candidates_1_20)))]
        + [("20-60", r) for _, r in rng.sample(candidates_20_60, min(10, len(candidates_20_60)))]
        + [("60+", r) for _, r in sorted(candidates_60_plus, key=lambda x: -x[0])[:16]]
    )

    stats_by_bucket: dict[str, dict] = {}
    for b in ("1-20", "20-60", "60+", "80+"):
        stats_by_bucket[b] = {"docs": 0, "clauses": 0, "strict": 0, "tok75": 0, "starved": 0, "chars": 0}

    t_retr_sum = 0.0
    for bucket, r in picked:
        doc = _load_cuad_paged(cuad, r["Filename"], pdf_index=pdf_index)
        if doc is None:
            continue
        t_r0 = time.perf_counter()
        ctx, st = _targeted_context(
            doc,
            fields_10,
            scorer=score,
            radius=300,
            snap=True,
            budget=budget,
            fair=True,
            reranker=reranker,
        )
        t_retr_sum += (time.perf_counter() - t_r0) * 1000.0
        norm_ctx = " ".join(ctx.lower().split())
        ctx_words = set(re.findall(r"[a-z0-9]{4,}", norm_ctx))
        field_stats = st.get("fields", {})
        starved = sum(
            1 for f in fields_10
            if field_stats.get(f["name"], {}).get("sent", 0) == 0
            and not field_stats.get(f["name"], {}).get("covered")
        )
        clauses_n = strict_n = tok75_n = 0
        for fname, col in _LONG_DOC_COLUMNS:
            golds = _parse_clauses(r.get(col))
            if not golds:
                continue
            clauses_n += 1
            hits = [_clause_in_context(g, norm_ctx, ctx_words) for g in golds]
            if any(h[0] for h in hits):
                strict_n += 1
            if any(h[1] for h in hits):
                tok75_n += 1

        targets = [bucket]
        if len(doc.pages) >= 80:
            targets.append("80+")
        for tb in targets:
            sb = stats_by_bucket[tb]
            sb["docs"] += 1
            sb["clauses"] += clauses_n
            sb["strict"] += strict_n
            sb["tok75"] += tok75_n
            sb["starved"] += starved
            sb["chars"] += st.get("chars", len(ctx))

    print("| bucket | docs | clauses | strict80_recall | tok75_recall | starved | avg_chars |")
    print("|---|---|---|---|---|---|---|")
    for b in ("1-20", "20-60", "60+", "80+"):
        sb = stats_by_bucket[b]
        n_c = max(sb["clauses"], 1)
        n_d = max(sb["docs"], 1)
        print(
            f"| {b:6s} | {sb['docs']:4d} | {sb['clauses']:7d} | "
            f"{sb['strict']}/{sb['clauses']} ({sb['strict']/n_c:.2f}) | "
            f"{sb['tok75']}/{sb['clauses']} ({sb['tok75']/n_c:.2f}) | "
            f"{sb['starved']:7d} | {sb['chars']/n_d:9.0f} |"
        )
    total_docs = sum(stats_by_bucket[b]["docs"] for b in ("1-20", "20-60", "60+"))
    return {
        "buckets": stats_by_bucket,
        "mean_retr_ms": t_retr_sum / max(total_docs, 1),
    }


def main() -> None:
    import fitz  # noqa: E402

    from qleric import parse  # noqa: E402
    from qleric.packs import CONTRACT_FIELDS  # noqa: E402
    from qleric.retrieval import _targeted_context  # noqa: E402

    t0 = time.perf_counter()
    rows = [json.loads(line) for line in open("samples/retrieve_corpus/retrieve_corpus.jsonl")]
    field = next(f for f in CONTRACT_FIELDS if f["name"] == "no_solicit_customers")
    hits = 0
    for r in rows:
        if r["field"] != "no_solicit_customers" or not r["gold"]:
            continue
        d = parse(Path(r["pdf"]).read_bytes(), "pdf")
        ctx, _ = _targeted_context(d, [field])
        hits += " ".join(r["gold"].split()) in " ".join(ctx.split())
    t0_meter = time.perf_counter() - t0
    print(f"T0 meter: {t0_meter:.1f}s for {len(rows)} docs")

    decoy = ("Renewal notice: the parties acknowledge the forthcoming successive "
             "renewal period and its automatic auto-renewal terms. " * 6)
    filler = ("This amendment is entered into as of March 3 2026 by Alpha Corp and "
              "Beta LLC. " * 12)
    gold = "Amendment: the parties agree to extend the term by two additional years."
    doc = fitz.open()
    for _ in range(60):
        pg = doc.new_page(width=612, height=792)
        pg.insert_textbox(fitz.Rect(50, 72, 562, 720), decoy, fontsize=10, align=3)
    pg = doc.new_page(width=612, height=792)
    pg.insert_textbox(fitz.Rect(50, 72, 562, 700), filler + gold, fontsize=10, align=3)
    field = next(f for f in CONTRACT_FIELDS if f["name"] == "renewal_term")
    t1 = time.perf_counter()
    d = parse(doc.tobytes(), "pdf")
    t_parse = time.perf_counter() - t1
    t2 = time.perf_counter()
    ctx, stats = _targeted_context(d, [field])
    t_retr = time.perf_counter() - t2
    print(f"dense probe: parse {t_parse*1000:.0f}ms + retrieval {t_retr*1000:.0f}ms, "
          f"gold={'yes' if 'extend the term' in ctx else 'NO'}, chars={stats['chars']}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--long-docs", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--dense-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--budget", type=int, default=12000)
    args = ap.parse_args()
    if args.long_docs:
        rr = None
        if args.dense:
            from qleric.retrieval.hybrid import OnnxDenseReranker

            rr = OnnxDenseReranker(model_name=args.dense_model)
        run_long_docs(reranker=rr, budget=args.budget)
    else:
        main()
