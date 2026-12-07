"""Leg 16 evaluation harness ($0 deterministic):
  1. DEPENDENCY_CLOSURE_SUITE (n=45, 50-80pp multi-section docs): override + defined-term closure recall & latency.
  2. EXTERNAL_GAP_SUITE (n=40: 20 unattached Schedule/Exhibit/Appendix/Annex + 20 attached/statutory controls).
  3. CUAD real-world latency & zero-false-ground audit on DocumentGraph (n=25 when cached).

Latency methodology (v1.0 closing §13.1 shared-tree): every timed
build_graph(doc) runs on a warm tree, matching pipeline reuse
(core -> coverage -> verify on the same Document).

Usage:
  python3 evals/eval_leg16.py
"""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import grounding  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.layout.graph import build_graph, expand_dependency_closure  # noqa: E402
from qleric.layout.tree import build_tree  # noqa: E402
from qleric.retrieval.context import _targeted_context  # noqa: E402
from qleric.span.scoring import score as span_score  # noqa: E402


def _make_filler_pages(start_pg: int, count: int, sec_offset: int, seed: int) -> list[Page]:
    rng = random.Random(seed)
    pages: list[Page] = []
    for i in range(count):
        pno = start_pg + i
        snum = sec_offset + i
        filler_body = " ".join(
            rng.choice([
                "Standard operational guidelines apply to routine scheduling.",
                "Quarterly ledger reports remain archived at headquarters.",
                "Administrative officers maintain internal logs daily.",
                "System interfaces follow documented technical formatting.",
            ])
            for _ in range(18)
        )
        foregoing = (
            "\nNotwithstanding the foregoing, routine internal memos stay archived."
            if i % 7 == 3 else ""
        )
        pages.append(
            Page(
                number=pno,
                text=(
                    f"Section {snum}.1 Routine Operations {i}.\n"
                    f"Affiliate personnel follow general reporting rules.{foregoing}\n"
                    f"{filler_body}"
                ),
            )
        )
    return pages


def eval_dependency_closure(n: int = 45) -> dict:
    hits = total = ungrounded = noise_count = 0
    times_ms: list[float] = []

    for idx in range(n):
        kind = idx % 3  # 0: incoming Notwithstanding, 1: depth-2 Subject-to + override chain, 2: override + rare defined term
        n_pages = 50 + (idx % 31)
        def_term = f"Threshold Horizon {idx}"
        def_marker = f"HORIZON_MARKER_{idx}_VAL"
        ov_marker = f"OVERRIDE_MARKER_{idx}_CAP"

        p1_lines = [
            "Section 1.1 Definitions.",
            f'"{def_term}" means December 31, {2026 + (idx % 5)} ({def_marker}).',
            '"Affiliate" means any entity controlling or controlled by another.',
        ]
        if kind == 1:
            base_clause = (
                f"Section 4.1 Baseline Warranty Cap.\n"
                f"Subject to Section 42.2, primary recovery is limited to $100,000 for standard claims."
            )
        elif kind == 2:
            base_clause = (
                f"Section 4.1 Baseline Schedule Limit.\n"
                f"Performance continues until {def_term} unless adjusted for standard claims."
            )
        else:
            base_clause = (
                f"Section 4.1 Baseline Warranty Cap.\n"
                f"Primary recovery under this warranty is limited to $100,000 for standard claims."
            )

        p2 = Page(number=2, text=base_clause)
        mid_pages = _make_filler_pages(3, n_pages - 4, sec_offset=5, seed=100 + idx)

        buried_pg = n_pages - 1
        if kind == 0:
            buried_txt = (
                f"Section 45.9 Late Carve-Out Adjustment.\n"
                f"Notwithstanding Section 4.1, total recovery adjusts to $2,500,000 ({ov_marker})."
            )
            chain_pages = []
        elif kind == 1:
            buried_txt = (
                f"Section 42.2 Intermediate Deferral Clause.\n"
                f"Rules align with Section 48.3 unless expressly modified."
            )
            chain_pages = [
                Page(
                    number=n_pages,
                    text=(
                        f"Section 48.3 Final Override Rule.\n"
                        f"Section 48.3 supersedes Section 42.2 with limit $3,750,000 ({ov_marker})."
                    ),
                )
            ]
        else:
            buried_txt = (
                f"Section 45.9 Late Override Adjustment.\n"
                f"Notwithstanding Section 4.1, final cutoff ceiling shifts ({ov_marker})."
            )
            chain_pages = []

        pages = [Page(number=1, text="\n".join(p1_lines)), p2, *mid_pages, Page(number=buried_pg, text=buried_txt), *chain_pages]
        doc = Document(format="TXT", pages=pages)
        field = {
            "name": "target_rule",
            "strategy": "llm",
            "hint": "warranty cap or cutoff limit",
            "retrieve": ["Baseline Warranty Cap", "Baseline Schedule Limit", "primary recovery", "standard claims"],
        }

        build_tree(doc)  # warm the shared tree; time graph extraction only
        t0 = time.perf_counter()
        g = build_graph(doc)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        for edges in list(g.incoming_overrides.values()) + list(g.outgoing.values()):
            for e in edges:
                if not grounding.locate(e.verbatim, doc.pages, exact=True):
                    ungrounded += 1

        ctx, stats = _targeted_context(doc, [field], scorer=span_score, budget=6000, snap=True, fair=True)
        total += 1
        ov_ok = ov_marker in ctx
        def_ok = (def_marker in ctx) if kind == 2 else True
        if ov_ok and def_ok:
            hits += 1
        # Flag boilerplate noise if "foregoing" decoy leaked into DAG hops
        if any("2.1" in h for h in stats.get("hops", [])) or "internal memos stay archived" in ctx:
            # Verify via DAG hops specifically (not direct retrieval)
            closure = expand_dependency_closure(g, ["Section 4.1"], seed_texts=[base_clause], seen_node_ids={"section 4.1"}, max_chars=2500)
            if any("internal memos" in txt for _, _, txt in closure["entries"]):
                noise_count += 1

    recall = hits / max(total, 1)
    mean_ms = sum(times_ms) / max(len(times_ms), 1)
    max_ms = max(times_ms) if times_ms else 0.0
    print(
        f"DEPENDENCY_CLOSURE_SUITE (n={total}, 50-80pp): closure_recall={hits}/{total} ({recall:.4f}) "
        f"ungrounded={ungrounded} noise={noise_count} mean_ms={mean_ms:.2f} max_ms={max_ms:.2f} cost=$0"
    )
    return {"hits": hits, "total": total, "recall": recall, "ungrounded": ungrounded, "noise": noise_count, "mean_ms": mean_ms}


def eval_external_gaps(n: int = 40) -> dict:
    tp = fp = fn = fg = 0
    times_ms: list[float] = []
    kinds = [("Schedule", "B"), ("Exhibit", "D"), ("Appendix", "II"), ("Annex", "3")]

    half = n // 2
    # Positive docs: cite an unattached exhibit/schedule alongside statutory decoys
    for i in range(half):
        kword, tok = kinds[i % len(kinds)]
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Table of Contents\n"
                        f"{kword} {tok} .................... 99\n"
                        "Exhibit A ....................... 2"
                    ),
                ),
                Page(
                    number=2,
                    text=(
                        "Section 3.1 Deliveries and Filings.\n"
                        f"Pricing multipliers appear on {kword} {tok} attached hereto.\n"
                        "Disclosures follow Exhibit A, Schedule 13D, 17 C.F.R. Section 240.10b-5, and 42 U.S.C. 1983."
                    ),
                ),
                Page(
                    number=3,
                    text="Exhibit A — Core Specifications\nAll baseline items listed below.",
                ),
            ],
        )
        build_tree(doc)  # warm the shared tree; time graph extraction only
        t0 = time.perf_counter()
        g = build_graph(doc)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        refs = {gap.ref.lower() for gap in g.external_gaps}
        for gap in g.external_gaps:
            if not grounding.locate(gap.citing_verbatim, doc.pages, exact=True):
                fg += 1
        expected = f"{kword.lower()} {tok.lower()}"
        if expected in refs:
            tp += 1
        else:
            fn += 1
        fp += len(refs - {expected})

    # Negative control docs: every cited attachment IS attached (plus statutory decoys)
    for i in range(n - half):
        kword, tok = kinds[i % len(kinds)]
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 3.1 Deliveries and Compliance.\n"
                        f"Detailed allocations appear on {kword} {tok}.\n"
                        "Governance aligns with Schedule 14A, Rule 144, Form 8-K, and 15 U.S.C. 78j."
                    ),
                ),
                Page(
                    number=2,
                    text=f"{kword} {tok} — Allocation Schedule\nItem 1: 100 units.",
                ),
            ],
        )
        build_tree(doc)  # warm the shared tree; time graph extraction only
        t0 = time.perf_counter()
        g = build_graph(doc)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        for gap in g.external_gaps:
            if not grounding.locate(gap.citing_verbatim, doc.pages, exact=True):
                fg += 1
        fp += len(g.external_gaps)

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    mean_ms = sum(times_ms) / max(len(times_ms), 1)
    print(
        f"EXTERNAL_GAP_SUITE (n={n}): F1={f1:.4f} (P={p:.3f} R={r:.3f}) "
        f"tp={tp} fp={fp} fn={fn} fg={fg} mean_ms={mean_ms:.2f} cost=$0"
    )
    return {"f1": f1, "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn, "fg": fg, "mean_ms": mean_ms}


def eval_cuad_graph_audit(n: int = 25) -> dict | None:
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    if not cuad.is_dir():
        print("CUAD_GRAPH_AUDIT: SKIP (dataset not present)")
        return None
    import csv
    from evals.bench_retrieval import _load_cuad_paged

    rows = list(csv.DictReader(open(cuad / "master_clauses.csv")))[:n]
    pdf_index = {f.stem: f for f in (cuad / "full_contract_pdf").rglob("*.pdf")} if (cuad / "full_contract_pdf").is_dir() else {}
    times_ms: list[float] = []
    edges_tot = defs_tot = gaps_tot = ug = 0
    for r in rows:
        doc = _load_cuad_paged(cuad, r["Filename"], pdf_index=pdf_index)
        if doc is None:
            continue
        build_tree(doc)  # warm the shared tree; time graph extraction only
        t0 = time.perf_counter()
        g = build_graph(doc)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        for edges in list(g.incoming_overrides.values()) + list(g.outgoing.values()):
            for e in edges:
                edges_tot += 1
                if not grounding.locate(e.verbatim, doc.pages, exact=True):
                    ug += 1
        for dt in g.definitions.values():
            defs_tot += 1
            if not grounding.locate(dt.verbatim, doc.pages, exact=True):
                ug += 1
        for gap in g.external_gaps:
            gaps_tot += 1
            if not grounding.locate(gap.citing_verbatim, doc.pages, exact=True):
                ug += 1
    mean_ms = sum(times_ms) / max(len(times_ms), 1)
    print(
        f"CUAD_GRAPH_AUDIT (n={len(times_ms)}): edges={edges_tot} defs={defs_tot} "
        f"ext_gaps={gaps_tot} ungrounded={ug} mean_ms={mean_ms:.2f} cost=$0"
    )
    return {"n": len(times_ms), "edges": edges_tot, "defs": defs_tot, "ext_gaps": gaps_tot, "ungrounded": ug, "mean_ms": mean_ms}


def main() -> int:
    dc = eval_dependency_closure()
    eg = eval_external_gaps()
    cuad = eval_cuad_graph_audit()
    ok = (
        dc["hits"] == dc["total"] == 45
        and dc["ungrounded"] == 0
        and dc["mean_ms"] <= 17.0
        and eg["tp"] == 20 and eg["fn"] == 0 and eg["fp"] == 0
        and eg["fg"] == 0
        and (cuad is None or (cuad["ungrounded"] == 0 and cuad["mean_ms"] < 25.0))
    )
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
