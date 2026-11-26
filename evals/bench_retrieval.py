"""Retrieval bench: window scoring cost + T0 meter time. A meter, not a test.

Usage: python3 evals/bench_retrieval.py
Baseline (2026-11-26, this machine): T0 meter ~0.4s for 24 docs;
dense 61-page probe ~1.0s end-to-end (parse + retrieval), of which
_targeted_context ~50ms (fuzzy scoring is noise next to parse).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
    main()
