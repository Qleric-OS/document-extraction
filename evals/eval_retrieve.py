"""Retrieval recall meter: does the gold span survive into the context?

Keyless, deterministic, no LLM. Usage: python3 evals/eval_retrieve.py [corpus]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qleric import parse  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.packs import CONTRACT_FIELDS, INVOICE_FIELDS, RESUME_FIELDS  # noqa: E402

FIELDS = {f["name"]: f for f in CONTRACT_FIELDS + INVOICE_FIELDS + RESUME_FIELDS}


def norm(s: str) -> str:
    return " ".join((s or "").split())


def main(corpus: str = "samples/retrieve_corpus/retrieve_corpus.jsonl") -> int:
    rows = [json.loads(line) for line in open(corpus)]
    by_kind: dict[str, list] = {}
    chars = 0
    for r in rows:
        p = Path(r["pdf"])
        if not p.is_absolute():
            p = Path("samples/retrieve_corpus") / p.name
        doc = parse(p.read_bytes(), "pdf")
        field = FIELDS[r["field"]]
        ctx, stats = _targeted_context(doc, [field])
        chars += stats["chars"]
        gold = r["gold"]
        hit = True if gold is None else norm(gold) in norm(ctx)
        by_kind.setdefault(r["kind"], []).append(hit)
        mark = "Y" if hit else "n"
        print(f"| {Path(r['pdf']).name} | {r['field'][:12]} | {r['kind'][:10]} | {mark} | "
              f"chars={stats['chars']} | {(gold or '')[:50]} |")
    print()
    tot_hit = tot_n = 0
    for kind, hits in sorted(by_kind.items()):
        rec = sum(hits) / len(hits)
        print(f"{kind}: recall={sum(hits)}/{len(hits)} = {rec:.2f}")
        if kind in ("clean", "paraphrase"):
            tot_hit += sum(hits)
            tot_n += len(hits)
    print(f"scored recall (clean+paraphrase): {tot_hit}/{tot_n} = {tot_hit/max(tot_n,1):.2f}  "
          f"avg_chars={chars/len(rows):.0f}")
    avg = chars / len(rows)
    ok = tot_hit == tot_n == 12 and avg <= 220
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "samples/retrieve_corpus/retrieve_corpus.jsonl"))
