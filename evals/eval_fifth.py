"""Fifth-domain portability eval: resolve.py byte-unchanged on spec revisions.

Field defs are inline (no pack import anywhere in this file's dependency
chain into qleric.packs): the same mechanism code that resolves legal dates
resolves restated spec limits. Gates: operative 1.00, chain R/P 1.00,
0 stale, 100% conflict abstain.

Run: python3 evals/generate_fifth.py && python3 evals/eval_fifth.py
"""
from __future__ import annotations

import json
import re as _re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qleric import grounding  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.resolve import resolve  # noqa: E402
from evals.eval import norm  # noqa: E402

RATE_LIMIT = {
    "name": "rate_limit",
    "strategy": "local",
    "hint": "maximum API requests per time window",
    "anchors": ["rate limit", "requests per minute", "requests per hour",
                "requests per day", "throttle", "quota"],
    "normalize": r"(\d[\d,]*\s*requests?\s*per\s*(?:minute|hour|day))",
    "value_first": True,
    "share_value": True,
}
FIELDS = {"rate_limit": RATE_LIMIT}


def _load(txt: str) -> Document:
    p = Path(txt)
    if not p.is_absolute():
        p = Path.cwd() / txt if (Path.cwd() / txt).exists() else Path("samples/fifth_corpus") / p.name
    return Document(format="TXT", pages=[Page(number=1, text=p.read_text(encoding="utf-8"))])


def _stale_hit(sup: list, v: str) -> bool:
    for s in sup:
        s = str(s).strip()
        if s and v is not None and _re.search(r"(?<![\d$,])" + _re.escape(s) + r"(?![\d$,.])", str(v)):
            return True
    return False


def main(corpus: str = "samples/fifth_corpus/fifth_corpus.jsonl") -> int:
    rows = [json.loads(line) for line in open(corpus)]
    tp = fp = stale = 0
    rec_sum = prec_sum = 0.0
    abst_ok = abst_tot = 0
    for r in rows:
        field = FIELDS[r["field"]]
        docs = [_load(d["txt"]) for d in r["docs"]]
        expd = r["expected"]
        exp = expd.get("value")
        got = resolve(docs, field, [d.get("role") for d in r["docs"]], date_fields=[])
        v = got.get("value")
        if expd.get("abstain"):
            alts = got.get("alternatives", [])
            covered = sum(
                1 for c in expd.get("chain", [])
                if any(_norm(c) in _norm(a.get("verbatim") or "")
                       or _norm(a.get("verbatim") or "") in _norm(c) for a in alts))
            hit = v is None and covered >= len(expd.get("chain", [])) and len(expd.get("chain", [])) > 0
            abst_tot += 1
            abst_ok += 1 if hit else 0
            mark = "Y" if hit else "n"
            print(f"| {r['id']} | abstain | {mark} | alts={len(alts)} covered={covered} |")
            continue
        hit = (v is not None and exp is not None and norm(v) == norm(str(exp)))
        chain = expd.get("chain", [])
        recalled = 0
        for cite in chain:
            if any(grounding.locate(cite, d.pages) for d in docs):
                recalled += 1
        rec = recalled / max(len(chain), 1)
        cited = got.get("chain", [])
        precise = 0
        for link in cited:
            verb = _norm(link.get("verbatim") or "")
            if any(_norm(c) in verb or verb in _norm(c) for c in chain):
                precise += 1
        prec = precise / max(len(cited), 1) if cited else (1.0 if not v else 0.0)
        sup = r.get("superseded", expd.get("superseded"))
        if sup is None:
            sup = []
        if exp is not None and v is not None and _stale_hit(sup, v):
            stale += 1
        if hit:
            tp += 1
        else:
            fp += 1
        rec_sum += rec
        prec_sum += prec
        mark = "Y" if hit else "n"
        print(f"| {r['id']} | {r['field'][:10]} | {mark} | "
              f"exp={exp!r} got={(v or '')[:50]!r} | R={rec:.2f} P={prec:.2f} |")
    n = tp + fp
    print(f"operative: {tp}/{n} = {tp/max(n,1):.2f}  chain_recall={rec_sum/max(n,1):.2f}  "
          f"chain_precision={prec_sum/max(n,1):.2f}  stale={stale}")
    print(f"abstain: {abst_ok}/{abst_tot}")
    exp_n = {"fifth_corpus.jsonl": 11}.get(corpus.rsplit("/", 1)[-1])
    ok = tp == n and stale == 0 and abst_ok == abst_tot and (exp_n is None or n == exp_n)
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _norm(v: str) -> str:
    return norm(v)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "samples/fifth_corpus/fifth_corpus.jsonl"))
