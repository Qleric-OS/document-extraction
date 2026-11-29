"""Baseline scorer for the seeded table corpus (branch 6 T-slice).

Per doc: query line_items, classify emitted rows as hits / footer-FP /
decoy-FP / other-FP against jsonl truth, and report detection per shape.
Borderless docs are EXPECTED detection misses (ingest cliff: recorded,
not gated). Exit 0 = ran clean; numbers are the baseline, thresholds
belong to follow-up fix slices.

Usage: PYTHONPATH=. python3 evals/score_table_corpus.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, query  # noqa: E402
from qleric.packs import INVOICE_FIELDS  # noqa: E402

LF = [f for f in INVOICE_FIELDS if f["name"] == "line_items"]
BASE = Path("samples/table_corpus")
def key(row: dict) -> tuple:
    def cell(v):
        return v if v else None
    desc = row.get("description") or row.get("item") or row.get("details") or row.get("article")
    qty = row.get("qty") or row.get("quantity") or row.get("units")
    price = row.get("price") or row.get("rate")
    amt = row.get("amount") or row.get("total") or row.get("amt")
    return (cell(desc), cell(qty), cell(price), cell(amt))


def truth_key(cells: list) -> tuple:
    cells = [(c if c else None) for c in cells] + [None] * 4
    return (cells[0], cells[1], cells[2], cells[3])


def main() -> int:
    cases = [json.loads(ln) for ln in open(BASE / "table_corpus.jsonl")]
    agg: dict[str, dict] = {}
    for case in cases:
        data = open(BASE / Path(case["pdf"]).name, "rb").read()
        res = query(parse(data, "pdf"), LF, data, deep=False)["fields"].get("line_items") or {}
        items = res.get("value") or []
        got = sorted(map(key, items), key=repr)
        exp = sorted(map(truth_key, case["expected"]["line_items"]), key=repr)
        footers = {frozenset(c for c in t["rows"][i] if c)
                   for t in case["tables"] for i in t.get("footer_rows", [])}
        decoys = {frozenset(c for c in r if c)
                  for t in case["tables"] if not t.get("is_item") for r in t["rows"]}
        hits, ffp, dfp, ofp = [], [], [], []
        for d in items:
            vs = frozenset(v for k, v in d.items()
                           if k not in ("bboxes", "verbatim", "page_number") and v)
            if key(d) in exp:
                hits.append(d)
            elif vs in footers:
                ffp.append(d)
            elif vs in decoys:
                dfp.append(d)
            else:
                ofp.append(d)
        missing = [e for e in exp if e not in got]
        s = agg.setdefault(case["shape"], {"n": 0, "hit": 0, "exp": 0, "got": 0,
                                           "ffp": 0, "dfp": 0, "ofp": 0, "det": 0, "tables": 0})
        s["n"] += 1
        s["hit"] += len(hits)
        s["exp"] += len(exp)
        s["got"] += len(got)
        s["ffp"] += len(ffp)
        s["dfp"] += len(dfp)
        s["ofp"] += len(ofp)
        s["det"] += len([t for t in case["tables"] if t.get("ruled")])
        s["tables"] += sum(1 for t in case["tables"] if t.get("ruled"))
        flag = ""
        if missing:
            flag += f" MISSING={missing}"
        if ofp:
            flag += f" OTHER-FP={ofp}"
        print(f"{case['id']}: hit={len(hits)}/{len(exp)} fp=f{len(ffp)}/d{len(dfp)}/o{len(ofp)}{flag}")
    print(f"{'shape':<11}{'docs':>5}{'recall':>9}{'prec':>7}{'footFP':>8}{'decoyFP':>9}")
    for shape, s in agg.items():
        rec = f"{s['hit']}/{s['exp']}"
        prec = f"{s['hit']}/{s['got']}" if s["got"] else "—/0"
        print(f"{shape:<11}{s['n']:>5}{rec:>9}{prec:>7}{s['ffp']:>8}{s['dfp']:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
