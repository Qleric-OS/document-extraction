"""Standing T1 gate for branch 6 (tables/statements): score line_items on the
four golden invoices. Keyless, no LLM.

- invoice_annotated / invoice_table: 2/2 rows, grounded, per-cell bboxes.
- invoice / invoice_messy: header-only in the text layer, must return null
  (correct abstention, not a miss).

Row keys are synonym-tolerant (description|item|details, qty|quantity,
price|rate, amount|total|amt): output keys vary by matched header today.
Canonicalizing keys is a separate slice.

Usage: PYTHONPATH=. python3 evals/score_tables.py; exit 0 iff all four pass.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qleric import parse, query  # noqa: E402
from qleric.packs import INVOICE_FIELDS  # noqa: E402

def key(row: dict) -> tuple:
    desc = row.get("description") or row.get("item") or row.get("details")
    qty = row.get("qty") or row.get("quantity")
    price = row.get("price") or row.get("rate")
    amt = row.get("amount") or row.get("total") or row.get("amt")
    return (desc, qty, price, amt)

LF = [f for f in INVOICE_FIELDS if f["name"] == "line_items"]

TRUTH: dict[str, list[tuple]] = {
    "invoice_annotated": [("Widget A", "2", "$100.00", "$200.00"),
                          ("Service B", "1", "$1,040.00", "$1,040.00")],
    "invoice_table": [("Widget A", "2", "$100.00", "$200.00"),
                      ("Service B", "1", "$1,040.00", "$1,040.00")],
    "invoice": [],
    "invoice_messy": [],
}




def main() -> int:
    fails = 0
    for name, exp in TRUTH.items():
        data = open(f"samples/golden/{name}.pdf", "rb").read()
        res = query(parse(data, "pdf"), LF, data, deep=False)["fields"].get("line_items") or {}
        got = sorted(map(key, res.get("value") or []))
        want = sorted(exp)
        rec = sum(1 for e in want if e in got)
        prec = sum(1 for g in got if g in want)
        boxes = len(res.get("bboxes") or [])
        ok = rec == len(want) and prec == len(got)
        if want and not (res.get("grounded") and boxes == 4 * len(want)):
            ok = False  # table docs must be grounded with per-cell bboxes
        print(f"{name}: recall={rec}/{len(want)} precision={prec}/{len(got)} "
              f"grounded={res.get('grounded')} bboxes={boxes} {'PASS' if ok else 'FAIL'}")
        fails += not ok
    print(f"tables: {len(TRUTH) - fails}/{len(TRUTH)} golden docs pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
