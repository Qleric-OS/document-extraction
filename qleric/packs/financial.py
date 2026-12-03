"""Financial-statement pack: one static vocabulary for 2D statement tables.

One shared vocabulary, no per-table header lists. Canonical groups absorb
spelling variants; series expansion (strategy=table + series=True) splits
multi-period columns under deterministic per-column keys. Row labels fall
back to the positional first column when headers are empty.
"""

FIELDS = [
    {"name": "line_items", "strategy": "table", "series": True,
     "hint": "statement rows from financial tables",
     "columns": {"label": ["account", "description", "item", "details",
                           "name", "category", "particulars", "range"],
                 "shares": ["shares", "share"],
                 "price": ["price"],
                 "volume": ["volume"],
                 "structural": ["structural"],
                 "currency": ["currency"],
                 "total": ["total"],
                 "amount": ["amount", "amounts"],
                 "payment": ["payment", "payments", "period", "due"],
                 "issued": ["issued"],
                 "treasury": ["treasury", "treasuries"]},
     "label_columns": ["label"],
     "footer_re": r"(?i)\b(?:tax|vat)\b"},
]
