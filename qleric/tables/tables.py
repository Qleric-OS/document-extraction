"""Table dispatcher: header match -> rows as items with cell bboxes.

Branch 6 query-time half (moved verbatim from core). Parse-time structure
(Table detection) stays in ingest; packs own their column keys.
"""
from __future__ import annotations

import re as _re

from ..ingest.types import Document

_FOOTER_RE = _re.compile(r"(?i)\b(subtotals?|totals?|balance|tax|vat|amount due|grand total)\b")


def _table_items(doc: Document, f: dict) -> list[dict]:
    """Row-grounded line items: header match -> rows as items with cell bboxes."""
    cols = [c.lower() for c in f.get("columns", [])]
    items: list[dict] = []
    for t in doc.tables:
        heads = [h.lower() for h in t.headers]
        if not heads or sum(any(c in h for h in heads) for c in cols) < 2:
            continue  # not an item table: need 2+ column hits
        labels = [c.lower() for c in f.get("label_columns", [])]
        if labels and not any(any(lb in h for h in heads) for lb in labels):
            continue  # no item-name column: terms/decoy table, not items
        idx = {c: next((i for i, h in enumerate(heads) if c in h), None) for c in cols}
        used = [i for i in idx.values() if i is not None]
        if len(set(used)) < len(used):
            continue  # ambiguous headers: 2+ columns claim one header (spanning cells)
        for ri, row in enumerate(t.rows):
            cells = t.cells[ri] if ri < len(t.cells) else []
            item = {}
            for c in cols:
                i = idx[c]
                if i is not None and i < len(row):
                    item[c] = row[i].strip()
            if not any(item.values()):
                continue
            name_cols = [c for c in (f.get("label_columns") or []) if idx.get(c) is not None]
            if name_cols and not any(item.get(c) for c in name_cols):
                continue  # nameless row: subheader/footer/address, not an item
            vals = [v for v in item.values() if v]
            has_name = any(item.get(k) for k in ("description", "item", "details"))
            if any(_FOOTER_RE.search(c) for c in row if c.strip()) and (len(vals) <= 2 or not has_name):
                continue  # summary/footer row (label may sit in an unmapped column)
            verbatim = " ".join(v for v in item.values() if v)
            boxes = [cells[i] for c in cols if (i := idx[c]) is not None and i < len(cells)]
            items.append({**item, "verbatim": verbatim, "bboxes": boxes,
                          "page_number": t.page_number})
    return items
