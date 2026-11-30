"""Table dispatcher: header match -> rows as items with cell bboxes.

Branch 6 query-time half (moved verbatim from core). Parse-time structure
(Table detection) stays in ingest; packs own their column keys.
"""
from __future__ import annotations

import re as _re

from ..ingest.types import Document

_FOOTER_RE = _re.compile(r"(?i)\b(subtotals?|totals?|balance|tax|vat|amount due|grand total)\b")

_MONEY_RE = _re.compile(r"[$%£€¥]|\d{1,3}(,\d{3})+(\.\d+)?|\d,\d{2}(?!\d)")
_NUMERIC_TOK = _re.compile(r"^\(?[\d.]+\)?$")
_YEAR_ONLY = _re.compile(r"^\(?\d{4}\)?$")
_FUSE_CAP = 4  # max leading rows absorbed into the header block
_FUSE_WORDS = 7  # fused cells are labels, not sentences


def _is_data_row(row: list[str] | None) -> bool:
    """A row carries values (not header text) if any cell does.

    Money is $/£/€/¥/%, thousands separators, a whole numeric cell, or
    2+ bare numbers ('1 1' quantities). One embedded digit ('Less than
    1 year', 'Sep. 30, 2014 (1)') is header phrasing, not a value;
    parenthesized groups count only when they ARE the cell ('(3.5)').
    A row of nothing but years ('2011', '2010') labels columns.
    """
    cells = [(c or "").strip() for c in (row or []) if (c or "").strip()]
    if not cells:
        return False
    if all(_YEAR_ONLY.match(c) for c in cells):
        return False
    for c in cells:
        if _MONEY_RE.search(c):
            return True
        if _NUMERIC_TOK.match(c):
            return True
        bare = _re.sub(r"\([^()]*\)", "", c)
        toks = [t for t in _re.split(r"\s+", bare) if _NUMERIC_TOK.match(t)]
        if len(toks) >= 2:
            return True
    return False


def _fuse_leading(heads: list[str], rows: list[list[str]]) -> tuple[list[str], int]:
    """Stack leading non-data rows into per-column header text.

    Multi-line headers land half in heads, half in rows[0..]; fusion
    rejoins them before matching and keeps them out of items. Stops at
    the first data/empty/ragged/long row, fuses at most _FUSE_CAP rows,
    and only when a data row exists below (dateless tables keep every
    row). Fused cells are labels (<= _FUSE_WORDS words), never prose.
    Returns (stacked heads, n fused).
    """
    if not heads or not any(h.strip() for h in heads):
        return heads, 0
    if not any(_is_data_row(r) for r in rows):
        return heads, 0
    stacked = list(heads)
    n = 0
    for r in rows[:_FUSE_CAP]:
        if len(r) != len(heads) or _is_data_row(r):
            break
        if not any((c or "").strip() for c in r):
            break
        if any(len((c or "").split()) > _FUSE_WORDS for c in r):
            break  # prose sentence, not a header label
        stacked = [((h or "") + " " + (c or "")).strip() for h, c in zip(stacked, r)]
        n += 1
    return stacked, n


def _table_items(doc: Document, f: dict) -> list[dict]:
    """Row-grounded line items: header match -> rows as items with cell bboxes."""
    cols = [c.lower() for c in f.get("columns", [])]
    items: list[dict] = []
    for t in doc.tables:
        heads = [h.lower() for h in t.headers]
        stacked, n_fused = _fuse_leading(t.headers, t.rows)
        stacked = [s.lower() for s in stacked]
        if not heads or sum(any(c in h for h in stacked) for c in cols) < 2:
            continue  # not an item table: need 2+ column hits
        labels = [c.lower() for c in f.get("label_columns", [])]
        if labels and not any(any(lb in h for h in stacked) for lb in labels):
            continue  # no item-name column: terms/decoy table, not items
        idx = {c: next((i for i, h in enumerate(heads) if c in h), None) for c in cols}
        used = [i for i in idx.values() if i is not None]
        if len(set(used)) < len(used):
            continue  # ambiguous headers: 2+ columns claim one header (spanning cells)
        # Fused labels may initiate the match: word-cap keeps prose out,
        # lookahead keeps dateless tables whole, heads-first matching keeps
        # working tables identical. Unmatched columns never take used slots.
        for c in cols:
            if idx[c] is not None:
                continue
            for j, s in enumerate(stacked):
                if j not in used and c in s and c not in heads[j]:
                    idx[c] = j
                    used.append(j)
                    break
        for ri, row in enumerate(t.rows[n_fused:], start=n_fused):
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
