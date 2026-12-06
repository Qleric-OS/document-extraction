"""Pluckable tables: header match, cross-page stitching, and hierarchical JSON."""
from __future__ import annotations

from .hierarchy import table_to_json, tables_to_json
from .stitch import StitchedTable, stitch_tables
from .tables import _table_items

__all__ = [
    "StitchedTable",
    "_table_items",
    "stitch_tables",
    "table_to_json",
    "tables_to_json",
]
