"""Seed trace collection for offline schema compilation.

Runs ``llm-small`` with exact local grounding across k seed documents under
a hard USD budget cap, returning verified grounded traces per field.
Stdlib + internal ``qleric`` modules only; owns zero domain vocabularies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import costs
from ..core import query
from ..ingest.types import Document


@dataclass(frozen=True)
class SeedTrace:
    """One verified grounded extraction collected from a seed document."""

    doc_idx: int
    field_name: str
    value: str
    verbatim: str
    page_number: int
    bbox: list[list[float]]
    source: str


def _validate_schema(schema: list[dict[str, str]]) -> list[dict[str, str]]:
    if not isinstance(schema, list) or not schema:
        raise ValueError("schema must be a non-empty list of {name, hint} dicts")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in schema:
        if not isinstance(item, dict):
            raise ValueError(f"schema entry must be dict, got {type(item).__name__}")
        name = item.get("name")
        hint = item.get("hint", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"schema entry requires non-empty 'name': {item!r}")
        if not isinstance(hint, str):
            raise ValueError(f"schema entry {name!r} requires string 'hint'")
        clean_name = name.strip()
        if clean_name in seen:
            raise ValueError(f"duplicate field name in schema: {clean_name!r}")
        seen.add(clean_name)
        out.append({"name": clean_name, "hint": hint.strip()})
    return out


def collect_traces(
    docs: list[Document],
    schema: list[dict[str, str]],
    *,
    pdf_datas: list[bytes | None] | None = None,
    max_cost_usd: float = 0.05,
) -> tuple[dict[str, list[SeedTrace | None]], dict[str, Any]]:
    """Run grounded ``llm-small`` extraction over seed docs within ``max_cost_usd``.

    Returns ``(traces_by_field, stats)`` where each ``traces_by_field[name]`` has
    length ``stats["docs_processed"]`` containing either a grounded ``SeedTrace``
    or ``None`` when the field was absent or unverified on that seed doc.
    """
    clean_schema = _validate_schema(schema)
    if pdf_datas is not None and len(pdf_datas) != len(docs):
        raise ValueError("pdf_datas length must match docs length")

    llm_fields = [
        {"name": s["name"], "strategy": "llm", "hint": s["hint"], "nullable": True}
        for s in clean_schema
    ]
    traces: dict[str, list[SeedTrace | None]] = {s["name"]: [] for s in clean_schema}
    start_cost = costs.total()["cost_usd"]
    docs_processed = 0
    budget_hit = False

    for idx, doc in enumerate(docs):
        spent = costs.total()["cost_usd"] - start_cost
        if idx > 0 and spent >= max_cost_usd:
            budget_hit = True
            break
        pdf_bytes = pdf_datas[idx] if pdf_datas is not None else None
        res = query(doc, llm_fields, pdf_bytes, deep=True, min_confidence="high")
        fields_out = res.get("fields", {})
        for s in clean_schema:
            name = s["name"]
            entry = fields_out.get(name) or {}
            val = entry.get("value")
            if entry.get("grounded") and val is not None and str(val).strip():
                verb = str(entry.get("verbatim") or val).strip()
                pnum = int(entry.get("page_number") or 1)
                raw_bbox = entry.get("bbox") or []
                bbox = [list(map(float, box)) for box in raw_bbox if isinstance(box, (list, tuple))]
                traces[name].append(
                    SeedTrace(
                        doc_idx=idx,
                        field_name=name,
                        value=str(val).strip(),
                        verbatim=verb,
                        page_number=pnum,
                        bbox=bbox,
                        source=str(entry.get("source") or "llm-small"),
                    )
                )
            else:
                traces[name].append(None)
        docs_processed += 1

    spent_total = round(costs.total()["cost_usd"] - start_cost, 6)
    stats = {
        "cost_usd": spent_total,
        "docs_processed": docs_processed,
        "budget_hit": budget_hit,
    }
    return traces, stats
