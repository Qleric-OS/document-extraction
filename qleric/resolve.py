"""Operative resolution, v2 + cross-doc compute hooks (L2).

Takes docs in precedence order (base first, revisions after) and returns
the operative value for one field plus its derivation chain. Adjacent
duplicate values collapse. Undated conflicting revisions abstain.
When the field carries a compute hook, a cross-doc computation may override
echoes and single-doc derivations.

Domain-free: sibling field defs arrive via `date_fields` param or the
field's compute hook. This module imports no pack or primitive.
"""
from __future__ import annotations

import re as _re

from qleric import grounding, query
from qleric.types import validate_fields

_DATED = _re.compile(r"(?im)^\s*dated\s+.+")


def _same(a: str, b: str) -> bool:
    return " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())


def resolve(docs: list, field: dict, roles: list[str | None] | None = None,
            date_fields: list[dict] | None = None) -> dict:
    """Resolve the operative value for `field` across `docs` in order.

    `roles` (parallel to docs) marks standing: doc 0 is the base; only
    amendment-role docs participate beyond it. Exhibits and junk docs are
    never operative evidence. Omitted roles preserve legacy behavior
    (every non-base doc participates).

    `date_fields` carries sibling field defs (pack data, owned by the caller);
    when omitted, `field["compute"].sibling_fields()` is used when present.
    No pack import: the same byte-code resolves legal dates, restated
    financial figures, and spec revisions alike.
    """
    if roles is None:
        roles = ["base"] + ["amend"] * (len(docs) - 1)
    comp = field.get("compute")
    if date_fields is None:
        date_fields = list(comp.sibling_fields()) if (comp and hasattr(comp, "sibling_fields")) else []
    date_fields = [d for d in date_fields if d.get("name") != field.get("name")]
    validate_fields([field] + date_fields)

    texts = ["\n".join(p.text for p in d.pages) for d in docs]
    qfields = [field] + date_fields
    starts: list[str | None] = []
    hits = []
    for i, doc in enumerate(docs):
        res = query(doc, qfields, None, deep=False)
        got = (res["fields"] or {}).get(field["name"]) or {}
        sibs = [((res["fields"] or {}).get(d["name"]) or {}).get("value") for d in date_fields]
        starts.append(next((s for s in sibs if s), None))
        if got.get("value") is not None and got.get("grounded"):
            verb = got.get("verbatim") or ""
            if verb and not grounding.locate(verb, doc.pages):
                lines = [ln.strip() for ln in verb.splitlines() if ln.strip()]
                if len(lines) <= 1 or not all(grounding.locate(ln, doc.pages) for ln in lines):
                    continue  # unlocatable span is not evidence
            if comp and comp.is_metadata_span(verb):
                continue  # metadata headers are never operative content
            if i > 0 and not (roles[i] or "").startswith("amend"):
                continue  # exhibits and junk docs are never operative evidence
            hits.append({"doc": i, "value": got["value"], "verbatim": verb,
                         "dated": bool(_DATED.search(texts[i])),
                         "computed": bool(got.get("computed")),
                         "mechanisms": got.get("_mechanisms", [])})
    # Adjacent duplicates collapse: a re-filed identical revision adds
    # no information. Non-adjacent repeats (reverts) keep the full chain.
    deduped = [hits[0]] if hits else []
    for h in hits[1:]:
        if _same(h["value"], deduped[-1]["value"]):
            continue
        deduped.append(h)
    hits = deduped
    if not hits:
        # No per-doc value at all: a cross-doc computation may still resolve.
        computed = comp.compute_cross_doc(texts, starts, roles) if comp else None
        if computed:
            return _computed_result(computed, docs)
        return {"value": None, "grounded": False, "chain": [],
                "superseded": [], "note": "no grounded value in any doc"}
    # Conflict needs 2+ amendment hits that disagree with no precedence
    # between them. Base-vs-amend always resolves by order (supersession is
    # definitional); a lone undated amend is a move, not a conflict.
    amend_hits = [h for h in hits if (roles[h["doc"]] or "").startswith("amend")]
    if (len(amend_hits) >= 2 and not _same(amend_hits[-1]["value"], amend_hits[-2]["value"])
            and not amend_hits[-1]["dated"] and not amend_hits[-2]["dated"]):
        earlier, last = amend_hits[-2], amend_hits[-1]
        return {"value": None, "grounded": False,
                "chain": [],
                "alternatives": [
                    {"doc": earlier["doc"], "value": earlier["value"],
                     "verbatim": earlier["verbatim"]},
                    {"doc": last["doc"], "value": last["value"],
                     "verbatim": last["verbatim"]}],
                "superseded": [h["value"] for h in hits if h not in (earlier, last)],
                "note": "conflicting undated amendments: abstained",
                "mechanisms": ["operative-abstain"]}
    if comp:
        conflict_alts = comp.find_conflict(texts, roles)
        if conflict_alts:
            return {"value": None, "grounded": False,
                    "chain": [],
                    "alternatives": conflict_alts,
                    "superseded": [h["value"] for h in hits],
                    "note": "conflicting derived counts: abstained",
                    "mechanisms": ["operative-abstain"]}
        computed = comp.compute_cross_doc(texts, starts, roles)
        if computed is not None:
            value, cites = computed
            if all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                over = all(h.get("computed") or comp.is_echo(h["value"], starts) for h in hits)
                if over:
                    chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
                    return {"value": value, "grounded": True, "chain": chain,
                            "superseded": list(dict.fromkeys(
                                [h["value"] for h in hits if h["value"] != value])),
                            "note": "computed across docs",
                            "computed": True, "mechanisms": ["operative-computed"]}
    operative = hits[-1]
    return {"value": operative["value"], "grounded": True,
            "chain": [{"doc": h["doc"], "value": h["value"],
                       "verbatim": h["verbatim"]} for h in hits],
            "superseded": [h["value"] for h in hits[:-1]],
            "mechanisms": ["operative-latest"] + sorted(operative["mechanisms"])}


def _computed_result(computed, docs: list) -> dict:
    value, cites = computed
    if not all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
        return {"value": None, "grounded": False, "chain": [],
                "superseded": [], "note": "computed but uncitable"}
    chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
    return {"value": value, "grounded": True, "chain": chain,
            "superseded": [], "note": "computed across docs",
            "computed": True, "mechanisms": ["operative-computed"]}
