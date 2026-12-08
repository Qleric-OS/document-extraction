"""Operative resolution: fast path plus unified multi-document resolve.

Takes documents in precedence order (base first, revisions after) and returns
the operative value for one field plus its derivation chain. Adjacent
duplicate values collapse. Undated conflicting revisions abstain.
Supports section-addressed delete/replace patches, opt-in relative delta hooks
(ComputeHook.apply_delta), and cross-clause/cross-doc contradiction abstention.

Domain-free: sibling field defs arrive via `date_fields` param or the
field's compute hook. This package imports no pack or primitive.
"""

from __future__ import annotations

from qleric import grounding, query
from qleric.documents import Document, Page
from qleric.layout.sentences import _sentences
from qleric.layout.tree import build_tree, find_node_for_span
from qleric.types import validate_fields

from .contradict import (
    _HEAD_START_RE,
    _NLI_SYSTEM,
    _claims_conflict,
    _clause_polarity,
    _co_equal_docs,
    _contra_out,
    _exact_cand_span,
    _is_qualified_cand,
    _llm_nli_comparator,
    _section_chunks,
    _split_prose_sentences,
    _unfold_wraps,
    detect_contradictions,
)
from .patches import (
    _DATED,
    _FULL_REPLACE_CUE_RE,
    _PATCH_DELETE_RE,
    _PATCH_IMP_REPLACE_RE,
    _PATCH_REPLACE_RE,
    _REPLACE_CUE_RE,
    _SEC_ID,
    _SEC_ID_EXTRACT_RE,
    _SEC_KIND,
    _SEC_PREFIX_STRIP_RE,
    _SEC_REF,
    _TRAILING_STOP,
    _abstain,
    _apply_section_patch,
    _canon_sec_id,
    _carry_visual,
    _cov_is_complete,
    _enrich_item,
    _extract_section_patches,
    _locate_verbatim,
    _mk_hit,
    _same,
    _same_event,
    _VISUAL_KEYS,
)
from .unified import _UNIFIED_SUPERSEDE_RE, _resolve_unified
from .contradict import _DOUBLE_NEG_RE, _NEG_POLARITY_RE, _POS_POLARITY_RE  # noqa: E402

def resolve(
    docs: list,
    field: dict,
    roles: list[str | None] | None = None,
    date_fields: list[dict] | None = None,
    *,
    detect_contradictions: bool = False,
    comparator=None,
    deep: bool = False,
    doc_ids: list[str] | tuple[str, ...] | None = None,
    coverage: str = "fast",
    reconcile: bool = False,
    max_cost_usd: float | None = None,
    corpus_graph=None,
) -> dict:
    """Resolve the operative value for `field` across `docs` in order.

    Supports section-addressed delete/replace patches, opt-in relative deltas
    (`ComputeHook.apply_delta`), L4 contradiction abstention, and unified
    `coverage="full"` + `reconcile=True` Decision Gates + `CorpusGraph`.
    """
    comp = field.get("compute")
    if date_fields is None:
        date_fields = list(comp.sibling_fields()) if (comp and hasattr(comp, "sibling_fields")) else []
    date_fields = [d for d in date_fields if d.get("name") != field.get("name")]
    validate_fields([field] + date_fields)

    unified = bool(
        coverage != "fast"
        or reconcile
        or doc_ids is not None
        or corpus_graph is not None
        or max_cost_usd is not None
    )
    if unified:
        return _resolve_unified(
            docs,
            field,
            roles,
            date_fields,
            doc_ids=doc_ids,
            coverage=coverage,
            reconcile=reconcile,
            max_cost_usd=max_cost_usd,
            corpus_graph=corpus_graph,
            detect_contradictions=detect_contradictions,
            comparator=comparator,
            deep=deep,
        )

    if roles is None:
        roles = ["base"] + ["amend"] * (len(docs) - 1)

    has_meta_fn = comp is not None and callable(getattr(comp, "is_metadata_span", None))
    has_conflict_fn = comp is not None and callable(getattr(comp, "find_conflict", None))
    has_cross_fn = comp is not None and callable(getattr(comp, "compute_cross_doc", None))
    has_echo_fn = comp is not None and callable(getattr(comp, "is_echo", None))
    has_delta_fn = comp is not None and callable(getattr(comp, "apply_delta", None))

    texts = ["\n".join(p.text for p in d.pages) for d in docs]
    qfields = [field] + date_fields
    starts: list[str | None] = []
    hits: list[dict] = []
    active_sec_ids: set[str] = set()
    active_sec_heading = ""

    for i, doc in enumerate(docs):
        res = query(doc, qfields, None, deep=False)
        got = (res["fields"] or {}).get(field["name"]) or {}
        sibs = [((res["fields"] or {}).get(d["name"]) or {}).get("value") for d in date_fields]
        starts.append(next((s for s in sibs if s), None))
        is_dated = bool(_DATED.search(texts[i]))

        direct_ok = False
        if got.get("value") is not None and got.get("grounded"):
            verb = got.get("verbatim") or ""
            if _locate_verbatim(verb, doc) and not (has_meta_fn and comp.is_metadata_span(verb)):
                if i == 0 or (roles[i] or "").startswith("amend"):
                    # If opt-in apply_delta recognizes this span as a relative delta, compose over base
                    if i > 0 and has_delta_fn and hits and hits[-1].get("value") is not None:
                        d_val = comp.apply_delta(str(hits[-1]["value"]), verb)
                        if d_val is not None:
                            direct_ok = True
                            hits.append(_mk_hit(i, d_val, verb, is_dated, ["operative-delta"], computed=True, delta=True))
                    if not direct_ok:
                        direct_ok = True
                        _fhit = _mk_hit(i, got["value"], verb, is_dated, list(got.get("_mechanisms", [])), computed=bool(got.get("computed")), spans=[str(s) for s in got["spans"]] if isinstance(got.get("spans"), list) and got["spans"] else None)
                        _carry_visual(_fhit, got)
                        hits.append(_fhit)
                        sec_nodes = find_node_for_span(build_tree(docs[i]), verb)
                        if sec_nodes:
                            active_sec_ids = {_canon_sec_id(n.id) for n in sec_nodes}
                            active_sec_heading = sec_nodes[0].title
        if direct_ok or i == 0 or not (roles[i] or "").startswith("amend"):
            continue

        # Slice 7.1: section-addressed delete / replace patches targeting active section IDs
        patched = False
        if active_sec_ids:
            _phit = _apply_section_patch(doc, texts[i], active_sec_ids, active_sec_heading, qfields, field, i=i, is_dated=is_dated)
            if _phit is not None:
                hits.append(_phit)
                patched = True
        if patched:
            continue

        # Slice 7.2: opt-in relative delta arithmetic hook
        if has_delta_fn and hits and hits[-1].get("value") is not None:
            cur_val = str(hits[-1]["value"])
            for sent in _sentences(texts[i]):
                new_val = comp.apply_delta(cur_val, sent)
                if new_val is not None and _locate_verbatim(sent, doc):
                    hits.append(_mk_hit(i, new_val, sent, is_dated, ["operative-delta"], computed=True, delta=True))
                    break

    # Adjacent duplicates collapse; non-adjacent repeats (reverts) keep the full chain.
    deduped = [hits[0]] if hits else []
    for h in hits[1:]:
        if _same_event(h, deduped[-1]):
            continue
        deduped.append(h)
    hits = deduped

    if detect_contradictions:
        cd = globals()["detect_contradictions"](
            docs, field, roles=roles, comparator=comparator, deep=deep
        )
        if cd.get("contradiction"):
            return cd

    if not hits:
        computed = comp.compute_cross_doc(texts, starts, roles) if has_cross_fn else None
        if computed:
            value, cites = computed
            if not all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                return {"value": None, "grounded": False, "chain": [],
                        "superseded": [], "note": "computed but uncitable"}
            chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
            return {"value": value, "grounded": True, "chain": chain,
                    "superseded": [], "note": "computed across docs",
                    "computed": True, "mechanisms": ["operative-computed"]}
        return {"value": None, "grounded": False, "chain": [],
                "superseded": [], "note": "no grounded value in any doc"}

    amend_hits = [h for h in hits if (roles[h["doc"]] or "").startswith("amend")]
    if (len(amend_hits) >= 2 and not _same_event(amend_hits[-1], amend_hits[-2])
            and not amend_hits[-1]["dated"] and not amend_hits[-2]["dated"]):
        earlier, last = amend_hits[-2], amend_hits[-1]
        return {
            "value": None,
            "grounded": False,
            "chain": [],
            "alternatives": [
                {"doc": earlier["doc"], "value": earlier["value"], "verbatim": earlier["verbatim"]},
                {"doc": last["doc"], "value": last["value"], "verbatim": last["verbatim"]},
            ],
            "superseded": [h["value"] for h in hits if h not in (earlier, last) and h.get("value") is not None],
            "note": "conflicting undated amendments: abstained",
            "mechanisms": ["operative-abstain"],
        }

    operative = hits[-1]
    def _fast_chain() -> list:
        _out = []
        for h in hits:
            _ci = {"doc": h["doc"], "value": h["value"], "verbatim": h["verbatim"]}
            if isinstance(h.get("spans"), list) and h["spans"]:
                _ci["spans"] = [str(s) for s in h["spans"]]
            if h.get("computed"):
                _ci["computed"] = True
            if h.get("delta"):
                _ci["delta"] = True
            _carry_visual(_ci, h)
            _out.append(_ci)
        return _out
    if operative.get("value") is None:
        return {
            "value": None,
            "grounded": False,
            "deleted": True,
            "chain": _fast_chain(),
            "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
            "note": "voided by section patch",
            "mechanisms": list(operative.get("mechanisms", [])),
        }

    if comp and all(h.get("value") is not None for h in hits):
        if has_conflict_fn:
            conflict_alts = comp.find_conflict(texts, roles)
            if conflict_alts:
                return {
                    "value": None,
                    "grounded": False,
                    "chain": [],
                    "alternatives": conflict_alts,
                    "superseded": [h["value"] for h in hits if h.get("value") is not None],
                    "note": "conflicting derived counts: abstained",
                    "mechanisms": ["operative-abstain"],
                }
        if has_cross_fn:
            computed = comp.compute_cross_doc(texts, starts, roles)
            if computed is not None:
                value, cites = computed
                if all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                    over = all(h.get("computed") or (has_echo_fn and comp.is_echo(h["value"], starts)) for h in hits)
                    if over:
                        chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
                        return {
                            "value": value,
                            "grounded": True,
                            "chain": chain,
                            "superseded": list(dict.fromkeys(
                                [h["value"] for h in hits if h["value"] != value]
                            )),
                            "note": "computed across docs",
                            "computed": True,
                            "mechanisms": ["operative-computed"],
                        }

    res_out = {
        "value": operative["value"],
        "grounded": True,
        "verbatim": operative.get("verbatim"),
        "chain": _fast_chain(),
        "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
        "mechanisms": (
            list(operative["mechanisms"])
            if any(m.startswith("operative-") for m in operative["mechanisms"])
            else ["operative-latest"] + sorted(operative["mechanisms"])
        ),
    }
    if isinstance(operative.get("spans"), list) and operative["spans"]:
        res_out["spans"] = [str(s) for s in operative["spans"]]
    if operative.get("computed") or operative.get("delta"):
        res_out["computed"] = True
    _carry_visual(res_out, operative)
    return res_out

__all__ = [
    "resolve",
    "detect_contradictions",
    "_resolve_unified",
    "_extract_section_patches",
    "_canon_sec_id",
    "_same",
    "_locate_verbatim",
    "_clause_polarity",
    "_claims_conflict",
    "_same_event",
    "_unfold_wraps",
    "_split_prose_sentences",
    "_is_qualified_cand",
    "_section_chunks",
    "_llm_nli_comparator",
    "_co_equal_docs",
    "_exact_cand_span",
    "_contra_out",
    "_cov_is_complete",
    "_enrich_item",
    "_carry_visual",
    "_VISUAL_KEYS",
    "_DATED",
    "_SEC_KIND",
    "_SEC_ID",
    "_SEC_REF",
    "_TRAILING_STOP",
    "_PATCH_REPLACE_RE",
    "_PATCH_IMP_REPLACE_RE",
    "_REPLACE_CUE_RE",
    "_FULL_REPLACE_CUE_RE",
    "_PATCH_DELETE_RE",
    "_SEC_ID_EXTRACT_RE",
    "_SEC_PREFIX_STRIP_RE",
    "_DOUBLE_NEG_RE",
    "_NEG_POLARITY_RE",
    "_POS_POLARITY_RE",
    "_HEAD_START_RE",
    "_UNIFIED_SUPERSEDE_RE",
    "_NLI_SYSTEM",
    "_mk_hit",
    "_abstain",
    "_apply_section_patch",
]
