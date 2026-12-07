"""Fail-closed Decision Gate: per-field and document VERIFIED / NEEDS_REVIEW / ABSTAIN."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from .. import grounding
from ..documents import Document, Page
from ..layout.graph import (
    _OVERRIDE_DEFER_RE,
    DocumentGraph,
    _canon_bare,
    _canon_nid,
    build_graph,
)
from ..layout.tree import SectionNode, find_node_for_span, iter_nodes
from .invariants import check_invariants
from .reconcile import _LOCAL_SUPERSEDE_RE, reconcile_candidates


# Unified per-field and document Decision Gate values
VERIFIED = "VERIFIED"
VERIFIED_FAST = "VERIFIED_FAST"
ABSTAIN_CERTIFIED = "ABSTAIN_CERTIFIED"
NEEDS_REVIEW = "NEEDS_REVIEW"
DECISIONS = frozenset({VERIFIED, VERIFIED_FAST, ABSTAIN_CERTIFIED, NEEDS_REVIEW})


_CONFLICT_ABSTAIN = "CONFLICT_COEQUAL"


_CERTIFIED_STATES = frozenset({"SCREENED_DETERMINISTIC", "SCREENED_MAP", "INSPECTED_DEEP", "SKIPPED_SPARSE", "SKIPPED_LOW_QUALITY_SCAN"})


_READABLE_INSPECTED = frozenset({"SCREENED_DETERMINISTIC", "SCREENED_MAP", "INSPECTED_DEEP"})


def _field_keywords(field: dict[str, Any]) -> list[str]:
    raw: list[str] = []
    for k in (
        *(field.get("anchors") or ()),
        *(field.get("headings") or ()),
        *(field.get("retrieve") or ()),
    ):
        ks = str(k or "").strip().lower()
        if len(ks) >= 3:
            raw.append(ks)
    return list(dict.fromkeys(raw))


def scan_field_candidates(
    doc: Document,
    field: dict[str, Any],
    *,
    graph: DocumentGraph | None = None,
    max_chunks: int = 80,
) -> list[dict[str, Any]]:
    """Deterministic $0 multi-section candidate scan using offline extractors + DAG override targets."""
    # Only scan deterministically when field carries local/kv/table/extractor cues
    strat = field.get("strategy", "llm")
    if strat not in ("local", "kv", "table", "llm"):
        return []
    has_local_spec = bool(
        strat != "llm"
        or field.get("normalize")
        or field.get("anchors")
        or field.get("headings")
        or callable(field.get("clean"))
    )
    if not has_local_spec:
        return []

    from ..core import query

    g = graph or build_graph(doc)
    kws = _field_keywords(field)

    # Identify all nodes that participate in overrides so buried overrides are never skipped
    override_nids: set[str] = set()
    for gid, _, _ in g.global_overrides:
        override_nids.add(_canon_nid(gid))
    for edges in g.incoming_overrides.values():
        for ed in edges:
            override_nids.add(_canon_nid(ed.source_id))
    for edges in g.outgoing.values():
        for ed in edges:
            if ed.kind == "override":
                override_nids.add(_canon_nid(ed.source_id))
                override_nids.add(_canon_nid(ed.target_id))

    scan_nodes: list[SectionNode] = []
    for n in iter_nodes(g.tree):
        if n.id == "root":
            continue
        txt = "\n".join(x for x in (n.title, n.body) if x and x.strip()).strip()
        if not txt:
            continue
        nc = _canon_nid(n.id)
        low = txt.lower()
        is_ov_node = nc in override_nids
        kw_hit = (not kws) or any(k in low for k in kws)
        if kw_hit or is_ov_node:
            scan_nodes.append(n)

    # Fallback to flat pages if section tree has < 2 nodes
    raw_items: list[tuple[str | None, int, str]] = []
    if len(scan_nodes) >= 2:
        for n in scan_nodes[:max_chunks]:
            txt = "\n".join(x for x in (n.title, n.body) if x and x.strip()).strip()
            raw_items.append((n.id, n.page_start, txt))
    else:
        for p in doc.pages:
            if p.sparse or not (p.text or "").strip():
                continue
            low = p.text.lower()
            if (not kws) or any(k in low for k in kws) or _OVERRIDE_DEFER_RE.search(p.text) or _LOCAL_SUPERSEDE_RE.search(p.text):
                raw_items.append((None, p.number, p.text))
            if len(raw_items) >= max_chunks:
                break

    if not raw_items:
        return []

    local_f = dict(field)
    if local_f.get("strategy", "llm") == "llm":
        local_f["strategy"] = "local"
    fn = local_f["name"]

    cands: list[dict[str, Any]] = []
    for nid, pno, txt in raw_items:
        sub_doc = Document(format=doc.format, pages=[Page(number=pno, text=txt)])
        sub_res = query(sub_doc, [local_f], deep=False)
        got = (sub_res.get("fields") or {}).get(fn) or {}
        if not got.get("grounded") or got.get("value") is None:
            continue
        verb = str(got.get("verbatim") or "").strip()
        if not verb:
            continue
        target_pages = [p for p in doc.pages if p.number == pno] or doc.pages
        loc = grounding.locate(verb, target_pages, exact=True, ocr_tolerant=True)
        if not loc:
            loc = grounding.locate(verb, doc.pages, exact=True, ocr_tolerant=True)
        if not loc:
            continue
        cands.append({
            "value": got["value"],
            "verbatim": verb,
            "page_number": loc["page_number"],
            "node_id": nid,
            "source": got.get("source", "local"),
            "confidence": got.get("confidence", "high"),
            "computed": bool(got.get("computed")),
        })
    return cands


def _check_override_targets_for_field(
    doc: Document,
    field: dict[str, Any],
    cur_res: dict[str, Any],
    graph: DocumentGraph,
) -> list[dict[str, Any]]:
    """Fast targeted scan of incoming override sections when a local field already has a hit."""
    verb = str(cur_res.get("verbatim") or "")
    if not verb:
        return []
    nodes = find_node_for_span(graph.tree, verb)
    if not nodes:
        return []
    overriders: list[SectionNode] = []
    seen_ids: set[str] = set()
    for tn in nodes:
        for key in (_canon_nid(tn.id), _canon_bare(tn.id)):
            for ed in graph.incoming_overrides.get(key, ()):
                sc = _canon_nid(ed.source_id)
                sn = graph.nodes_by_canon.get(sc)
                if sn is not None and sn.id not in seen_ids:
                    seen_ids.add(sn.id)
                    overriders.append(sn)
        for ed in graph.outgoing.get(_canon_nid(tn.id), ()):
            if ed.kind == "override" and _OVERRIDE_DEFER_RE.search(ed.verbatim):
                sc = _canon_nid(ed.target_id)
                sn = graph.nodes_by_canon.get(sc)
                if sn is not None and sn.id not in seen_ids:
                    seen_ids.add(sn.id)
                    overriders.append(sn)
    for gid, _, _ in graph.global_overrides:
        gn = graph.nodes_by_canon.get(_canon_nid(gid))
        if gn is not None and gn.id not in seen_ids:
            seen_ids.add(gn.id)
            overriders.append(gn)
    if not overriders:
        return []

    from ..core import query

    local_f = dict(field)
    if local_f.get("strategy", "llm") == "llm":
        local_f["strategy"] = "local"
    fn = local_f["name"]
    out: list[dict[str, Any]] = []
    for sn in overriders:
        txt = "\n".join(x for x in (sn.title, sn.body) if x and x.strip()).strip()
        if not txt:
            continue
        sub_doc = Document(format=doc.format, pages=[Page(number=sn.page_start, text=txt)])
        sub_res = query(sub_doc, [local_f], deep=False)
        got = (sub_res.get("fields") or {}).get(fn) or {}
        if got.get("grounded") and got.get("value") is not None and got.get("verbatim"):
            loc = grounding.locate(str(got["verbatim"]), doc.pages, exact=True, ocr_tolerant=True)
            if loc:
                out.append({
                    "value": got["value"],
                    "verbatim": str(got["verbatim"]),
                    "page_number": loc["page_number"],
                    "node_id": sn.id,
                    "source": got.get("source", "local"),
                    "confidence": got.get("confidence", "high"),
                })
    return out


def verify_result(
    result: dict[str, Any],
    doc: Document,
    fields: Sequence[dict[str, Any]] | None = None,
    *,
    invariants: Sequence = (),
    reconcile: bool = False,
    graph: DocumentGraph | None = None,
    deep_nli: bool = False,
    comparator: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    """Reconcile multi-claim overrides/conflicts, run $0 invariants, and emit fail-closed Decision Gates."""
    fields_dict = result.get("fields")
    meta = result.get("meta")
    if not isinstance(fields_dict, dict) or not isinstance(meta, dict):
        return result

    field_by_name = {f["name"]: f for f in (fields or ())}
    has_raw_cands = any(
        isinstance(r, dict) and r.get("_candidates") for r in fields_dict.values()
    )
    need_reconcile = bool(reconcile or has_raw_cands)

    cov = meta.get("coverage") if isinstance(meta.get("coverage"), dict) else {}
    full_cov = (
        cov.get("mode") == "full"
        and cov.get("coverage_ratio") == 1.0
        and not cov.get("budget_exceeded")
        and not cov.get("uninspected_pages")
        and not cov.get("low_quality_scan_pages")
        and not cov.get("uninspected_visual_pages")
    )

    g_obj = graph
    if need_reconcile or (full_cov and any(
        isinstance(r, dict) and r.get("grounded") for r in fields_dict.values()
    )):
        if g_obj is None and (need_reconcile or has_raw_cands):
            g_obj = build_graph(doc)

    # 1. Reconcile multi-candidate / override claims when active
    if need_reconcile:
        if g_obj is None:
            g_obj = build_graph(doc)
        for fn, r in list(fields_dict.items()):
            if not isinstance(r, dict):
                continue
            fspec = field_by_name.get(fn) or {"name": fn}
            cands: list[dict[str, Any]] = []
            raw_c = r.pop("_candidates", None)
            if isinstance(raw_c, list):
                cands.extend(raw_c)
            if r.get("grounded") and r.get("value") is not None and r.get("verbatim") and not isinstance(r.get("value"), list):
                cands.append({
                    "value": r["value"],
                    "verbatim": r["verbatim"],
                    "page_number": r.get("page_number"),
                    "source": r.get("source"),
                    "confidence": r.get("confidence"),
                    "bbox": r.get("bbox"),
                    "computed": bool(r.get("computed")),
                })
            if reconcile:
                cands.extend(scan_field_candidates(doc, fspec, graph=g_obj))
            elif r.get("grounded") and not raw_c and fspec.get("strategy", "llm") != "llm":
                cands.extend(_check_override_targets_for_field(doc, fspec, r, g_obj))

            if len(cands) >= 2:
                rec = reconcile_candidates(
                    doc, fspec, cands, graph=g_obj, deep_nli=deep_nli, comparator=comparator
                )
                if rec["status"] == "conflict":
                    fields_dict[fn] = {
                        "value": None,
                        "grounded": False,
                        "source": r.get("source", fspec.get("strategy", "llm")),
                        "confidence": "none",
                        "conflict": True,
                        "alternatives": rec["alternatives"],
                        "superseded": rec["superseded"],
                        "override_edges": rec["override_edges"],
                        "abstain_kind": _CONFLICT_ABSTAIN,
                        "note": rec["note"],
                    }
                elif rec["status"] == "override":
                    w = rec["winner"]
                    updated = dict(r)
                    updated["value"] = w["value"]
                    updated["verbatim"] = w["verbatim"]
                    updated["page_number"] = w["page_number"]
                    updated["grounded"] = True
                    updated["confidence"] = w.get("confidence", r.get("confidence", "high"))
                    updated["source"] = w.get("source") or r.get("source", "local")
                    if w.get("bbox"):
                        updated["bbox"] = w["bbox"]
                    elif w.get("verbatim") != r.get("verbatim"):
                        updated.pop("bbox", None)
                    updated["override_resolved"] = True
                    updated["chain"] = rec["chain"]
                    updated["superseded"] = rec["superseded"]
                    updated["override_edges"] = rec["override_edges"]
                    fields_dict[fn] = updated
    else:
        for r in fields_dict.values():
            if isinstance(r, dict):
                r.pop("_candidates", None)

    # 2. Evaluate declarative $0 cross-field invariants
    violations = check_invariants(fields_dict, invariants) if invariants else []
    inv_by_field: dict[str, list[dict[str, Any]]] = {}
    for v in violations:
        for fn in v.get("fields") or ():
            inv_by_field.setdefault(fn, []).append(v)

    for fn, r in fields_dict.items():
        if isinstance(r, dict) and fn in inv_by_field:
            r["invariant_violations"] = inv_by_field[fn]

    # 3. Coverage completeness check (never trust cached ratio if page_states disagrees)
    cov_complete = False
    if full_cov:
        pstates = cov.get("page_states")
        if isinstance(pstates, dict) and pstates:
            all_done = all(str(st) in _CERTIFIED_STATES for st in pstates.values())
            readable_cnt = sum(1 for st in pstates.values() if st not in ("SKIPPED_SPARSE", "SKIPPED_LOW_QUALITY_SCAN"))
            insp_cnt = sum(1 for st in pstates.values() if st in _READABLE_INSPECTED)
            cov_complete = all_done and len(pstates) == len(doc.pages) and (readable_cnt == 0 or insp_cnt == readable_cnt)
        else:
            cov_complete = True

    # 4. Emit fail-closed per-field & doc Decision Gates
    conflict_fields: list[str] = []
    review_fields: dict[str, str] = {}
    grounded_count = 0

    for fn, r in fields_dict.items():
        if not isinstance(r, dict):
            continue
        if r.get("conflict"):
            r["decision"] = NEEDS_REVIEW
            conflict_fields.append(fn)
            review_fields[fn] = r.get("abstain_kind") or _CONFLICT_ABSTAIN
            continue
        if r.get("invariant_violations"):
            r["decision"] = NEEDS_REVIEW
            review_fields[fn] = "INVARIANT_VIOLATION"
            if r.get("grounded") and r.get("value") is not None:
                grounded_count += 1
            continue
        if r.get("grounded") and r.get("value") is not None:
            grounded_count += 1
            r["decision"] = VERIFIED if cov_complete else VERIFIED_FAST
        else:
            ak = r.get("abstain_kind")
            if ak == "CERTIFIED_ABSENT" and cov_complete:
                r["decision"] = ABSTAIN_CERTIFIED
            else:
                r["decision"] = NEEDS_REVIEW
                review_fields[fn] = str(ak or "UNVERIFIED")

    meta["grounding_rate"] = f"{grounded_count}/{len(fields_dict)}"
    if violations:
        meta["invariant_violations"] = violations

    if review_fields or violations:
        meta["decision"] = NEEDS_REVIEW
        meta["review"] = {
            "conflict_fields": conflict_fields,
            "invariant_violations": violations,
            "external_gaps": list(meta.get("external_gaps") or ()),
            "uninspected_pages": list(cov.get("uninspected_pages") or ()),
            "low_quality_scan_pages": list(cov.get("low_quality_scan_pages") or ()),
            "review_fields": review_fields,
        }
    elif cov_complete:
        meta["decision"] = VERIFIED
    else:
        meta["decision"] = VERIFIED_FAST
    return result
