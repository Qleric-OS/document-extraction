"""Unified multi-document resolve with coverage ledger and corpus graph."""

from __future__ import annotations

import re as _re

from qleric import grounding, query
from qleric.documents import Document, Page
from qleric.layout.sentences import _sentences
from qleric.layout.tree import build_tree, find_node_for_span

from .contradict import detect_contradictions
from .patches import (
    _DATED,
    _abstain,
    _apply_section_patch,
    _canon_sec_id,
    _carry_visual,
    _cov_is_complete,
    _enrich_item,
    _extract_section_patches,
    _locate_verbatim,
    _mk_hit,
    _same_event,
)

_UNIFIED_SUPERSEDE_RE = _re.compile(
    r"(?i)\b(?:amendment|amended\s+and\s+restated|restatement|as\s+restated|"
    r"supersedes?\s+(?:and\s+replaces?\s+)?(?:in\s+its\s+entirety)?|"
    r"(?:first|second|third|fourth|fifth|1st|2nd|3rd)\s+amendment|"
    r"supplemental\s+(?:agreement|filing|instrument)|modification\s+(?:no\.?|#)?\s*\d+)\b"
)


def _resolve_unified(
    docs: list,
    field: dict,
    roles: list[str | None] | None,
    date_fields: list[dict],
    *,
    doc_ids: list[str] | tuple[str, ...] | None,
    coverage: str,
    reconcile: bool,
    max_cost_usd: float | None,
    corpus_graph,
    detect_contradictions: bool,
    comparator,
    deep: bool,
) -> dict:
    """Unified multi-document resolve carrying CoverageLedger, Decision Gates, and CorpusGraph."""
    if coverage not in ("fast", "full"):
        raise ValueError(f"invalid coverage {coverage!r}; expected 'fast' or 'full'")

    comp = field.get("compute")
    has_meta_fn = comp is not None and callable(getattr(comp, "is_metadata_span", None))
    has_conflict_fn = comp is not None and callable(getattr(comp, "find_conflict", None))
    has_cross_fn = comp is not None and callable(getattr(comp, "compute_cross_doc", None))
    has_echo_fn = comp is not None and callable(getattr(comp, "is_echo", None))
    has_delta_fn = comp is not None and callable(getattr(comp, "apply_delta", None))

    if doc_ids is not None:
        resolved_ids = [str(x) for x in doc_ids]
        if len(resolved_ids) != len(docs):
            raise ValueError(f"doc_ids length {len(resolved_ids)} != docs length {len(docs)}")
    elif corpus_graph is not None:
        by_obj = {id(cd.doc): cid for cid, cd in corpus_graph.docs.items()}
        resolved_ids = [by_obj.get(id(d), f"doc_{i}") for i, d in enumerate(docs)]
    else:
        resolved_ids = [f"doc_{i}" for i in range(len(docs))]

    texts = ["\n".join(p.text for p in d.pages) for d in docs]

    resolved_roles: list[str] = []
    if roles is not None:
        if len(roles) != len(docs):
            raise ValueError(f"roles length {len(roles)} != docs length {len(docs)}")
        for i, r in enumerate(roles):
            resolved_roles.append(r if r else ("base" if i == 0 else "amend"))
    elif corpus_graph is not None:
        for i, did in enumerate(resolved_ids):
            cd = corpus_graph.docs.get(did)
            resolved_roles.append(cd.role if cd is not None else ("base" if i == 0 else "amend"))
    else:
        for i in range(len(docs)):
            if i == 0:
                resolved_roles.append("base")
            else:
                head = ((docs[i].pages[0].text or "")[:800] if docs[i].pages else "")
                if _UNIFIED_SUPERSEDE_RE.search(head) or _extract_section_patches(texts[i]):
                    resolved_roles.append("amend")
                else:
                    resolved_roles.append("peer" if reconcile else "amend")

    qfields = [field] + date_fields
    starts: list[str | None] = []
    hits: list[dict] = []
    intra_conflicts: list[dict] = []
    doc_covs: dict[str, dict | None] = {}
    active_sec_ids: set[str] = set()
    active_sec_heading = ""

    def _has_doc_supersession(i: int, did: str) -> bool:
        if i == 0:
            return False
        rl = (resolved_roles[i] or "").lower()
        if rl.startswith(("amend", "restat", "supp")):
            return True
        head = ((docs[i].pages[0].text or "")[:800] if docs[i].pages else "")
        if _UNIFIED_SUPERSEDE_RE.search(head):
            return True
        if corpus_graph is not None:
            for ed in corpus_graph.cross_doc_overrides:
                if ed.source_doc_id == did and ed.target_doc_id in set(resolved_ids[:i]):
                    return True
        return False

    for i, doc in enumerate(docs):
        did = resolved_ids[i]
        rl = resolved_roles[i]
        res = query(
            doc,
            qfields,
            None,
            deep=deep,
            coverage=coverage,
            reconcile=reconcile,
            max_cost_usd=max_cost_usd,
            corpus_graph=corpus_graph,
            doc_id=did,
        )
        doc_covs[did] = res.get("meta", {}).get("coverage")
        got = (res["fields"] or {}).get(field["name"]) or {}
        sibs = [((res["fields"] or {}).get(d["name"]) or {}).get("value") for d in date_fields]
        starts.append(next((s for s in sibs if s), None))
        is_dated = bool(_DATED.search(texts[i]))

        if got.get("abstain_kind") == "CONFLICT_COEQUAL" or (
            got.get("decision") == "NEEDS_REVIEW" and got.get("alternatives")
        ):
            alts = [
                _enrich_item(
                    dict(a, doc=i),
                    doc_id=did,
                    role=rl,
                    order_index=i,
                    page_number=a.get("page_number"),
                )
                for a in (got.get("alternatives") or [])
            ]
            intra_conflicts.append({"doc": i, "doc_id": did, "alternatives": alts})

        direct_ok = False
        if got.get("value") is not None and got.get("grounded"):
            verb = got.get("verbatim") or ""
            loc = _locate_verbatim(verb, doc)
            if loc and not (has_meta_fn and comp.is_metadata_span(verb)):
                pg_num = got.get("page_number") or loc.get("page_number")
                sup_auth = _has_doc_supersession(i, did)
                if i > 0 and has_delta_fn and hits and hits[-1].get("value") is not None:
                    d_val = comp.apply_delta(str(hits[-1]["value"]), verb)
                    if d_val is not None:
                        direct_ok = True
                        hits.append(_mk_hit(i, d_val, verb, is_dated, ["operative-delta"], doc_id=did, role=rl, order_index=i, page_number=pg_num, has_supersession=True, computed=True, delta=True))
                if not direct_ok:
                    direct_ok = True
                    _hit = _mk_hit(i, got["value"], verb, is_dated, list(got.get("_mechanisms", [])), doc_id=did, role=rl, order_index=i, page_number=pg_num, has_supersession=sup_auth, computed=bool(got.get("computed")), spans=[str(s) for s in got["spans"]] if isinstance(got.get("spans"), list) and got["spans"] else None)
                    _carry_visual(_hit, got)
                    hits.append(_hit)
                    sec_nodes = find_node_for_span(build_tree(doc), verb)
                    if sec_nodes:
                        active_sec_ids = {_canon_sec_id(n.id) for n in sec_nodes}
                        active_sec_heading = sec_nodes[0].title

        if direct_ok or i == 0:
            continue

        patched = False
        if active_sec_ids and (rl.startswith(("amend", "restat", "supp")) or _UNIFIED_SUPERSEDE_RE.search((doc.pages[0].text or "")[:800] if doc.pages else "")):
            _phit = _apply_section_patch(doc, texts[i], active_sec_ids, active_sec_heading, qfields, field, i=i, did=did, role=rl, order_index=i, is_dated=is_dated)
            if _phit is not None:
                hits.append(_phit)
                patched = True
        if patched:
            continue

        if has_delta_fn and hits and hits[-1].get("value") is not None and (
            rl.startswith(("amend", "restat", "supp"))
            or _UNIFIED_SUPERSEDE_RE.search((doc.pages[0].text or "")[:800] if doc.pages else "")
        ):
            cur_val = str(hits[-1]["value"])
            for sent in _sentences(texts[i]):
                new_val = comp.apply_delta(cur_val, sent)
                if new_val is not None:
                    lh = _locate_verbatim(sent, doc)
                    if lh:
                        hits.append(_mk_hit(i, new_val, sent, is_dated, ["operative-delta"], doc_id=did, role=rl, order_index=i, page_number=lh.get("page_number", 1), has_supersession=True, computed=True, delta=True))
                        break

    # Peer attachment resolution via CorpusGraph when primary documents yielded no hit
    if not hits and corpus_graph is not None:
        seen_ids_set = set(resolved_ids)
        extra_idx = len(docs)
        for did in resolved_ids:
            for g in corpus_graph.resolved_by_doc.get(did, ()):
                tgt_id = g.target_doc_id
                if tgt_id in seen_ids_set or tgt_id not in corpus_graph.docs:
                    continue
                seen_ids_set.add(tgt_id)
                att_doc = corpus_graph.docs[tgt_id].doc
                att_res = query(
                    att_doc, qfields, None, deep=deep,
                    coverage=coverage, reconcile=reconcile, max_cost_usd=max_cost_usd,
                    corpus_graph=corpus_graph, doc_id=tgt_id,
                )
                doc_covs[tgt_id] = att_res.get("meta", {}).get("coverage")
                att_got = (att_res["fields"] or {}).get(field["name"]) or {}
                if att_got.get("value") is not None and att_got.get("grounded"):
                    verb = att_got.get("verbatim") or ""
                    loc = _locate_verbatim(verb, att_doc)
                    if loc and not (has_meta_fn and comp.is_metadata_span(verb)):
                        _ahit = _mk_hit(extra_idx, att_got["value"], verb, bool(_DATED.search("\n".join(p.text for p in att_doc.pages))), ["corpus-attachment-fallback"] + list(att_got.get("_mechanisms", [])), doc_id=tgt_id, role="attachment", order_index=corpus_graph.docs[tgt_id].order_index, page_number=att_got.get("page_number") or loc.get("page_number"), has_supersession=True, computed=bool(att_got.get("computed")), spans=[str(s) for s in att_got["spans"]] if isinstance(att_got.get("spans"), list) and att_got["spans"] else None)
                        _carry_visual(_ahit, att_got)
                        hits.append(_ahit)
                        extra_idx += 1

    deduped = [hits[0]] if hits else []
    for h in hits[1:]:
        if _same_event(h, deduped[-1]):
            continue
        deduped.append(h)
    hits = deduped

    all_cov_complete = bool(doc_covs) and all(_cov_is_complete(c) for c in doc_covs.values())
    has_unresolved_gap = bool(
        corpus_graph is not None
        and any(corpus_graph.unresolved_by_doc.get(did) for did in resolved_ids)
    )
    cov_summary = {"mode": coverage, "all_complete": all_cov_complete, "docs": doc_covs}

    if detect_contradictions:
        cd = globals()["detect_contradictions"](
            docs, field, roles=resolved_roles, comparator=comparator, deep=deep
        )
        if cd.get("contradiction"):
            enriched_alts = []
            for a in cd.get("alternatives", []):
                di = a.get("doc", 0)
                did = resolved_ids[di] if 0 <= di < len(resolved_ids) else f"doc_{di}"
                rl = resolved_roles[di] if 0 <= di < len(resolved_roles) else "peer"
                enriched_alts.append(_enrich_item(a, doc_id=did, role=rl, order_index=di, page_number=a.get("page_number")))
            cd["alternatives"] = enriched_alts
            cd["decision"] = "NEEDS_REVIEW"
            cd["doc_id"] = resolved_ids[0] if resolved_ids else "doc_0"
            cd["role"] = resolved_roles[0] if resolved_roles else "base"
            cd["order_index"] = 0
            cd["coverage"] = cov_summary
            return cd

    if intra_conflicts:
        last_ic = intra_conflicts[-1]
        if not hits or max(h["order_index"] for h in hits) <= last_ic["doc"]:
            return {
                "value": None,
                "grounded": False,
                "contradiction": True,
                "chain": [],
                "alternatives": last_ic["alternatives"],
                "superseded": [],
                "decision": "NEEDS_REVIEW",
                "doc_id": last_ic["doc_id"],
                "role": resolved_roles[last_ic["doc"]],
                "order_index": last_ic["doc"],
                "coverage": cov_summary,
                "note": "intra-document conflicting claims: abstained",
                "mechanisms": ["operative-abstain"],
            }

    if reconcile and len(hits) >= 2:
        for idx_h in range(1, len(hits)):
            prev_h, cur_h = hits[idx_h - 1], hits[idx_h]
            if not _same_event(prev_h, cur_h) and not cur_h.get("has_supersession"):
                return _abstain(
                    [_enrich_item({"doc": prev_h["doc"], "value": prev_h["value"], "verbatim": prev_h["verbatim"]}, doc_id=prev_h["doc_id"], role=prev_h["role"], order_index=prev_h["order_index"], page_number=prev_h.get("page_number")), _enrich_item({"doc": cur_h["doc"], "value": cur_h["value"], "verbatim": cur_h["verbatim"]}, doc_id=cur_h["doc_id"], role=cur_h["role"], order_index=cur_h["order_index"], page_number=cur_h.get("page_number"))],
                    [h["value"] for h in hits if h not in (prev_h, cur_h) and h.get("value") is not None],
                    doc_id=cur_h["doc_id"], role=cur_h["role"], order_index=cur_h["order_index"], coverage=cov_summary,
                    note="conflicting co-equal documents without supersession: abstained", contradiction=True,
                )

    if not hits:
        computed = comp.compute_cross_doc(texts, starts, resolved_roles) if has_cross_fn else None
        if computed:
            value, cites = computed
            if not all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                return {
                    "value": None, "grounded": False, "chain": [], "superseded": [],
                    "decision": "NEEDS_REVIEW", "doc_id": resolved_ids[0] if resolved_ids else "doc_0",
                    "role": resolved_roles[0] if resolved_roles else "base", "order_index": 0,
                    "coverage": cov_summary, "note": "computed but uncitable",
                }
            chain = [
                _enrich_item(
                    {"doc": c["doc"], "verbatim": c["verbatim"]},
                    doc_id=resolved_ids[c["doc"]],
                    role=resolved_roles[c["doc"]],
                    order_index=c["doc"],
                    page_number=None,
                )
                for c in cites
            ]
            last_di = cites[-1]["doc"]
            return {
                "value": value,
                "grounded": True,
                "chain": chain,
                "superseded": [],
                "decision": "VERIFIED" if (coverage == "full" and all_cov_complete) else "VERIFIED_FAST",
                "doc_id": resolved_ids[last_di],
                "role": resolved_roles[last_di],
                "order_index": last_di,
                "coverage": cov_summary,
                "note": "computed across docs",
                "computed": True,
                "mechanisms": ["operative-computed"],
            }
        abs_dec = (
            "ABSTAIN_CERTIFIED"
            if (coverage == "full" and all_cov_complete and not has_unresolved_gap)
            else "NEEDS_REVIEW"
        )
        return {
            "value": None,
            "grounded": False,
            "chain": [],
            "superseded": [],
            "decision": abs_dec,
            "doc_id": resolved_ids[0] if resolved_ids else "doc_0",
            "role": resolved_roles[0] if resolved_roles else "base",
            "order_index": 0,
            "coverage": cov_summary,
            "note": "no grounded value in any doc",
        }

    amend_hits = [h for h in hits if (h["role"] or "").startswith("amend")]
    if (len(amend_hits) >= 2 and not _same_event(amend_hits[-1], amend_hits[-2])
            and not amend_hits[-1]["dated"] and not amend_hits[-2]["dated"]):
        earlier, last = amend_hits[-2], amend_hits[-1]
        return _abstain(
            [_enrich_item({"doc": earlier["doc"], "value": earlier["value"], "verbatim": earlier["verbatim"]}, doc_id=earlier["doc_id"], role=earlier["role"], order_index=earlier["order_index"], page_number=earlier.get("page_number")), _enrich_item({"doc": last["doc"], "value": last["value"], "verbatim": last["verbatim"]}, doc_id=last["doc_id"], role=last["role"], order_index=last["order_index"], page_number=last.get("page_number"))],
            [h["value"] for h in hits if h not in (earlier, last) and h.get("value") is not None],
            doc_id=last["doc_id"], role=last["role"], order_index=last["order_index"], coverage=cov_summary,
            note="conflicting undated amendments: abstained",
        )

    operative = hits[-1]
    chain_out = []
    for h in hits:
        _ci = {"doc": h["doc"], "value": h["value"], "verbatim": h["verbatim"]}
        if isinstance(h.get("spans"), list) and h["spans"]:
            _ci["spans"] = [str(s) for s in h["spans"]]
        if h.get("computed"):
            _ci["computed"] = True
        if h.get("delta"):
            _ci["delta"] = True
        _carry_visual(_ci, h)
        chain_out.append(_enrich_item(_ci, doc_id=h["doc_id"], role=h["role"], order_index=h["order_index"], page_number=h.get("page_number")))
    if operative.get("value") is None:
        return {
            "value": None,
            "grounded": False,
            "deleted": True,
            "chain": chain_out,
            "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
            "decision": "VERIFIED" if (coverage == "full" and all_cov_complete) else "VERIFIED_FAST",
            "doc_id": operative["doc_id"],
            "role": operative["role"],
            "order_index": operative["order_index"],
            "page_number": operative.get("page_number"),
            "coverage": cov_summary,
            "note": "voided by section patch",
            "mechanisms": list(operative.get("mechanisms", [])),
        }

    if comp and all(h.get("value") is not None for h in hits):
        if has_conflict_fn:
            conflict_alts = comp.find_conflict(texts, resolved_roles)
            if conflict_alts:
                return _abstain(
                    conflict_alts,
                    [h["value"] for h in hits if h.get("value") is not None],
                    doc_id=operative["doc_id"], role=operative["role"], order_index=operative["order_index"], coverage=cov_summary,
                    note="conflicting derived counts: abstained",
                )
        if has_cross_fn:
            computed = comp.compute_cross_doc(texts, starts, resolved_roles)
            if computed is not None:
                value, cites = computed
                if all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                    over = all(h.get("computed") or (has_echo_fn and comp.is_echo(h["value"], starts)) for h in hits)
                    if over:
                        c_chain = [
                            _enrich_item(
                                {"doc": c["doc"], "verbatim": c["verbatim"]},
                                doc_id=resolved_ids[c["doc"]],
                                role=resolved_roles[c["doc"]],
                                order_index=c["doc"],
                                page_number=None,
                            )
                            for c in cites
                        ]
                        return {
                            "value": value,
                            "grounded": True,
                            "chain": c_chain,
                            "superseded": list(dict.fromkeys([h["value"] for h in hits if h["value"] != value])),
                            "decision": "VERIFIED" if (coverage == "full" and all_cov_complete) else "VERIFIED_FAST",
                            "doc_id": operative["doc_id"],
                            "role": operative["role"],
                            "order_index": operative["order_index"],
                            "page_number": operative.get("page_number"),
                            "coverage": cov_summary,
                            "note": "computed across docs",
                            "computed": True,
                            "mechanisms": ["operative-computed"],
                        }

    res_out = {
        "value": operative["value"],
        "grounded": True,
        "verbatim": operative.get("verbatim"),
        "chain": chain_out,
        "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
        "decision": "VERIFIED" if (coverage == "full" and all_cov_complete) else "VERIFIED_FAST",
        "doc_id": operative["doc_id"],
        "role": operative["role"],
        "order_index": operative["order_index"],
        "page_number": operative.get("page_number"),
        "coverage": cov_summary,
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
