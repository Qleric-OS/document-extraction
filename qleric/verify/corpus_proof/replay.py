from __future__ import annotations
"""Corpus proof replay: quote checks and offline bundle verification."""
"""Multi-document cryptographic corpus proof bundles: offline $0 export and tamper-evident replay."""

import copy
import hashlib
import json
import time
from typing import Any, Sequence

from ... import grounding
from ...documents import Document, Page
from ...tables.reconcile import _canon_row_key, _parse_col_period_and_qual, _parse_prose_number
from ..gate import (
    ABSTAIN_CERTIFIED,
    DECISIONS,
    NEEDS_REVIEW,
    VERIFIED,
    VERIFIED_FAST,
    _CERTIFIED_STATES,
    _READABLE_INSPECTED,
)
from ..invariants import _serialize_invariant, check_invariants
from ..proof import _json_safe, _quote_segments, _split_all, _value_matches_verbatim, _verbatim_locates, _verify_bboxes, doc_digest, _check_visual_crop

from .export import _check_doc_coverage, _normalize_docs, _replay_table_prose_rules, corpus_digest
def _check_quote(verb: Any, doc: Document, page_num: Any) -> tuple[bool, Page | None]:
    if not isinstance(verb, str) or not verb.strip():
        return False, None
    pages_by_num = {p.number: p for p in doc.pages}
    if isinstance(page_num, int):
        pg = pages_by_num.get(page_num)
        if pg is None:
            return False, None
        hit = grounding.locate(verb, [pg], exact=True, ocr_tolerant=True)
        if hit is not None:
            return True, pg
        segs = _quote_segments(verb)
        if len(segs) <= 1:
            return False, None
        probes = _split_all(verb)
        if not any(grounding.locate(s, [pg], exact=True, ocr_tolerant=True) is not None for s in probes):
            return False, None
        if all(grounding.locate(s, doc.pages, exact=True, ocr_tolerant=True) is not None for s in segs):
            return True, pg
        return False, None
    hit = grounding.locate(verb, doc.pages, exact=True, ocr_tolerant=True)
    if hit:
        return True, pages_by_num.get(hit["page_number"])
    segs = _quote_segments(verb)
    if len(segs) <= 1:
        return False, None
    if all(grounding.locate(s, doc.pages, exact=True, ocr_tolerant=True) is not None for s in segs):
        h0 = grounding.locate(segs[0], doc.pages, exact=True, ocr_tolerant=True)
        return True, pages_by_num.get(h0["page_number"]) if h0 else None
    return False, None


def verify_corpus_proof(
    bundle: dict[str, Any],
    docs: dict[str, Document] | Sequence[Any],
    *,
    roles: Sequence[str | None] | None = None,
    pdf_bytes_by_doc: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Deterministically verify a multi-document proof bundle offline at $0."""
    t0 = time.perf_counter()
    errors: list[str] = []
    checks: dict[str, bool] = {}

    if (
        not isinstance(bundle, dict)
        or bundle.get("version") != "2.0"
        or not isinstance(bundle.get("manifest"), list)
        or not bundle["manifest"]
        or not isinstance(bundle.get("fields"), dict)
        or not isinstance(bundle.get("corpus_sha256"), str)
    ):
        return {
            "ok": False,
            "errors": ["invalid corpus proof bundle schema"],
            "checks": {"schema": False},
            "replayed_violations": [],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    checks["schema"] = True

    try:
        entries = _normalize_docs(docs, roles=roles)
    except ValueError as e:
        return {
            "ok": False,
            "errors": [str(e)],
            "checks": {**checks, "manifest": False},
            "replayed_violations": [],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 1. Manifest count, order, roles, per-doc SHA-256 & ordered corpus_sha256
    manifest_ok = True
    manifest = bundle["manifest"]
    docs_by_id: dict[str, Document] = {}
    ordered_roles_by_id: dict[str, str] = {}
    if len(manifest) != len(entries):
        manifest_ok = False
        errors.append(f"manifest length {len(manifest)} != docs count {len(entries)}")
    else:
        digest_tuples: list[tuple[str, str, str]] = []
        for idx, (m, (did, doc, rl, has_explicit_rl)) in enumerate(zip(manifest, entries)):
            if not isinstance(m, dict):
                manifest_ok = False
                errors.append(f"manifest[{idx}] not an object")
                continue
            docs_by_id[did] = doc
            m_role = str(m.get("role") or "")
            ordered_roles_by_id[did] = m_role
            actual_sha = doc_digest(doc)
            if (
                m.get("order_index") != idx
                or m.get("doc_id") != did
                or m.get("pages") != len(doc.pages)
                or m.get("doc_sha256") != actual_sha
                or (has_explicit_rl and m_role != rl)
            ):
                manifest_ok = False
                errors.append(f"manifest[{idx}] ({did}) mismatch in order/id/role/digest")
            digest_tuples.append((str(m.get("doc_id") or ""), m_role, str(m.get("doc_sha256") or "")))
        if manifest_ok and corpus_digest(digest_tuples) != bundle.get("corpus_sha256"):
            manifest_ok = False
            errors.append("corpus_sha256 mismatch")
    checks["manifest"] = manifest_ok

    # Populate docs_by_id for remaining offline checks if manifest lengths differed
    if not docs_by_id:
        for did, doc, _, _ in entries:
            docs_by_id[did] = doc

    # 2. Per-doc CoverageLedger verification across EVERY document in manifest
    cov_block = bundle.get("coverage") if isinstance(bundle.get("coverage"), dict) else {}
    cov_docs = cov_block.get("docs") if isinstance(cov_block.get("docs"), dict) else {}
    cov_ok = True
    complete_by_doc: dict[str, bool] = {}
    for did, doc in docs_by_id.items():
        d_cov = cov_docs.get(did)
        c_ok, c_comp, c_errs = _check_doc_coverage(d_cov, doc, did)
        if not c_ok:
            cov_ok = False
            errors.extend(c_errs)
        complete_by_doc[did] = c_comp
    all_docs_complete = bool(docs_by_id) and manifest_ok and all(complete_by_doc.get(did, False) for did in docs_by_id)
    if cov_block.get("all_complete") and not all_docs_complete:
        cov_ok = False
        errors.append("coverage.all_complete=True despite incomplete document coverage")
    checks["coverage"] = cov_ok

    # 3. CorpusGraph cross-doc edges verification
    graph_ok = True
    cg_block = bundle.get("corpus_graph") if isinstance(bundle.get("corpus_graph"), dict) else {}
    unresolved_gaps = list(cg_block.get("unresolved_gaps") or [])
    for rg in cg_block.get("resolved_gaps") or ():
        if not isinstance(rg, dict):
            continue
        cdid, tdid = rg.get("citing_doc_id"), rg.get("target_doc_id")
        if not cdid or not tdid or cdid == tdid or cdid not in docs_by_id or tdid not in docs_by_id:
            graph_ok = False
            errors.append(f"resolved_gap invalid doc refs {cdid!r}->{tdid!r}")
            continue
        ok1, _ = _check_quote(rg.get("citing_verbatim"), docs_by_id[cdid], rg.get("citing_page"))
        ok2, _ = _check_quote(rg.get("target_verbatim"), docs_by_id[tdid], rg.get("target_page"))
        if not (ok1 and ok2):
            graph_ok = False
            errors.append(f"resolved_gap {rg.get('ref')} failed offline exact grounding")
    for ug in unresolved_gaps:
        if not isinstance(ug, dict):
            continue
        cdid = ug.get("citing_doc_id")
        if cdid not in docs_by_id or not _check_quote(ug.get("citing_verbatim"), docs_by_id[cdid], ug.get("citing_page"))[0]:
            graph_ok = False
            errors.append(f"unresolved_gap {ug.get('ref')} citing_verbatim failed grounding")
    for ov in cg_block.get("cross_doc_overrides") or ():
        if not isinstance(ov, dict):
            continue
        sdid, tdid = ov.get("source_doc_id"), ov.get("target_doc_id")
        if sdid not in docs_by_id or tdid not in docs_by_id:
            graph_ok = False
            errors.append(f"cross_doc_override invalid doc refs {sdid!r}->{tdid!r}")
            continue
        if not _check_quote(ov.get("source_verbatim"), docs_by_id[sdid], ov.get("source_page"))[0]:
            graph_ok = False
            errors.append(f"cross_doc_override {sdid}->{tdid} source_verbatim failed grounding")
    checks["graph"] = graph_ok

    # 4. Field grounding, cross-doc chains, alternatives, and values verification
    grounding_ok = True
    visual_ok: bool | None = None
    decisions_ok = True
    any_needs_review = False

    for fn, rec in bundle["fields"].items():
        if not isinstance(rec, dict):
            grounding_ok = False
            errors.append(f"{fn}: invalid field record")
            continue
        dec = rec.get("decision")
        if dec not in DECISIONS:
            decisions_ok = False
            errors.append(f"{fn}: invalid decision {dec!r}")
        if dec == NEEDS_REVIEW:
            any_needs_review = True

        did = rec.get("doc_id")
        chain = rec.get("chain") or []
        is_deleted = bool(rec.get("deleted"))
        claimed_grounded = bool(rec.get("grounded")) or dec in (VERIFIED, VERIFIED_FAST)

        if is_deleted:
            if not chain or not isinstance(chain[-1], dict):
                grounding_ok = False
                errors.append(f"{fn}: deleted field requires chain evidence")
        elif claimed_grounded:
            if not rec.get("grounded") or rec.get("value") is None:
                grounding_ok = False
                errors.append(f"{fn}: decision={dec} requires grounded=True and non-null value")
            elif did not in docs_by_id:
                grounding_ok = False
                errors.append(f"{fn}: unknown doc_id {did!r}")
            else:
                target_doc = docs_by_id[did]
                val = rec.get("value")
                if rec.get("source") == "vlm-crop":
                    visual_ok = True if visual_ok is None else visual_ok
                    _pdf = pdf_bytes_by_doc.get(did) if isinstance(pdf_bytes_by_doc, dict) else None
                    _crop_g_ok, _crop_v_ok, _crop_errs = _check_visual_crop(fn, rec, target_doc.pages, _pdf)
                    if not _crop_g_ok:
                        grounding_ok = False
                    if not _crop_v_ok:
                        visual_ok = False
                    errors.extend(_crop_errs)
                elif not isinstance(val, list):
                    verb = rec.get("verbatim")
                    spans = rec.get("spans")
                    if isinstance(spans, list) and spans:
                        span_list = [str(s) for s in spans]
                        _pno = rec.get("page_number")
                        if isinstance(_pno, int):
                            _pages_by_num = {p.number: p for p in target_doc.pages}
                            pg_obj = _pages_by_num.get(_pno)
                            ok_v = pg_obj is not None and any(grounding.locate(sp, [pg_obj], exact=True, ocr_tolerant=True) is not None for sp in span_list)
                        else:
                            _h0 = grounding.locate(span_list[0], target_doc.pages, exact=True, ocr_tolerant=True)
                            pg_obj = {p.number: p for p in target_doc.pages}.get(_h0["page_number"]) if _h0 else None
                            ok_v = _h0 is not None
                        if not ok_v:
                            grounding_ok = False
                            errors.append(f"{fn}: verbatim failed exact grounding in {did}")
                        elif any(grounding.locate(sp, target_doc.pages, exact=True, ocr_tolerant=True) is None for sp in span_list):
                            grounding_ok = False
                            errors.append(f"{fn}: multi-span quote failed exact grounding in {did}")
                        elif isinstance(verb, str) and verb.strip() and not _verbatim_locates(verb, target_doc.pages):
                            grounding_ok = False
                            errors.append(f"{fn}: verbatim failed exact grounding in {did}")
                        elif not rec.get("computed") and isinstance(verb, str) and not _value_matches_verbatim(val, verb):
                            grounding_ok = False
                            errors.append(f"{fn}: value {val!r} does not match verbatim quote")
                    else:
                        ok_v, pg_obj = _check_quote(verb, target_doc, rec.get("page_number"))
                        if not ok_v:
                            grounding_ok = False
                            errors.append(f"{fn}: verbatim failed exact grounding in {did}")
                        elif not rec.get("computed") and isinstance(verb, str) and not _value_matches_verbatim(val, verb):
                            grounding_ok = False
                            errors.append(f"{fn}: value {val!r} does not match verbatim quote")
                    if rec.get("bbox") and not _verify_bboxes(rec.get("bbox"), pg_obj):
                        grounding_ok = False
                        errors.append(f"{fn}: invalid bbox coordinates")
                if chain and not rec.get("computed") and isinstance(chain[-1], dict):
                    tail = chain[-1]
                    if tail.get("doc_id") and tail.get("doc_id") != did:
                        grounding_ok = False
                        errors.append(f"{fn}: chain tail doc_id mismatch {tail.get('doc_id')} vs {did}")
                    if tail.get("value") is not None and str(tail.get("value")).strip() != str(val).strip():
                        grounding_ok = False
                        errors.append(f"{fn}: operative value mismatch with chain[-1]")

            if dec == VERIFIED and (not all_docs_complete or rec.get("conflict") or rec.get("contradiction") or rec.get("invariant_violations")):
                decisions_ok = False
                errors.append(f"{fn}: false VERIFIED certificate (all_docs_complete={all_docs_complete})")

        elif dec == ABSTAIN_CERTIFIED:
            ak = rec.get("abstain_kind")
            if (
                rec.get("value") is not None
                or rec.get("grounded")
                or not all_docs_complete
                or has_unresolved_gap_for(unresolved_gaps)
                or (ak is not None and ak != "CERTIFIED_ABSENT")
            ):
                decisions_ok = False
                errors.append(f"{fn}: false ABSTAIN_CERTIFIED certificate")

        # Verify every cross-doc chain / alternative / override_edges quote & value
        for list_key in ("chain", "alternatives", "override_edges"):
            for item in rec.get(list_key) or ():
                if not isinstance(item, dict):
                    continue
                idid = item.get("doc_id") or did
                iv = item.get("verbatim")
                if not iv:
                    continue
                if idid not in docs_by_id:
                    grounding_ok = False
                    errors.append(f"{fn}.{list_key}: unknown doc_id {idid!r}")
                    continue
                ok_q, _ = _check_quote(iv, docs_by_id[idid], item.get("page_number"))
                if not ok_q:
                    grounding_ok = False
                    errors.append(f"{fn}.{list_key}: quote failed exact grounding in {idid}")
                else:
                    ispans = item.get("spans")
                    if isinstance(ispans, list) and ispans:
                        if any(grounding.locate(str(s), docs_by_id[idid].pages, exact=True, ocr_tolerant=True) is None for s in ispans):
                            grounding_ok = False
                            errors.append(f"{fn}.{list_key}: multi-span quote failed exact grounding in {idid}")
                        elif isinstance(item.get("page_number"), int):
                            _ipg = {p.number: p for p in docs_by_id[idid].pages}.get(item["page_number"])
                            if _ipg is None or not any(grounding.locate(str(s), [_ipg], exact=True, ocr_tolerant=True) is not None for s in ispans):
                                grounding_ok = False
                                errors.append(f"{fn}.{list_key}: quote failed exact grounding in {idid}")
                ival = item.get("value")
                if (
                    ival is not None
                    and list_key in ("chain", "alternatives")
                    and not rec.get("computed")
                    and not item.get("computed")
                    and not item.get("delta")
                ):
                    if not _value_matches_verbatim(ival, str(iv)):
                        grounding_ok = False
                        errors.append(f"{fn}.{list_key}: value {ival!r} does not match verbatim in {idid}")

    checks["grounding"] = grounding_ok
    if visual_ok is not None:
        checks["visual_crops"] = visual_ok
    # 5. Restated financial tables + table-to-prose arithmetic replay
    tables_ok = True
    tables_block = bundle.get("tables_reconciliation")
    tables_needs_review = False
    if isinstance(tables_block, dict):
        t_items = tables_block.get("items") or []
        for it in t_items:
            if not isinstance(it, dict):
                tables_ok = False
                errors.append("invalid table item")
                continue
            status = it.get("status")
            t_dec = it.get("decision")
            if t_dec == NEEDS_REVIEW:
                tables_needs_review = True
            if status in ("UNMOTIVATED_DRIFT", "PRIOR_BASELINE_MISMATCH"):
                if t_dec != NEEDS_REVIEW or it.get("grounded"):
                    tables_ok = False
                    errors.append(f"table {it.get('row_key')} ({status}) must fail closed as NEEDS_REVIEW")
            elif it.get("grounded") or t_dec == VERIFIED:
                tdid = it.get("doc_id")
                if tdid not in docs_by_id:
                    tables_ok = False
                    errors.append(f"table {it.get('row_key')}: unknown doc_id {tdid!r}")
                else:
                    ok_tv, t_pg = _check_quote(it.get("verbatim"), docs_by_id[tdid], it.get("page_number"))
                    if not ok_tv:
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: verbatim failed exact grounding in {tdid}")
                    elif it.get("raw_value") and str(it["raw_value"]) not in str(it.get("verbatim") or ""):
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: raw_value mismatch with verbatim")
                    if it.get("bbox") and not _verify_bboxes([it["bbox"]], t_pg):
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: invalid cell bbox")

            for lk in ("chain", "alternatives"):
                for ci in it.get(lk) or ():
                    if not isinstance(ci, dict):
                        continue
                    cdid = ci.get("doc_id")
                    if cdid not in docs_by_id:
                        tables_ok = False
                        errors.append(f"table.{lk}: unknown doc_id {cdid!r}")
                        continue
                    if not _check_quote(ci.get("verbatim"), docs_by_id[cdid], ci.get("page_number"))[0]:
                        tables_ok = False
                        errors.append(f"table.{lk}: quote failed exact grounding in {cdid}")
                    if ci.get("raw_value") and str(ci["raw_value"]) not in str(ci.get("verbatim") or ""):
                        tables_ok = False
                        errors.append(f"table.{lk}: raw_value mismatch with verbatim")

            # Verify no RESTATED claim lacked explicit restatement authority along its chain
            t_chain = it.get("chain") or []
            if status == "RESTATED" and len(t_chain) >= 2:
                for idx_c in range(1, len(t_chain)):
                    cur_c = t_chain[idx_c]
                    role_c = str(ordered_roles_by_id.get(cur_c.get("doc_id"), cur_c.get("role") or "")).lower()
                    rv_c = cur_c.get("restatement_verbatim")
                    rv_ok = bool(rv_c and cur_c.get("doc_id") in docs_by_id and grounding.locate(str(rv_c), docs_by_id[cur_c["doc_id"]].pages, exact=True) is not None)
                    if rv_c and not rv_ok:
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: restatement_verbatim failed grounding")
                    auth = bool(
                        cur_c.get("col_qualifier") == "restated"
                        or cur_c.get("row_qualifier") == "restated"
                        or rv_ok
                        or role_c.startswith(("amend", "restat"))
                    )
                    if not auth:
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: unauthorized RESTATED transition")

        if tables_needs_review and tables_block.get("decision") != NEEDS_REVIEW:
            tables_ok = False
            errors.append("tables_reconciliation.decision must be NEEDS_REVIEW when items need review")

    tp_rules = bundle.get("table_prose_rules") or ()
    tp_viols = _replay_table_prose_rules(tp_rules, tables_block, bundle["fields"]) if tp_rules else []
    if tp_viols and bundle.get("decision") != NEEDS_REVIEW:
        tables_ok = False
        errors.extend(tp_viols)
    checks["tables"] = tables_ok

    # 6. Cross-doc / cross-field scalar invariants replay
    invs = bundle.get("invariants") or ()
    replayed_viols = check_invariants(bundle["fields"], invs) if invs else []
    inv_ok = True
    if replayed_viols:
        if bundle.get("decision") != NEEDS_REVIEW:
            inv_ok = False
            errors.append("bundle decision must be NEEDS_REVIEW when invariants fail")
        for v in replayed_viols:
            for fn in v.get("fields") or ():
                if bundle["fields"].get(fn, {}).get("decision") != NEEDS_REVIEW:
                    inv_ok = False
                    errors.append(f"{fn}: invariant violation requires NEEDS_REVIEW")
    checks["invariants"] = inv_ok

    # 7. Corpus-level Decision Gate consistency
    c_dec = bundle.get("decision")
    if c_dec not in DECISIONS:
        decisions_ok = False
        errors.append(f"invalid corpus decision {c_dec!r}")
    elif (any_needs_review or tables_needs_review or replayed_viols or tp_viols) and c_dec != NEEDS_REVIEW:
        decisions_ok = False
        errors.append(f"corpus decision={c_dec} despite NEEDS_REVIEW items/violations")
    elif c_dec == VERIFIED and (not all_docs_complete or replayed_viols or tables_needs_review or tp_viols):
        decisions_ok = False
        errors.append("false corpus VERIFIED certificate")
    elif c_dec == ABSTAIN_CERTIFIED and (not all_docs_complete or unresolved_gaps):
        decisions_ok = False
        errors.append("false corpus ABSTAIN_CERTIFIED certificate")
    checks["decisions"] = decisions_ok

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "checks": checks,
        "replayed_violations": replayed_viols,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def has_unresolved_gap_for(unresolved_gaps: list[Any]) -> bool:
    return bool(unresolved_gaps)
