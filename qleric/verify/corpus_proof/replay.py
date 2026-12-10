from __future__ import annotations
"""Corpus proof replay: quote checks and offline bundle verification."""
"""Multi-document cryptographic corpus proof bundles: offline $0 export and tamper-evident replay."""

import copy
import hashlib
import json
import time
from typing import Any, Sequence

from ... import grounding
from ...algebra import _values_match as _algebra_values_match
from ...algebra import replay_derivation as _replay_derivation
from ...documents import Document, Page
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


def _alignment_evidence_errors(ev: Any, docs_by_id: dict[str, Document], where: str) -> list[str]:
    """Fail-closed quote checks for one alignment_evidence entry."""
    if not isinstance(ev, dict):
        return [f"{where}: alignment_evidence entry invalid"]
    errs: list[str] = []
    for side, key, pgkey in (("doc_a", "verbatim_a", "page_a"), ("doc_b", "verbatim_b", "page_b")):
        did_e = ev.get(side)
        verb_e = ev.get(key)
        if not isinstance(did_e, str) or not did_e or not isinstance(verb_e, str) or not verb_e.strip():
            errs.append(f"{where}: alignment_evidence missing {side}/{key}")
        elif did_e not in docs_by_id:
            errs.append(f"{where}: alignment_evidence unknown {side} {did_e!r}")
        elif not _check_quote(verb_e, docs_by_id[did_e], ev.get(pgkey))[0]:
            errs.append(f"{where}: alignment_evidence {key} failed exact grounding in {did_e}")
    return errs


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

        deriv = rec.get("derivation")
        if deriv is not None or rec.get("derived"):
            if not isinstance(deriv, dict):
                grounding_ok = False
                errors.append(f"{fn}: derived field missing derivation")
                continue
            if deriv.get("error"):
                if rec.get("grounded") or dec in (VERIFIED, VERIFIED_FAST, ABSTAIN_CERTIFIED):
                    grounding_ok = False
                    decisions_ok = False
                    errors.append(f"{fn}: failed derivation claims grounded/verified")
                continue
            if rec.get("grounded") and rec.get("value") is None:
                grounding_ok = False
                errors.append(f"{fn}: derived field claims grounded with null value")
            if dec in (VERIFIED, VERIFIED_FAST) and (not rec.get("grounded") or rec.get("value") is None):
                grounding_ok = False
                decisions_ok = False
                errors.append(f"{fn}: derived field claims {dec} without grounded value")
            if dec == ABSTAIN_CERTIFIED:
                decisions_ok = False
                errors.append(f"{fn}: derived field cannot emit ABSTAIN_CERTIFIED")
            if dec == VERIFIED:
                if (not all_docs_complete or rec.get("conflict") or rec.get("contradiction")
                        or rec.get("invariant_violations")):
                    decisions_ok = False
                    errors.append(f"{fn}: false VERIFIED certificate (all_docs_complete={all_docs_complete})")
            continue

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
    charts = bundle.get("chart_tables") or []
    if charts:
        chart_ok: bool | None = True
        for idx, entry in enumerate(charts):
            tag = f"chart_tables[{idx}]"
            if not isinstance(entry, dict):
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: invalid entry")
                continue
            did = entry.get("doc_id")
            if did not in docs_by_id:
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: unknown doc_id {did!r}")
                continue
            target = docs_by_id[did]
            pages_by_num = {p.number: p for p in target.pages}
            pno = entry.get("page_number")
            cbox = entry.get("crop_bbox")
            c_chart = str(entry.get("chart_crop_sha256") or "")
            c_crop = str(entry.get("crop_sha256") or "")
            if c_chart and c_crop and c_chart.lower() != c_crop.lower():
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: chart_crop_sha256 != crop_sha256 (dual-key mismatch)")
                continue
            csha = c_chart or c_crop
            sha_hex = len(csha) == 64 and all(ch in "0123456789abcdef" for ch in csha.lower())
            pg_obj = pages_by_num.get(pno) if isinstance(pno, int) else None
            if pg_obj is None or not isinstance(cbox, (list, tuple)) or len(cbox) != 4 or not sha_hex:
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: invalid chart crop bbox/page/sha256 metadata")
                continue
            if not _verify_bboxes([cbox], pg_obj):
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: invalid chart crop bbox coordinates")
                continue
            headers = entry.get("headers")
            rows = entry.get("rows")
            if not isinstance(headers, list) or not headers or not isinstance(rows, list) or not rows:
                grounding_ok = False
                chart_ok = False
                errors.append(f"{tag}: missing chart headers/rows")
                continue
            cap = entry.get("verbatim_caption") or entry.get("caption")
            if isinstance(cap, str) and cap.strip():
                if grounding.locate(cap, [pg_obj], exact=True, ocr_tolerant=True) is None:
                    grounding_ok = False
                    chart_ok = False
                    errors.append(f"{tag}: chart caption failed exact offline grounding")
            pdf_b = pdf_bytes_by_doc.get(did) if isinstance(pdf_bytes_by_doc, dict) else None
            if pdf_b is not None:
                try:
                    from ...ingest.images import crop_bytes_sha256 as _csha
                    actual = _csha(pdf_b, pno, cbox, dpi=int(entry.get("crop_dpi") or 150))
                except Exception:
                    actual = ""
                if actual != csha:
                    grounding_ok = False
                    chart_ok = False
                    errors.append(f"{tag}: chart_crop_sha256 mismatch")
        checks["grounding"] = grounding_ok
        checks["chart_tables"] = bool(chart_ok)
        if visual_ok is None and chart_ok is not None:
            checks["visual_crops"] = bool(chart_ok)
        elif visual_ok is not None and chart_ok is False:
            checks["visual_crops"] = False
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
                elif it.get("healed") and it.get("crop_sha256"):
                    # Healed cell: crop-bound proof replaces text grounding; the
                    # repair_trace block below validates SHA plus literal mapping.
                    ok_tv, t_pg = True, None
                    try:
                        pages_by_num = {pg.number: pg for pg in docs_by_id[tdid].pages}
                        t_pg = pages_by_num.get(it.get("page_number"))
                    except Exception:
                        t_pg = None
                    if it.get("bbox") and not _verify_bboxes([it["bbox"]], t_pg):
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: invalid cell bbox")
                    cbox = it.get("crop_bbox")
                    if cbox and not _verify_bboxes([cbox], t_pg):
                        tables_ok = False
                        errors.append(f"table {it.get('row_key')}: invalid crop bbox")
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
            ev_raw = it.get("alignment_evidence")
            if ev_raw is None:
                ev_list: list[Any] = []
            elif isinstance(ev_raw, list):
                ev_list = ev_raw
            else:
                ev_list = [ev_raw]
            for ev in ev_list:
                ev_errs = _alignment_evidence_errors(ev, docs_by_id, "table")
                if ev_errs:
                    tables_ok = False
                    errors.extend(ev_errs)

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

        top_ev = tables_block.get("alignment_evidence")
        if top_ev is not None:
            if isinstance(top_ev, dict):
                top_list: list[Any] = list(top_ev.values())
            elif isinstance(top_ev, list):
                top_list = top_ev
            else:
                top_list = [top_ev]
            for ev in top_list:
                ev_errs = _alignment_evidence_errors(ev, docs_by_id, "tables_reconciliation")
                if ev_errs:
                    tables_ok = False
                    errors.extend(ev_errs)

        if tables_needs_review and tables_block.get("decision") != NEEDS_REVIEW:
            tables_ok = False
            errors.append("tables_reconciliation.decision must be NEEDS_REVIEW when items need review")

    tp_rules = bundle.get("table_prose_rules") or ()
    tp_viols = _replay_table_prose_rules(tp_rules, tables_block, bundle["fields"]) if tp_rules else []
    if tp_viols and bundle.get("decision") != NEEDS_REVIEW:
        tables_ok = False
        errors.extend(tp_viols)
    # 5b. Repair-trace offline replay with crop-SHA tamper checks ($0)
    trace = bundle.get("repair_trace") or []
    if trace:
        try:
            from ...heal import verify_repair_trace as _vrt
            t_items_all = tables_block.get("items") if isinstance(tables_block, dict) else []
            # Per-entry doc binding: verify each trace row against its own doc bytes.
            trace_ok_all = True
            for _te in trace:
                if not isinstance(_te, dict):
                    trace_ok_all = False
                    errors.append("repair_trace entry invalid")
                    continue
                _did = _te.get("doc_id")
                if _did is None and len(docs_by_id) == 1:
                    _did = next(iter(docs_by_id))
                _doc = docs_by_id.get(_did or "")
                if _doc is None:
                    trace_ok_all = False
                    errors.append(f"repair_trace doc_id {_did!r} unknown")
                    continue
                _pdf = pdf_bytes_by_doc.get(_did) if isinstance(pdf_bytes_by_doc, dict) else None
                _ok, _errs = _vrt([_te], bundle["fields"], _doc, pdf_data=_pdf, table_items=t_items_all)
                if not _ok:
                    trace_ok_all = False
                    errors.extend(_errs)
            checks["repair_trace"] = bool(trace_ok_all)
            if not trace_ok_all:
                tables_ok = False
        except Exception as e:
            checks["repair_trace"] = False
            tables_ok = False
            errors.append(f"repair_trace replay failed ({e})")
        has_repaired = any(isinstance(e, dict) and e.get("status") == "repaired" for e in trace)
        repaired_rules = {
            json.dumps(e.get("rule"), sort_keys=True)
            for e in trace if isinstance(e, dict) and e.get("status") == "repaired"
        }
        has_confirmed = any(
            isinstance(e, dict) and e.get("status") == "confirmed_source_error"
            and json.dumps(e.get("rule"), sort_keys=True) not in repaired_rules
            for e in trace
        )
        if has_confirmed and bundle.get("decision") != NEEDS_REVIEW:
            tables_ok = False
            errors.append("repair_trace confirms source error yet bundle decision is not NEEDS_REVIEW")
        if has_repaired and not bundle.get("healed"):
            tables_ok = False
            errors.append("repair_trace claims repaired yet bundle healed flag is false")
        if has_repaired and (tp_viols or tables_needs_review):
            tables_ok = False
            errors.append("repair_trace claims repaired yet table arithmetic still fails on replay")
    else:
        if bundle.get("healed"):
            tables_ok = False
            errors.append("bundle healed flag without repair_trace evidence")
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

    # 6b. Replay derived formula ASTs from leaf grounded values at $0
    deriv_ok = True
    for fn, rec in bundle["fields"].items():
        if not isinstance(rec, dict):
            continue
        deriv = rec.get("derivation")
        if deriv is None:
            continue
        if not isinstance(deriv, dict) or deriv.get("error"):
            continue
        rep = _replay_derivation(deriv, bundle["fields"],
                                 tables_reconciliation=tables_block if isinstance(tables_block, dict) else None,
                                 require_leaf=True)
        if not rep.get("ok"):
            deriv_ok = False
            errors.append(f"{fn}: derivation replay failed: {rep.get('error')}")
        elif not _algebra_values_match(rec.get("value"), deriv.get("value"),
                                       deriv.get("kind"), deriv.get("tolerance")):
            deriv_ok = False
            errors.append(f"{fn}: field value {rec.get('value')!r} diverges from derivation value")
        else:
            if rec.get("currency") != rep.get("currency") and (rec.get("currency") is not None or rep.get("currency") is not None):
                deriv_ok = False
                errors.append(f"{fn}: field currency {rec.get('currency')!r} diverges from derivation {rep.get('currency')!r}")
            if rec.get("unit") is not None:
                ru, du = str(rec.get("unit")), str(rep.get("unit") or "")
                same_u = (ru.upper() == du.upper()) if rep.get("kind") == "money" else (ru == du)
                if not same_u:
                    deriv_ok = False
                    errors.append(f"{fn}: field unit {ru!r} diverges from derivation {du!r}")
    checks["derivations"] = deriv_ok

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
