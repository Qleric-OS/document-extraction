from __future__ import annotations
"""Corpus proof export: digests, coverage, table-prose replay, and bundle build."""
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
from ..proof import _json_safe, _quote_segments, _split_all, _value_matches_verbatim, _verbatim_locates, _verify_bboxes, doc_digest

def corpus_digest(manifest_entries: Sequence[tuple[str, str, str]]) -> str:
    """Compute canonical SHA-256 digest over ordered (doc_id, role, doc_sha256) tuples."""
    payload = [[str(did), str(role), str(sha)] for did, role, sha in manifest_entries]
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_docs(
    docs: dict[str, Document] | Sequence[Any],
    roles: Sequence[str | None] | None = None,
) -> list[tuple[str, Document, str, bool]]:
    out: list[tuple[str, Document, str, bool]] = []
    if isinstance(docs, dict):
        for i, (did, doc) in enumerate(docs.items()):
            has_rl = bool(roles and i < len(roles) and roles[i])
            rl = str(roles[i]) if has_rl else ("base" if i == 0 else "filing")
            out.append((str(did), doc, rl, has_rl))
        return out

    for i, entry in enumerate(docs):
        if isinstance(entry, tuple):
            did = str(entry[0])
            doc = entry[1]
            has_rl = bool((len(entry) >= 3 and entry[2]) or (roles and i < len(roles) and roles[i]))
            if len(entry) >= 3 and entry[2]:
                rl = str(entry[2])
            elif roles and i < len(roles) and roles[i]:
                rl = str(roles[i])
            else:
                rl = "base" if i == 0 else "filing"
            out.append((did, doc, rl, has_rl))
        else:
            raise ValueError("corpus proof expects {doc_id: Document} or [(doc_id, Document[, role]), ...]")
    return out

def _collect_chart_tables(entries: Sequence[tuple[str, Any, str, bool]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for did, doc, _role, _ in entries:
        try:
            meta = getattr(doc, "meta", None)
            charts = meta.get("chart_tables") if isinstance(meta, dict) else None
        except Exception:
            continue
        if not isinstance(charts, (list, tuple)):
            continue
        for entry in charts:
            if not isinstance(entry, dict):
                continue
            rec = dict(entry)
            rec.setdefault("doc_id", str(did))
            out.append(rec)
    return out



def _check_doc_coverage(cov: dict | None, doc: Document, doc_id: str) -> tuple[bool, bool, list[str]]:
    if not isinstance(cov, dict):
        return True, False, []
    errs: list[str] = []
    ok = True
    pstates = cov.get("page_states")
    doc_pnums = [p.number for p in doc.pages]
    expected_ratio = 1.0 if not doc_pnums else 0.0
    uninsp_actual: list[int] = list(doc_pnums)

    if isinstance(pstates, dict):
        state_map = {int(k): str(v) for k, v in pstates.items() if str(k).lstrip("-").isdigit()}
        if set(state_map.keys()) != set(doc_pnums):
            ok = False
            errs.append(f"{doc_id}: coverage page_states keys mismatch document pages")
        readable_cnt = sum(1 for st in state_map.values() if st not in ("SKIPPED_SPARSE", "SKIPPED_LOW_QUALITY_SCAN"))
        insp_cnt = sum(1 for st in state_map.values() if st in _READABLE_INSPECTED)
        expected_ratio = 1.0 if readable_cnt == 0 else round(insp_cnt / readable_cnt, 4)
        stored_ratio = cov.get("coverage_ratio")
        if isinstance(stored_ratio, (int, float)) and abs(float(stored_ratio) - expected_ratio) > 1e-4:
            ok = False
            errs.append(f"{doc_id}: coverage_ratio mismatch stored={stored_ratio} actual={expected_ratio}")
        uninsp_actual = sorted(p for p, st in state_map.items() if st not in _CERTIFIED_STATES)

    complete = (
        ok
        and cov.get("mode") == "full"
        and not cov.get("budget_exceeded")
        and not cov.get("low_quality_scan_pages")
        and not cov.get("uninspected_visual_pages")
        and not cov.get("uninspected_pages")
        and not uninsp_actual
        and expected_ratio == 1.0
    )
    return ok, complete, errs


def _replay_table_prose_rules(
    rules: Sequence[Sequence[Any]],
    tables_rec: dict[str, Any] | None,
    fields: dict[str, dict[str, Any]],
) -> list[str]:
    if not rules:
        return []
    if not isinstance(tables_rec, dict) or not isinstance(tables_rec.get("items"), list):
        return ["table_prose_rules provided without tables_reconciliation items"]

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for it in tables_rec["items"]:
        if isinstance(it, dict) and it.get("row_key") and it.get("period_key"):
            by_key[(str(it["row_key"]), str(it["period_key"]))] = it

    viols: list[str] = []
    rel_tol = 0.005
    for rule in rules:
        if not isinstance(rule, (list, tuple)) or len(rule) < 4:
            viols.append(f"invalid table_prose_rule {rule!r}")
            continue
        op = str(rule[0])
        if op in ("table_prose_eq", "table_prose_le", "table_prose_ge"):
            rk, _ = _canon_row_key(str(rule[1]))
            pk, _, _ = _parse_col_period_and_qual(str(rule[2]))
            fn = str(rule[3])
            tol = float(rule[4]) if len(rule) > 4 else 0.01
            ti = by_key.get((rk, pk))
            pv = _parse_prose_number(fields.get(fn))
            if not ti or ti.get("decision") != VERIFIED or not ti.get("grounded") or pv is None:
                viols.append(f"{op}({rk},{pk},{fn}): missing or unverified operand")
                continue
            tv = float(ti["value"])
            lim = max(tol, rel_tol * max(abs(tv), abs(pv)))
            ok = (
                abs(tv - pv) <= lim if op == "table_prose_eq"
                else (tv <= pv + lim if op == "table_prose_le" else tv >= pv - lim)
            )
            if not ok:
                viols.append(f"{op}({rk},{pk},{fn}): {tv} vs {pv}")
        elif op == "table_prose_sum_eq":
            rk, _ = _canon_row_key(str(rule[1]))
            pk, _, _ = _parse_col_period_and_qual(str(rule[2]))
            fnames = [str(x) for x in rule[3]]
            tol = float(rule[4]) if len(rule) > 4 else 0.01
            ti = by_key.get((rk, pk))
            pvals = [_parse_prose_number(fields.get(fn)) for fn in fnames]
            if not ti or ti.get("decision") != VERIFIED or not ti.get("grounded") or any(v is None for v in pvals):
                viols.append(f"table_prose_sum_eq({rk},{pk}): missing or unverified operand")
                continue
            tv = float(ti["value"])
            psum = sum(float(v) for v in pvals if v is not None)
            if abs(tv - psum) > max(tol, rel_tol * max(abs(tv), abs(psum))):
                viols.append(f"table_prose_sum_eq({rk},{pk}): {tv} vs {psum}")
        elif op == "table_sum_eq":
            part_rows = [_canon_row_key(str(x))[0] for x in rule[1]]
            tot_rk, _ = _canon_row_key(str(rule[2]))
            pk, _, _ = _parse_col_period_and_qual(str(rule[3]))
            tol = float(rule[4]) if len(rule) > 4 else 0.01
            tot_i = by_key.get((tot_rk, pk))
            part_i = [by_key.get((prk, pk)) for prk in part_rows]
            if (
                not tot_i or tot_i.get("decision") != VERIFIED or not tot_i.get("grounded")
                or any(not pi or pi.get("decision") != VERIFIED or not pi.get("grounded") for pi in part_i)
            ):
                viols.append(f"table_sum_eq({tot_rk},{pk}): missing or unverified operand")
                continue
            psum = sum(float(pi["value"]) for pi in part_i if pi is not None)
            tval = float(tot_i["value"])
            if abs(psum - tval) > max(tol, rel_tol * max(abs(tval), abs(psum))):
                viols.append(f"table_sum_eq({tot_rk},{pk}): {psum} vs {tval}")
    return viols


def export_corpus_proof(
    docs: dict[str, Document] | Sequence[Any],
    fields: dict[str, dict[str, Any]],
    *,
    corpus_graph=None,
    tables_reconciliation: dict[str, Any] | None = None,
    invariants: Sequence = (),
    table_prose_rules: Sequence[tuple[Any, ...]] = (),
    roles: Sequence[str | None] | None = None,
    coverage_by_doc: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export a canonical multi-document cryptographic audit proof bundle at $0."""
    entries = _normalize_docs(docs, roles=roles)
    manifest: list[dict[str, Any]] = []
    docs_by_id: dict[str, Document] = {}
    ordered_ids: list[str] = []

    for idx, (did, doc, role, _) in enumerate(entries):
        if did in docs_by_id:
            raise ValueError(f"duplicate doc_id {did!r}")
        docs_by_id[did] = doc
        ordered_ids.append(did)
        manifest.append({
            "order_index": idx,
            "doc_id": did,
            "role": role,
            "format": doc.format,
            "pages": len(doc.pages),
            "doc_sha256": doc_digest(doc),
        })

    c_sha = corpus_digest([(m["doc_id"], m["role"], m["doc_sha256"]) for m in manifest])

    # Collect per-doc coverage snapshots
    cov_docs: dict[str, dict[str, Any]] = {}
    if isinstance(coverage_by_doc, dict):
        for did, cv in coverage_by_doc.items():
            if isinstance(cv, dict):
                cov_docs[str(did)] = _json_safe(cv)
    for rec in (fields or {}).values():
        if not isinstance(rec, dict):
            continue
        rcov = rec.get("coverage")
        if isinstance(rcov, dict) and isinstance(rcov.get("docs"), dict):
            for did, cv in rcov["docs"].items():
                if did not in cov_docs and isinstance(cv, dict):
                    cov_docs[str(did)] = _json_safe(cv)

    complete_map: dict[str, bool] = {}
    for did in ordered_ids:
        _, comp_flag, _ = _check_doc_coverage(cov_docs.get(did), docs_by_id[did], did)
        complete_map[did] = comp_flag
    all_complete = bool(ordered_ids) and all(complete_map.get(did, False) for did in ordered_ids)

    graph_snap: dict[str, Any] = {
        "resolved_gaps": [],
        "unresolved_gaps": [],
        "cross_doc_overrides": [],
    }
    if corpus_graph is not None:
        graph_snap = {
            "resolved_gaps": _json_safe([g.to_dict() for g in corpus_graph.resolved_gaps]),
            "unresolved_gaps": _json_safe([g.to_dict() for g in corpus_graph.unresolved_gaps]),
            "cross_doc_overrides": _json_safe([e.to_dict() for e in corpus_graph.cross_doc_overrides]),
        }
    has_unresolved_gap = bool(graph_snap["unresolved_gaps"])

    fields_out: dict[str, dict[str, Any]] = {}
    default_doc_id = ordered_ids[0] if ordered_ids else "doc_0"
    for fn, raw_rec in (fields or {}).items():
        if not isinstance(raw_rec, dict):
            continue
        rec = copy.deepcopy(raw_rec)
        did = str(rec.get("doc_id") or default_doc_id)
        chain = rec.get("chain") or []
        verb = rec.get("verbatim")
        pno = rec.get("page_number")
        if not verb and chain and isinstance(chain[-1], dict):
            verb = chain[-1].get("verbatim")
        if pno is None and chain and isinstance(chain[-1], dict):
            pno = chain[-1].get("page_number")

        dec = rec.get("decision")
        if dec not in DECISIONS:
            if rec.get("contradiction") or rec.get("conflict"):
                dec = NEEDS_REVIEW
            elif rec.get("grounded") and rec.get("value") is not None:
                dec = VERIFIED if all_complete else VERIFIED_FAST
            elif rec.get("deleted") and chain:
                dec = VERIFIED if all_complete else VERIFIED_FAST
            elif rec.get("value") is None and all_complete and not has_unresolved_gap:
                dec = ABSTAIN_CERTIFIED
            else:
                dec = NEEDS_REVIEW

        f_entry: dict[str, Any] = {
            "value": _json_safe(rec.get("value")),
            "grounded": bool(rec.get("grounded")),
            "decision": dec,
            "doc_id": did,
            "role": rec.get("role"),
            "order_index": rec.get("order_index", 0),
            "page_number": pno,
            "verbatim": verb,
        }
        for opt_k in (
            "source", "confidence", "spans", "bbox", "bboxes", "computed", "deleted",
            "contradiction", "conflict", "abstain_kind", "chain", "superseded",
            "alternatives", "override_edges", "invariant_violations",
            "crop_bbox", "crop_sha256", "crop_dpi", "verbatim_caption",
            "healed", "heal_literal", "before_value",
            "derived", "derivation", "depends_on", "unit", "currency",
        ):
            if rec.get(opt_k) not in (None, [], False, {}):
                f_entry[opt_k] = _json_safe(rec[opt_k])
        fields_out[fn] = f_entry

    ser_invs: list[list] = []
    for inv in invariants:
        s_inv = _serialize_invariant(inv)
        if s_inv is not None:
            ser_invs.append(s_inv)

    inv_viols = check_invariants(fields_out, invariants) if invariants else []
    for v in inv_viols:
        for fn in v.get("fields") or ():
            if fn in fields_out:
                fields_out[fn]["decision"] = NEEDS_REVIEW
                fields_out[fn].setdefault("invariant_violations", []).append(v)

    tables_snap: dict[str, Any] | None = None
    if tables_reconciliation is not None:
        tables_snap = _json_safe({
            "decision": tables_reconciliation.get("decision"),
            "doc_ids": list(tables_reconciliation.get("doc_ids") or ordered_ids),
            "restated_count": tables_reconciliation.get("restated_count", 0),
            "unchanged_count": tables_reconciliation.get("unchanged_count", 0),
            "drift_count": tables_reconciliation.get("drift_count", 0),
            "baseline_mismatch_count": tables_reconciliation.get("baseline_mismatch_count", 0),
            "items": list(tables_reconciliation.get("items") or []),
            "alias_map": dict(tables_reconciliation.get("alias_map") or {}),
            "aligned_count": int(tables_reconciliation.get("aligned_count", 0) or 0),
            "alignment_evidence": dict(tables_reconciliation.get("alignment_evidence") or {}),
        })

    ser_tp_rules = [_serialize_invariant(r) for r in table_prose_rules if _serialize_invariant(r) is not None]
    tp_viols = _replay_table_prose_rules(ser_tp_rules, tables_snap, fields_out)

    # Corpus-level fail-closed Decision Gate
    any_nr = any(r.get("decision") == NEEDS_REVIEW for r in fields_out.values())
    tables_ok = (tables_snap is None) or (tables_snap.get("decision") == VERIFIED)
    if any_nr or inv_viols or not tables_ok or tp_viols:
        corpus_dec = NEEDS_REVIEW
    elif fields_out and all(r.get("decision") == ABSTAIN_CERTIFIED for r in fields_out.values()) and all_complete and not has_unresolved_gap:
        corpus_dec = ABSTAIN_CERTIFIED
    elif all_complete and not inv_viols and tables_ok and not tp_viols:
        corpus_dec = VERIFIED
    else:
        corpus_dec = VERIFIED_FAST

    repair_trace: list = []
    healed_flag = False
    if isinstance(tables_reconciliation, dict):
        rt = tables_reconciliation.get("repair_trace")
        if isinstance(rt, list):
            repair_trace = list(rt)
        healed_flag = bool(tables_reconciliation.get("healed"))
    for rec in (fields or {}).values():
        if isinstance(rec, dict) and isinstance(rec.get("repair_trace"), list):
            repair_trace.extend(rec["repair_trace"])
        if isinstance(rec, dict) and rec.get("healed"):
            healed_flag = True

    return {
        "version": "2.0",
        "corpus_sha256": c_sha,
        "manifest": manifest,
        "decision": corpus_dec,
        "coverage": {
            "all_complete": all_complete,
            "docs": cov_docs,
        },
        "corpus_graph": graph_snap,
        "invariants": ser_invs,
        "invariant_violations": _json_safe(inv_viols),
        "fields": fields_out,
        "tables_reconciliation": tables_snap,
        "table_prose_rules": ser_tp_rules,
        "repair_trace": _json_safe(repair_trace),
        "healed": bool(healed_flag),
        "chart_tables": _json_safe(_collect_chart_tables(entries)),
    }
