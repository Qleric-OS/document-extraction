"""Portable audit proof bundles: offline $0 export and tamper-evident replay."""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import re
import time
from typing import Any, Sequence

from .. import grounding
from ..documents import Document, Page
from ..normalize.canonical import _canon_scalar, _clause_figures, _parse_comparable
from .gate import (
    ABSTAIN_CERTIFIED,
    DECISIONS,
    NEEDS_REVIEW,
    VERIFIED,
    VERIFIED_FAST,
    _CERTIFIED_STATES,
    _READABLE_INSPECTED,
    verify_result,
)
from .invariants import _serialize_invariant, check_invariants


_INLINE_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-\d{1,2}-\d{1,2})\b")


_INLINE_MDY_DATE_RE = re.compile(r"\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\b")


_INLINE_MON_DATE_RE = re.compile(
    r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?[A-Za-z]+\.?\s*,?\s*\d{4}|"
    r"[A-Za-z]+\.?\s+\d{1,2}(?:st|nd|rd|th)?\s*,?\s*\d{4})\b",
    re.I,
)


_ALPHA_TOK_RE = re.compile(r"[a-z]{2,}")


def doc_digest(doc: Document) -> str:
    """Compute canonical SHA-256 digest over ordered page numbers and texts."""
    payload = [[p.number, p.text] for p in doc.pages]
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _value_matches_verbatim(val: Any, verb: str) -> bool:
    """Offline semantic/numeric check preventing value mutation against unchanged verbatim."""
    norm_verb = grounding.normalize_text_for_matching(verb)
    norm_val = grounding.normalize_text_for_matching(str(val))
    if not norm_val:
        return False
    if grounding._exact_in(norm_val, norm_verb):
        return True

    ck = _parse_comparable(val)
    kind, parsed = ck
    if kind == "money":
        tol = max(0.01, 1e-4 * abs(float(parsed)))
        return any(abs(m - float(parsed)) <= tol for m in _clause_figures(verb)["money"])
    if kind == "num":
        num_figs = _clause_figures(verb)
        target = float(parsed)
        tol = max(0.01, 1e-4 * abs(target))
        if any(abs(m - target) <= tol for m in num_figs["money"]):
            return True
        if any(abs(p - target) <= 0.05 for p in num_figs["pct"]):
            return True
        for m in grounding._NUM_TOK.findall(norm_verb):
            try:
                if abs(float(m.lstrip("$").replace(",", "")) - target) <= tol:
                    return True
            except ValueError:
                pass
        return False
    if kind == "pct":
        return any(abs(p - float(parsed)) <= 0.01 for p in _clause_figures(verb)["pct"])
    if kind == "dur":
        return any(abs(d - float(parsed)) <= 1.0 for d in _clause_figures(verb)["dur"])
    if kind == "date":
        for pat in (_INLINE_ISO_DATE_RE, _INLINE_MDY_DATE_RE, _INLINE_MON_DATE_RE):
            for m in pat.finditer(verb):
                if _canon_scalar(m.group(1)) == ("date", parsed):
                    return True
        return False
    if kind == "num_unit":
        num_v, unit_v = parsed
        num_ok = any(
            abs(float(tok.lstrip("$").replace(",", "")) - float(num_v)) <= max(0.01, 1e-4 * abs(float(num_v)))
            for tok in grounding._NUM_TOK.findall(norm_verb)
            if tok.lstrip("$").replace(",", "").replace(".", "", 1).isdigit()
        )
        unit_toks = _ALPHA_TOK_RE.findall(unit_v)
        unit_ok = (not unit_toks) or any(ut[:4] in norm_verb for ut in unit_toks)
        return num_ok and unit_ok

    # General string claim: numeric tokens must match, and >= 75% of alpha stems must appear
    val_nums = Counter(grounding._NUM_TOK.findall(norm_val))
    if val_nums:
        verb_nums = Counter(grounding._NUM_TOK.findall(norm_verb))
        if not all(verb_nums[k] >= cnt for k, cnt in val_nums.items()):
            return False
    val_alpha = _ALPHA_TOK_RE.findall(norm_val)
    if val_alpha:
        hits = sum(1 for tok in val_alpha if tok in norm_verb or tok[:4] in norm_verb)
        if hits / len(val_alpha) < 0.70:
            return False
    return True


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def export_proof(
    result: dict[str, Any],
    doc: Document,
    *,
    invariants: Sequence = (),
) -> dict[str, Any]:
    """Export a canonical, JSON-serializable audit proof bundle for offline verification."""
    work = copy.deepcopy(result)
    meta = work.setdefault("meta", {})
    if "decision" not in meta or (invariants and "invariant_violations" not in meta):
        verify_result(work, doc, invariants=invariants, reconcile=False)
    fields_raw = work.get("fields") or {}
    meta = work.get("meta") or {}

    ser_invs: list[list] = []
    for inv in invariants:
        s_inv = _serialize_invariant(inv)
        if s_inv is not None:
            ser_invs.append(s_inv)

    fields_out: dict[str, dict[str, Any]] = {}
    for fn, rec in fields_raw.items():
        if not isinstance(rec, dict):
            continue
        entry: dict[str, Any] = {
            "value": _json_safe(rec.get("value")),
            "grounded": bool(rec.get("grounded")),
            "decision": rec.get("decision"),
            "verbatim": rec.get("verbatim"),
            "page_number": rec.get("page_number"),
            "source": rec.get("source"),
            "confidence": rec.get("confidence"),
        }
        for opt_k in (
            "spans",
            "bbox",
            "bboxes",
            "computed",
            "abstain_kind",
            "conflict",
            "override_resolved",
            "chain",
            "superseded",
            "override_edges",
            "alternatives",
            "invariant_violations",
        ):
            if rec.get(opt_k) not in (None, [], False, {}):
                entry[opt_k] = _json_safe(rec[opt_k])
        fields_out[fn] = entry

    return {
        "version": "1.0",
        "doc_sha256": doc_digest(doc),
        "format": doc.format,
        "pages": len(doc.pages),
        "decision": meta.get("decision"),
        "coverage": _json_safe(meta.get("coverage")),
        "external_gaps": _json_safe(meta.get("external_gaps") or []),
        "invariants": ser_invs,
        "invariant_violations": _json_safe(meta.get("invariant_violations") or []),
        "cost": _json_safe(meta.get("cost")),
        "fields": fields_out,
    }


def _verify_bboxes(bboxes: Any, page: Page | None) -> bool:
    if not bboxes:
        return True
    if not isinstance(bboxes, list):
        return False
    w = getattr(page, "width", 0.0) or 0.0
    h = getattr(page, "height", 0.0) or 0.0
    for box in bboxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return False
        try:
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        except (TypeError, ValueError):
            return False
        if x0 > x1 + 1e-3 or y0 > y1 + 1e-3:
            return False
        if w > 0 and (x0 < -5.0 or x1 > w + 5.0):
            return False
        if h > 0 and (y0 < -5.0 or y1 > h + 5.0):
            return False
    return True


def verify_proof(bundle: dict[str, Any], doc: Document) -> dict[str, Any]:
    """Independently verify a portable proof bundle offline at $0 (digest, grounding, coverage, invariants)."""
    t0 = time.perf_counter()
    errors: list[str] = []
    checks: dict[str, bool] = {}

    if not isinstance(bundle, dict) or not isinstance(bundle.get("fields"), dict):
        return {
            "ok": False,
            "errors": ["invalid bundle schema"],
            "checks": {"schema": False},
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    checks["schema"] = True

    # 1. Document SHA-256 & page-count integrity
    expected_sha = doc_digest(doc)
    digest_ok = bundle.get("doc_sha256") == expected_sha and bundle.get("pages") == len(doc.pages)
    checks["digest"] = digest_ok
    if not digest_ok:
        errors.append("document digest or page count mismatch")

    # 2. Independent coverage completeness verification
    cov = bundle.get("coverage") if isinstance(bundle.get("coverage"), dict) else None
    cov_ok = True
    cov_complete = False
    if cov is not None:
        pstates = cov.get("page_states")
        if isinstance(pstates, dict):
            state_map = {int(k): str(v) for k, v in pstates.items() if str(k).lstrip("-").isdigit()}
            doc_pnums = [p.number for p in doc.pages]
            if set(state_map.keys()) != set(doc_pnums):
                cov_ok = False
                errors.append("coverage page_states keys mismatch document pages")
            readable_cnt = sum(1 for st in state_map.values() if st not in ("SKIPPED_SPARSE", "SKIPPED_LOW_QUALITY_SCAN"))
            insp_cnt = sum(1 for st in state_map.values() if st in _READABLE_INSPECTED)
            expected_ratio = 1.0 if readable_cnt == 0 else round(insp_cnt / readable_cnt, 4)
            stored_ratio = cov.get("coverage_ratio")
            if isinstance(stored_ratio, (int, float)) and abs(float(stored_ratio) - expected_ratio) > 1e-4:
                cov_ok = False
                errors.append(f"coverage_ratio mismatch: stored={stored_ratio}, actual={expected_ratio}")
            uninsp_actual = sorted(p for p, st in state_map.items() if st not in _CERTIFIED_STATES)
            cov_complete = (
                cov_ok
                and cov.get("mode") == "full"
                and not cov.get("budget_exceeded")
                and not cov.get("low_quality_scan_pages")
                and not cov.get("uninspected_visual_pages")
                and not cov.get("uninspected_pages")
                and not uninsp_actual
                and expected_ratio == 1.0
            )
    checks["coverage"] = cov_ok

    pages_by_num = {p.number: p for p in doc.pages}

    # 3. Independent per-field grounding, page, value-match, bbox, & decision verification
    grounding_ok = True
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

        claimed_grounded = bool(rec.get("grounded")) or dec in (VERIFIED, VERIFIED_FAST)
        if claimed_grounded:
            if not rec.get("grounded") or rec.get("value") is None:
                grounding_ok = False
                errors.append(f"{fn}: decision={dec} requires grounded=True and non-null value")
            val = rec.get("value")
            if isinstance(val, list):
                if not val:
                    grounding_ok = False
                    errors.append(f"{fn}: empty table value cannot claim grounded")
            else:
                verb = rec.get("verbatim")
                spans = rec.get("spans")
                if not isinstance(verb, str) or not verb.strip():
                    grounding_ok = False
                    errors.append(f"{fn}: missing verbatim for grounded field")
                else:
                    span_list = [str(s) for s in spans] if isinstance(spans, list) and spans else [verb]
                    all_loc = all(
                        grounding.locate(sp, doc.pages, exact=True, ocr_tolerant=True) is not None
                        for sp in span_list
                    )
                    if not all_loc:
                        grounding_ok = False
                        errors.append(f"{fn}: verbatim failed exact offline grounding")
                    pno = rec.get("page_number")
                    if pno is not None:
                        pg_obj = pages_by_num.get(pno) if isinstance(pno, int) else None
                        if pg_obj is None or grounding.locate(span_list[0], [pg_obj], exact=True, ocr_tolerant=True) is None:
                            grounding_ok = False
                            errors.append(f"{fn}: verbatim not found on declared page {pno}")
                    if not rec.get("computed") and not _value_matches_verbatim(val, verb):
                        grounding_ok = False
                        errors.append(f"{fn}: value {val!r} does not match verbatim quote")
                    if rec.get("bbox"):
                        pg_obj = pages_by_num.get(pno) if isinstance(pno, int) else None
                        if not _verify_bboxes(rec.get("bbox"), pg_obj):
                            grounding_ok = False
                            errors.append(f"{fn}: invalid bbox coordinates")

            if dec == VERIFIED:
                if not cov_complete or rec.get("conflict") or rec.get("invariant_violations"):
                    decisions_ok = False
                    errors.append(f"{fn}: false VERIFIED certificate (cov_complete={cov_complete})")

        elif dec == ABSTAIN_CERTIFIED:
            if (
                rec.get("value") is not None
                or rec.get("grounded")
                or rec.get("abstain_kind") != "CERTIFIED_ABSENT"
                or not cov_complete
            ):
                decisions_ok = False
                errors.append(f"{fn}: false ABSTAIN_CERTIFIED certificate (cov_complete={cov_complete}, abstain={rec.get('abstain_kind')})")

        # Re-verify alternatives / chain / override_edges verbatim quotes
        for list_key in ("alternatives", "chain", "override_edges"):
            for item in rec.get(list_key) or ():
                if not isinstance(item, dict):
                    continue
                iv = item.get("verbatim")
                if not iv:
                    continue
                ipg = item.get("page_number")
                target_pgs = [pages_by_num[ipg]] if isinstance(ipg, int) and ipg in pages_by_num else doc.pages
                if grounding.locate(str(iv), target_pgs, exact=True, ocr_tolerant=True) is None:
                    grounding_ok = False
                    errors.append(f"{fn}: {list_key} quote failed offline exact grounding")

    checks["grounding"] = grounding_ok

    # 4. Replay declarative cross-field invariants offline at $0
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

    # 5. Document-level decision consistency
    doc_dec = bundle.get("decision")
    if doc_dec not in DECISIONS:
        decisions_ok = False
        errors.append(f"invalid document decision {doc_dec!r}")
    elif any_needs_review and doc_dec != NEEDS_REVIEW:
        decisions_ok = False
        errors.append(f"document decision={doc_dec} despite NEEDS_REVIEW field(s)")
    elif doc_dec == VERIFIED and (not cov_complete or replayed_viols):
        decisions_ok = False
        errors.append("false document VERIFIED certificate")

    checks["decisions"] = decisions_ok
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "checks": checks,
        "replayed_violations": replayed_viols,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
