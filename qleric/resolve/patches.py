"""Section-patch directives shared by the fast and unified resolve paths.

Leaf module: no intra-package imports.
"""

from __future__ import annotations

import re as _re

from qleric import grounding, query
from qleric.documents import Document, Page

_DATED = _re.compile(r"(?im)^\s*dated\s+.+")

# Section-addressed patch directives (Slice 7.1)
_SEC_KIND = r"(?:Section|Sec\.|Clause|Article|Art\.|Item|Part|Paragraph|Para\.|Rule|§+)"
_SEC_ID = r"([IVXLC]+|\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?(?:\([a-z0-9]+\))*|[A-Z](?:\.\d+)+)"
_SEC_REF = rf"(?:{_SEC_KIND}\s*(?:No\.?\s*)?{_SEC_ID})"
_TRAILING_STOP = r"(?=\s*(?:\n\s*Dated\s+|\n\s*" + _SEC_KIND + r"\s*(?:No\.?\s*)?(?:[IVXLC]+|\d+|[A-Z]\.\d)|\Z))"

_PATCH_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?[^\n.]{{0,80}}?"
    rf"(?:deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    rf"replaced(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"substituted(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"amended\s+and\s+restated(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"(?:amended|revised|modified)(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"now\s+reads)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+as\s+follows)?\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_PATCH_IMP_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*((?:Replace|Revise|Substitute)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"[^\n.]{{0,60}}?(?:with|by|to\s+read(?:\s+as\s+follows)?)\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_REPLACE_CUE_RE = _re.compile(r"(?i)\b(?:replaced|substituted|restated|to\s+read|now\s+reads|in\s+lieu)\b")
_FULL_REPLACE_CUE_RE = _re.compile(
    r"(?i)\b(?:in\s+its\s+entirety|deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    r"replaced|substituted|amended\s+and\s+restated)\b"
)
_PATCH_DELETE_RE = _re.compile(
    rf"(?im)(?<![A-Za-z0-9_])({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s+"
    rf"(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:deleted|removed|repealed|revoked|"
    rf"struck|stricken|omitted|rescinded|voided|eliminated)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+and\s+reserved)?\.?|"
    rf"(?:Delete|Remove|Repeal|Revoke|Strike)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"(?:\s+in\s+its\s+entirety)?\.?|"
    rf"{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s*\[\s*Reserved\s*\])"
)
_SEC_ID_EXTRACT_RE = _re.compile(rf"(?i)^[ \t]*(?:Delete|Remove|Repeal|Revoke|Strike|Replace|Revise|Substitute)?\s*{_SEC_REF}")
_SEC_PREFIX_STRIP_RE = _re.compile(
    r"^(?:part|chapter|article|art\.?|section|sec\.?|clause|item|appendix|schedule|exhibit|paragraph|para\.?|rule|§+)\s*(?:no\.?\s*)?"
)


def _same(a: str, b: str) -> bool:
    return " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())


def _canon_sec_id(raw_id: str) -> str:
    s = " ".join((raw_id or "").strip().split()).lower().rstrip(".")
    s = _SEC_PREFIX_STRIP_RE.sub("", s)
    return s.strip().rstrip(".")


def _extract_section_patches(text: str) -> list[dict]:
    """Extract section-addressed replace/replacement-void and delete directives from revision text."""
    patches: list[dict] = []
    seen_spans: list[tuple[int, int]] = []

    def _add_replace(match: _re.Match, is_imp: bool) -> None:
        full_s = match.group(1).strip()
        body = match.group(match.lastindex or 2).strip()
        # Trim trailing Signature / Dated block from captured replacement body
        cut = next((k for k, ln in enumerate(body.splitlines()) if _DATED.match(ln)), None)
        body = "\n".join(body.splitlines()[:cut]).strip()
        m_id = (_re.search(rf"(?i)\b(?:Replace|Revise|Substitute)\s+{_SEC_REF}", full_s) if is_imp
                else _SEC_ID_EXTRACT_RE.match(full_s))
        tid = m_id.group(1) if m_id else ""
        if not tid:
            return
        seen_spans.append(match.span())
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "replace",
            "full_replace": bool(_FULL_REPLACE_CUE_RE.search(full_s)),
            "body": body,
            "verbatim": full_s,
            "start": match.start(),
        })

    for m in _PATCH_REPLACE_RE.finditer(text):
        _add_replace(m, False)
    for m in _PATCH_IMP_REPLACE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        _add_replace(m, True)

    for m in _PATCH_DELETE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        stmt = m.group(0).strip()
        # Check the containing line/sentence to ensure it isn't actually "deleted and replaced"
        ls = max(0, text.rfind("\n", 0, m.start()) + 1)
        le = text.find("\n", m.end())
        line = text[ls:(le if le != -1 else len(text))]
        if _REPLACE_CUE_RE.search(line):
            continue
        m_id = _re.search(rf"(?i){_SEC_REF}", stmt)
        tid = m_id.group(1) if m_id else ""
        if not tid:
            continue
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "delete",
            "full_replace": True,
            "body": "",
            "verbatim": stmt,
            "start": m.start(),
        })
    patches.sort(key=lambda p: p["start"])
    return patches


def _locate_verbatim(verb: str, doc) -> dict | None:
    if not verb:
        return None
    hit = grounding.locate(verb, doc.pages)
    if hit:
        return hit
    lines = [ln.strip() for ln in verb.splitlines() if ln.strip()]
    if len(lines) > 1 and all(grounding.locate(ln, doc.pages) for ln in lines):
        return grounding.locate(lines[0], doc.pages)
    return None


def _same_event(a: dict, b: dict) -> bool:
    va, vb = a.get("value"), b.get("value")
    if va is None or vb is None:
        return va is vb and a.get("op") == b.get("op") and a.get("target") == b.get("target")
    return _same(str(va), str(vb))


def _cov_is_complete(cov: dict | None) -> bool:
    if not isinstance(cov, dict) or cov.get("mode") != "full":
        return False
    return (
        float(cov.get("coverage_ratio", 0.0)) >= 0.9999
        and not cov.get("uninspected_pages")
        and not cov.get("low_quality_scan_pages")
        and not cov.get("uninspected_visual_pages")
        and not cov.get("budget_exceeded")
    )


def _enrich_item(it: dict, *, doc_id: str, role: str, order_index: int, page_number: int | None) -> dict:
    out = dict(it)
    out.setdefault("doc_id", doc_id)
    out.setdefault("role", role)
    out.setdefault("order_index", order_index)
    if page_number is not None and out.get("page_number") is None:
        out["page_number"] = page_number
    return out


_VISUAL_KEYS = ("crop_bbox", "crop_sha256", "crop_dpi", "verbatim_caption")


def _carry_visual(dst: dict, src: dict) -> None:
    if src.get("source") == "vlm-crop":
        dst["source"] = "vlm-crop"
        for k in _VISUAL_KEYS:
            if src.get(k) is not None:
                dst[k] = list(src[k]) if isinstance(src[k], list) else src[k]


def _mk_hit(doc, value, verbatim, dated, mechanisms, *, doc_id=None, role=None,
            order_index=None, page_number=None, has_supersession=None,
            computed=False, delta=False, spans=None, op=None, target=None) -> dict:
    """Single constructor for all hit dicts (fast and unified paths)."""
    hit: dict = {"doc": doc}
    if doc_id is not None:
        hit["doc_id"] = doc_id
    if role is not None:
        hit["role"] = role
    if order_index is not None:
        hit["order_index"] = order_index
    if page_number is not None:
        hit["page_number"] = page_number
    hit["value"] = value
    hit["verbatim"] = verbatim
    hit["dated"] = dated
    if has_supersession is not None:
        hit["has_supersession"] = has_supersession
    hit["computed"] = computed
    if delta:
        hit["delta"] = True
    if spans is not None:
        hit["spans"] = spans
    hit["mechanisms"] = mechanisms
    if op is not None:
        hit["op"] = op
    if target is not None:
        hit["target"] = target
    return hit


def _abstain(alternatives, superseded, *, doc_id, role, order_index, coverage,
             note, contradiction=False, mechanisms=None) -> dict:
    """Single constructor for co-equal-conflict NEEDS_REVIEW returns."""
    out: dict = {"value": None, "grounded": False}
    if contradiction:
        out["contradiction"] = True
    out["chain"] = []
    out["alternatives"] = alternatives
    out["superseded"] = superseded
    out["decision"] = "NEEDS_REVIEW"
    out["doc_id"] = doc_id
    out["role"] = role
    out["order_index"] = order_index
    out["coverage"] = coverage
    out["note"] = note
    out["mechanisms"] = list(mechanisms) if mechanisms is not None else ["operative-abstain"]
    return out


def _apply_section_patch(doc, text, active_sec_ids, active_sec_heading, qfields,
                          field, *, i, did=None, role=None, order_index=None,
                          is_dated=False) -> dict | None:
    """Try a section-addressed replace/delete patch for doc `i`.

    Returns the hit dict (via `_mk_hit`) or None. Extended unified keys
    (doc_id/role/order_index/page_number/has_supersession) are included only
    when `did` is given (unified path); the fast path omits them.
    """
    patches = [p for p in _extract_section_patches(text) if p["canon_id"] in active_sec_ids]
    if not patches:
        return None
    full = did is not None
    patch = patches[-1]
    if patch["op"] == "replace" and patch["body"]:
        body_doc = Document(format=doc.format, pages=[Page(number=1, text=patch["body"])])
        r_res = query(body_doc, qfields, None, deep=False)
        r_got = (r_res["fields"] or {}).get(field["name"]) or {}
        used_heading = False
        if (r_got.get("value") is None or not r_got.get("grounded")) and active_sec_heading:
            headed_doc = Document(format=doc.format, pages=[Page(number=1, text=f"{active_sec_heading}\n{patch['body']}")])
            r_res = query(headed_doc, qfields, None, deep=False)
            r_got = (r_res["fields"] or {}).get(field["name"]) or {}
            used_heading = True
        if r_got.get("value") is not None and r_got.get("grounded"):
            rverb = (r_got.get("verbatim") or "").strip()
            if used_heading and active_sec_heading and rverb.lower().startswith(active_sec_heading.lower()):
                rverb = rverb[len(active_sec_heading):].strip()
            loc_verb = None
            loc_hit = None
            for cand_v in (rverb, patch["body"], patch["body"].splitlines()[0].strip(), patch["verbatim"]):
                if cand_v:
                    lh = _locate_verbatim(cand_v, doc)
                    if lh:
                        loc_verb = cand_v
                        loc_hit = lh
                        break
            if loc_verb and not (used_heading and not rverb and active_sec_heading and str(r_got["value"]) in active_sec_heading):
                return _mk_hit(i, r_got["value"], loc_verb, is_dated, ["operative-patch-replace"],
                               doc_id=did, role=role, order_index=order_index,
                               page_number=(loc_hit.get("page_number") if loc_hit else 1) if full else None,
                               has_supersession=True if full else None,
                               computed=bool(r_got.get("computed")))
    if patch["full_replace"]:
        lh = _locate_verbatim(patch["verbatim"], doc)
        if lh:
            op_name = "delete" if patch["op"] == "delete" else "replace-void"
            mech = "operative-patch-delete" if patch["op"] == "delete" else "operative-patch-void"
            return _mk_hit(i, None, patch["verbatim"], is_dated, [mech],
                           doc_id=did, role=role, order_index=order_index,
                           page_number=lh.get("page_number", 1) if full else None,
                           has_supersession=True if full else None,
                           computed=False, op=op_name, target=patch["canon_id"])
    return None
