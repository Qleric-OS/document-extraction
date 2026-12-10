"""Cross-document table-to-table and table-to-prose restatement reconciliation.

Pure stdlib + internal ingest/tables/verify modules only. Zero LLM calls, zero ML deps,
zero domain vocabularies. Aligns row labels + period columns across sequential filings
with unit normalization, grounded cell provenance, and fail-closed Decision Gates.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Sequence

from .. import grounding
from ..documents import Document, Page
from ..normalize.canonical import _extract_numeric
from .align import align_renamed_rows, extract_fact_tags
from .hierarchy import _parse_unit_match, tables_to_json

_FN_TRAIL_RE = re.compile(r"(?:\s*(?:\(\s*[1-9a-h*†‡]\d?\s*\)|\[\s*[1-9a-h*†‡]\d?\s*\]|[*†‡¹²³⁴⁵⁶⁷⁸⁹]))+$")
_QUAL_ADJ_RE = re.compile(r"(?i)\b(?:restatement\s+adjustments?|adjustments?|variance|difference|change)\b")
_QUAL_PRIOR_RE = re.compile(r"(?i)\b(?:as\s+previously\s+reported|previously\s+reported|as\s+originally\s+reported|as\s+reported)\b")
_QUAL_RESTATED_RE = re.compile(r"(?i)\b(?:as\s+restated|restated|amended\s+and\s+restated|as\s+revised|revised)\b")
_QUAL_UNAUDITED_RE = re.compile(r"(?i)\b(?:unaudited|audited)\b")

_RESTATE_CUE_RE = re.compile(
    r"(?i)\b(?:restatement\s+of(?:\s+previously\s+issued)?|as\s+restated|"
    r"restated\s+(?:consolidated|financial|balances?|statements?|results?)|"
    r"correction\s+of\s+(?:an?\s+)?errors?|prior[- ]period\s+adjustment|"
    r"revision\s+of\s+prior|amendment\s+no\.?\s*\d+|amended\s+and\s+restated)\b"
)

_QUARTER_RE = re.compile(r"(?i)\b(Q[1-4])\s*['’]?(20\d{2}|19\d{2}|\d{2})\b")
_YEAR_END_DATE_RE = re.compile(
    r"(?i)\b(?:(?:fiscal\s+)?(?:year|period)\s+ended\s+|as\s+of\s+|at\s+)?"
    r"(?:december|dec\.?)\s+31,?\s+(19\d{2}|20\d{2})\b"
)
_FY_YEAR_RE = re.compile(r"(?i)\b(?:fy|fiscal\s+year|fiscal)\s*['’]?(\d{2,4})\b")
_MONTH_DATE_RE = re.compile(
    r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2}),?\s+(19\d{2}|20\d{2})\b"
)
_BARE_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PAREN_QUAL_RE = re.compile(r"\([^)]{1,80}\)")
_NUM_CHECK_RE = re.compile(r"^-?\s*(?:\(\s*)?[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*(?:\))?\s*%?$")
_SPACE_PUNCT_RE = re.compile(r"[^a-z0-9]+")
_PROSE_SCALE_RE = re.compile(r"(?i)\b(thousand|million|billion)\b")

_MONTH_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

@dataclass(frozen=True)
class TableCellClaim:
    """Grounded table line-item value normalized across period/scale units."""

    doc_index: int
    doc_id: str
    role: str
    page_number: int
    row_key: str
    row_label: str
    row_qualifier: str
    period_key: str
    col_header: str
    col_qualifier: str
    raw_value: str
    numeric_value: float
    scale_multiplier: float
    scaled_value: float
    verbatim: str
    bbox: tuple[float, ...]
    restatement_verbatim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc_index,
            "doc_id": self.doc_id,
            "role": self.role,
            "page_number": self.page_number,
            "row_key": self.row_key,
            "row_label": self.row_label,
            "row_qualifier": self.row_qualifier,
            "period_key": self.period_key,
            "col_header": self.col_header,
            "col_qualifier": self.col_qualifier,
            "raw_value": self.raw_value,
            "numeric_value": self.numeric_value,
            "scale_multiplier": self.scale_multiplier,
            "scaled_value": self.scaled_value,
            "verbatim": self.verbatim,
            "bbox": list(self.bbox),
            "restatement_verbatim": self.restatement_verbatim,
        }

def _canon_row_key(label: str) -> tuple[str, str]:
    s = " ".join((label or "").split()).strip()
    s = _FN_TRAIL_RE.sub("", s).strip()
    qual = ""
    if _QUAL_PRIOR_RE.search(s):
        qual = "prior_reported"
        s = _QUAL_PRIOR_RE.sub("", s)
    elif _QUAL_RESTATED_RE.search(s):
        qual = "restated"
        s = _QUAL_RESTATED_RE.sub("", s)
    elif _QUAL_UNAUDITED_RE.search(s):
        s = _QUAL_UNAUDITED_RE.sub("", s)
    s = _PAREN_QUAL_RE.sub(lambda m: "" if not any(ch.isalnum() for ch in m.group(0)[1:-1]) else m.group(0), s)
    s = s.replace("&", " and ")
    key = _SPACE_PUNCT_RE.sub(" ", s.lower()).strip()
    return key, qual

def _parse_col_period_and_qual(header: str) -> tuple[str, str, float | None]:
    raw = " ".join((header or "").split()).strip()
    if not raw: return "", "", None

    qual = ""
    if _QUAL_ADJ_RE.search(raw):
        qual = "adjustment"
    elif _QUAL_PRIOR_RE.search(raw):
        qual = "prior_reported"
    elif _QUAL_RESTATED_RE.search(raw):
        qual = "restated"

    col_unit = _parse_unit_match(raw)
    col_mult = float(col_unit["multiplier"]) if col_unit and col_unit.get("multiplier") else None

    cleaned = _QUAL_PRIOR_RE.sub("", raw)
    cleaned = _QUAL_RESTATED_RE.sub("", cleaned)
    cleaned = _QUAL_ADJ_RE.sub("", cleaned)
    cleaned = _QUAL_UNAUDITED_RE.sub("", cleaned)
    cleaned = _PAREN_QUAL_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ,:;-")

    m_q = _QUARTER_RE.search(raw)
    if m_q:
        yr = m_q.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{m_q.group(1).lower()} {yr}", qual, col_mult

    m_ye = _YEAR_END_DATE_RE.search(raw)
    if m_ye: return m_ye.group(1), qual, col_mult

    m_fy = _FY_YEAR_RE.search(raw)
    if m_fy:
        yr = m_fy.group(1)
        if len(yr) == 2:
            yr = f"20{yr}"
        return yr, qual, col_mult

    m_mdy = _MONTH_DATE_RE.search(raw)
    if m_mdy:
        mo = _MONTH_NUM.get(m_mdy.group(1).lower().rstrip("."))
        dy, yr = int(m_mdy.group(2)), m_mdy.group(3)
        if mo == 12 and dy == 31: return yr, qual, col_mult
        if mo: return f"{yr}-{mo:02d}-{dy:02d}", qual, col_mult

    m_yr = _BARE_YEAR_RE.search(cleaned or raw)
    if m_yr: return m_yr.group(1), qual, col_mult

    return _SPACE_PUNCT_RE.sub(" ", (cleaned or raw).lower()).strip(), qual, col_mult

def _parse_table_number(raw: str) -> float | None:
    s = " ".join((raw or "").split()).strip()
    if not s or s in ("-", "—", "–", "--", "N/A", "n/a", "nil"): return None
    s = _FN_TRAIL_RE.sub("", s).strip()
    if not _NUM_CHECK_RE.match(s): return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    val = _extract_numeric(s)
    if val is None: return None
    if neg and val > 0:
        val = -val
    return float(val)

def _find_page_restatement_cue(doc: Document, page_numbers: Sequence[int]) -> str:
    pg_map = {p.number: p for p in doc.pages}
    check_nums = list(dict.fromkeys([*page_numbers, 1]))
    for pn in check_nums:
        pg = pg_map.get(pn)
        if pg is None: continue
        for raw_ln in (pg.text or "").splitlines():
            ln = raw_ln.strip()
            if len(ln) < 6 or not _RESTATE_CUE_RE.search(ln): continue
            cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
            if grounding.locate(cand, [pg], exact=True): return cand
    return ""

def _ground_cell_verbatim(doc: Document, page_num: int, label: str, raw_val: str) -> str | None:
    pg = next((p for p in doc.pages if p.number == page_num), None)
    search_pages = [pg] if pg is not None else doc.pages
    rv = " ".join((raw_val or "").split()).strip()
    lbl = " ".join((label or "").split()).strip()
    if not rv: return None

    # Prefer the exact rendered table line containing all significant label tokens and value
    if pg is not None and pg.text:
        lbl_toks = [w for w in _SPACE_PUNCT_RE.sub(" ", lbl.lower()).split() if len(w) >= 3][:3]
        lines_with_val = [ln.strip() for ln in pg.text.splitlines() if ln.strip() and rv in ln]
        for ln in lines_with_val:
            low_ln = ln.lower()
            if lbl_toks and all(tk in low_ln for tk in lbl_toks):
                cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand
        for ln in lines_with_val:
            low_ln = ln.lower()
            if not lbl_toks or any(tk in low_ln for tk in lbl_toks):
                cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand

    # Fallback: combined label + value or bare raw value exact on page
    for probe in (f"{lbl} {rv}", rv):
        if probe and grounding.locate(probe, search_pages, exact=True): return probe
    if pg is not None and search_pages is not doc.pages:
        if grounding.locate(rv, doc.pages, exact=True): return rv
    return None

def extract_table_claims(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
) -> list[TableCellClaim]:
    """Extract normalized, grounded table line-item claims from one document at $0."""
    claims: list[TableCellClaim] = []
    tbls = tables_to_json(doc)
    if not tbls: return claims

    for tbl in tbls:
        pages = list(tbl.get("pages") or [])
        tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
        cue = _find_page_restatement_cue(doc, pages)
        cont_cap = str(tbl.get("continued_caption") or "").strip()
        if not cue and cont_cap and _RESTATE_CUE_RE.search(cont_cap):
            if grounding.locate(cont_cap, doc.pages, exact=True):
                cue = cont_cap

        col_keys = list(tbl.get("columns") or [])
        parsed_cols: dict[str, tuple[str, str, float | None]] = {}
        for ck in col_keys[1:]:
            parsed_cols[ck] = _parse_col_period_and_qual(ck)

        for row in tbl.get("rows") or []:
            raw_label = str(row.get("label") or "").strip()
            row_key, row_qual = _canon_row_key(raw_label)
            if not row_key: continue
            pg_num = int(row.get("page_number") or (pages[0] if pages else 1))
            values = row.get("values") or {}
            bboxes = row.get("bboxes") or {}

            for ck in col_keys[1:]:
                p_key, col_qual, col_mult = parsed_cols.get(ck, ("", "", None))
                if not p_key or col_qual == "adjustment": continue
                raw_v = str(values.get(ck) or "").strip()
                num = _parse_table_number(raw_v)
                if num is None: continue
                mult = col_mult if col_mult is not None else tbl_scale
                verb = _ground_cell_verbatim(doc, pg_num, raw_label, raw_v)
                if not verb: continue
                cb = tuple(float(x) for x in (bboxes.get(ck) or ()))
                claims.append(
                    TableCellClaim(
                        doc_index=doc_index,
                        doc_id=doc_id,
                        role=role,
                        page_number=pg_num,
                        row_key=row_key,
                        row_label=raw_label,
                        row_qualifier=row_qual,
                        period_key=p_key,
                        col_header=ck,
                        col_qualifier=col_qual,
                        raw_value=raw_v,
                        numeric_value=num,
                        scale_multiplier=mult,
                        scaled_value=num * mult,
                        verbatim=verb,
                        bbox=cb,
                        restatement_verbatim=cue,
                    )
                )
    return claims

def _normalize_doc_inputs(
    docs: dict[str, Document] | Sequence[Any],
    doc_ids: Sequence[str] | None,
    roles: Sequence[str | None] | None,
) -> list[tuple[str, Document, str]]:
    out: list[tuple[str, Document, str]] = []
    if isinstance(docs, dict):
        items = list(docs.items())
        for i, (did, doc) in enumerate(items):
            rl = roles[i] if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            out.append((str(did), doc, str(rl)))
        return out

    for i, entry in enumerate(docs):
        if isinstance(entry, tuple):
            did = str(entry[0])
            doc = entry[1]
            rl = str(entry[2]) if len(entry) >= 3 and entry[2] else (
                roles[i] if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            )
            out.append((did, doc, rl))
        else:
            did = str(doc_ids[i]) if (doc_ids and i < len(doc_ids)) else f"doc_{i}"
            rl = str(roles[i]) if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            out.append((did, entry, rl))
    return out

def _nums_close(a: float, b: float, tol: float, rel_tol: float) -> bool:
    limit = max(tol, rel_tol * max(abs(a), abs(b)))
    return abs(a - b) <= limit

def reconcile_tables(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    align_renamed: bool = False,
    semantic_matcher: Any = None,
    align_threshold: float = 0.55,
) -> dict[str, Any]:
    """Reconcile matching row-key + period-column table values across ordered filings at $0."""
    entries = _normalize_doc_inputs(docs, doc_ids, roles)
    ordered_ids = [did for did, _, _ in entries]

    all_claims: list[TableCellClaim] = []
    for idx, (did, doc, rl) in enumerate(entries):
        all_claims.extend(extract_table_claims(doc, did, doc_index=idx, role=rl))

    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
        try:
            tag_by_doc = [extract_fact_tags(doc) for _, doc, _ in entries]
        except Exception:
            tag_by_doc = [{} for _ in entries]
        try:
            alias_map, align_evidence = align_renamed_rows(
                all_claims, tol=tol, rel_tol=rel_tol, semantic_matcher=semantic_matcher,
                threshold=float(align_threshold), doc_ids=ordered_ids, fact_tags_by_doc=tag_by_doc,
            )
        except Exception:
            alias_map, align_evidence = {}, {}
        if alias_map:
            rewritten: list[TableCellClaim] = []
            for c in all_claims:
                if c.row_key in alias_map:
                    rewritten.append(replace(c, row_key=alias_map[c.row_key]))
                else:
                    rewritten.append(c)
            all_claims = rewritten

    by_pair: dict[tuple[str, str], list[TableCellClaim]] = {}
    for c in all_claims:
        by_pair.setdefault((c.row_key, c.period_key), []).append(c)
    items: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    restated_n = unchanged_n = drift_n = mismatch_n = 0

    for (rkey, pkey), clist in sorted(by_pair.items()):
        clist_ord = sorted(clist, key=lambda c: c.doc_index)
        prior_cols = [c for c in clist_ord if c.col_qualifier == "prior_reported"]
        primary_cols = [c for c in clist_ord if c.col_qualifier != "prior_reported"]

        # Keep latest claim per doc_index for primary series (prefer explicit "restated" col if both appear)
        by_doc_primary: dict[int, TableCellClaim] = {}
        for c in primary_cols:
            prev_c = by_doc_primary.get(c.doc_index)
            if prev_c is None or c.col_qualifier == "restated":
                by_doc_primary[c.doc_index] = c
        series = [by_doc_primary[di] for di in sorted(by_doc_primary)]
        if not series and prior_cols:
            series = [prior_cols[-1]]

        # Check whether any side-by-side "As Previously Reported" disagrees with earlier filing's reported number
        baseline_mismatch = None
        for pc in prior_cols:
            earlier = [c for c in series if c.doc_index < pc.doc_index]
            if not earlier: continue
            base_c = earlier[-1]
            if not _nums_close(base_c.scaled_value, pc.scaled_value, tol, rel_tol):
                baseline_mismatch = (base_c, pc)
                break

        if baseline_mismatch is not None:
            mismatch_n += 1
            c_old, c_rep = baseline_mismatch
            item = {
                "row_key": rkey,
                "period_key": pkey,
                "status": "PRIOR_BASELINE_MISMATCH",
                "decision": "NEEDS_REVIEW",
                "contradiction": True,
                "grounded": False,
                "value": None,
                "alternatives": [c_old.to_dict(), c_rep.to_dict()],
                "superseded": [],
                "chain": [],
            }
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        prior_docs_seen = {pc.doc_index for pc in prior_cols}

        # Deduplicate unchanged consecutive scaled values across filings
        transitions_ok = True
        changed_any = False
        unmotivated_pair: tuple[TableCellClaim, TableCellClaim] | None = None
        superseded: list[float] = []
        restatement_bases: list[str] = []

        unique_series: list[TableCellClaim] = [series[0]]
        for idx_s in range(1, len(series)):
            prev_c, cur_c = unique_series[-1], series[idx_s]
            if _nums_close(prev_c.scaled_value, cur_c.scaled_value, tol, rel_tol):
                # Keep latest occurrence so provenance tracks most recent filing
                unique_series[-1] = cur_c
                continue
            changed_any = True
            has_auth = bool(
                cur_c.col_qualifier == "restated"
                or cur_c.row_qualifier == "restated"
                or cur_c.restatement_verbatim
                or cur_c.doc_index in prior_docs_seen
                or (cur_c.role or "").lower().startswith(("amend", "restat"))
            )
            if not has_auth:
                transitions_ok = False
                unmotivated_pair = (prev_c, cur_c)
                break
            superseded.append(prev_c.scaled_value)
            if cur_c.restatement_verbatim:
                restatement_bases.append(cur_c.restatement_verbatim)
            unique_series.append(cur_c)

        if not transitions_ok and unmotivated_pair is not None:
            drift_n += 1
            c_a, c_b = unmotivated_pair
            item = {
                "row_key": rkey,
                "period_key": pkey,
                "status": "UNMOTIVATED_DRIFT",
                "decision": "NEEDS_REVIEW",
                "contradiction": True,
                "grounded": False,
                "value": None,
                "alternatives": [c_a.to_dict(), c_b.to_dict()],
                "superseded": superseded,
                "chain": [],
            }
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        latest = unique_series[-1]
        if changed_any:
            restated_n += 1
            status = "RESTATED"
            delta = latest.scaled_value - unique_series[0].scaled_value
        else:
            unchanged_n += 1
            status = "UNCHANGED"
            delta = 0.0

        item = {
            "row_key": rkey,
            "period_key": pkey,
            "status": status,
            "decision": "VERIFIED",
            "contradiction": False,
            "grounded": True,
            "value": latest.scaled_value,
            "raw_value": latest.raw_value,
            "scale_multiplier": latest.scale_multiplier,
            "doc": latest.doc_index,
            "doc_id": latest.doc_id,
            "role": latest.role,
            "page_number": latest.page_number,
            "verbatim": latest.verbatim,
            "bbox": list(latest.bbox),
            "delta": delta,
            "restatement_basis": restatement_bases,
            "superseded": superseded,
            "chain": [c.to_dict() for c in unique_series],
        }
        items.append(item)
        by_key[(rkey, pkey)] = item

    doc_decision = "VERIFIED" if (drift_n == 0 and mismatch_n == 0 and items) else "NEEDS_REVIEW"
    if not items:
        doc_decision = "NEEDS_REVIEW"
    if align_evidence:
        by_canon: dict[str, list[dict[str, Any]]] = {}
        for ak, ev in align_evidence.items():
            by_canon.setdefault(str(ev.get("canonical_row_key") or ""), []).append(ev)
        for item in items:
            evs = by_canon.get(str(item.get("row_key") or ""))
            if evs:
                evs_sorted = sorted(evs, key=lambda e: str(e.get("alias_row_key") or ""))
                item["alignment_evidence"] = evs_sorted[0] if len(evs_sorted) == 1 else evs_sorted
                item["alias_row_keys"] = sorted(str(e.get("alias_row_key") or "") for e in evs_sorted)
    return {
        "decision": doc_decision,
        "doc_ids": ordered_ids,
        "items": items,
        "by_key": by_key,
        "restated_count": restated_n,
        "unchanged_count": unchanged_n,
        "drift_count": drift_n,
        "baseline_mismatch_count": mismatch_n,
        "alias_map": dict(alias_map),
        "alignment_evidence": dict(align_evidence),
        "aligned_count": len(alias_map),
    }

def _parse_prose_number(entry: dict[str, Any] | None) -> float | None:
    if not isinstance(entry, dict) or not entry.get("grounded") or entry.get("value") is None: return None
    if entry.get("decision") == "NEEDS_REVIEW" or entry.get("contradiction"): return None
    val = entry["value"]
    if isinstance(val, (int, float)) and not isinstance(val, bool): return float(val)
    raw = str(val).strip()
    if not raw: return None
    neg = raw.startswith("(") and raw.endswith(")")
    clean_s = raw[1:-1].strip() if neg else raw
    num = _extract_numeric(clean_s)
    if num is None: return None
    if neg and num > 0:
        num = -num
    m_sc = _PROSE_SCALE_RE.search(clean_s) or _PROSE_SCALE_RE.search(str(entry.get("verbatim") or ""))
    if m_sc and abs(num) < 100_000:
        unit = m_sc.group(1).lower()
        if unit == "thousand":
            num *= 1_000.0
        elif unit == "million":
            num *= 1_000_000.0
        elif unit == "billion":
            num *= 1_000_000_000.0
    return float(num)

def reconcile_table_prose(
    docs: dict[str, Document] | Sequence[Any],
    rules: Sequence[tuple[Any, ...]],
    *,
    fields: Sequence[dict[str, Any]] = (),
    prose_results: dict[str, dict[str, Any]] | None = None,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    coverage: str = "fast",
    tol: float = 0.01,
    rel_tol: float = 0.005,
    heal: bool = False,
    pdf_data: bytes | None = None,
    pdf_data_by_doc: dict[str, bytes] | None = None,
    heal_fn=None,
    heal_model: str | None = None,
    max_heal_rounds: int = 2,
    max_heal_crops: int = 6,
) -> dict[str, Any]:
    """Verify restated tables against narrative footnote prose & table sum invariants at $0."""
    entries = _normalize_doc_inputs(docs, doc_ids, roles)
    ordered_docs = [d for _, d, _ in entries]
    ordered_ids = [did for did, _, _ in entries]
    ordered_roles = [rl for _, _, rl in entries]

    tbl_res = reconcile_tables(ordered_docs, doc_ids=ordered_ids, roles=ordered_roles, tol=tol)
    by_key = tbl_res["by_key"]

    prose_map: dict[str, dict[str, Any]] = dict(prose_results or {})
    if fields and not prose_results:
        from ..resolve import resolve as _resolve_fn
        for f in fields:
            prose_map[f["name"]] = _resolve_fn(
                ordered_docs,
                f,
                roles=ordered_roles,
                doc_ids=ordered_ids,
                coverage=coverage,
                reconcile=True,
            )

    checks: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    for rule in rules:
        op = str(rule[0])
        if op in ("table_prose_eq", "table_prose_le", "table_prose_ge"):
            rkey_raw, pkey_raw, fname = str(rule[1]), str(rule[2]), str(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            rkey, _ = _canon_row_key(rkey_raw)
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            t_item = by_key.get((rkey, pkey))
            p_entry = prose_map.get(fname)
            p_val = _parse_prose_number(p_entry)

            if not t_item or t_item.get("decision") != "VERIFIED" or not t_item.get("grounded") or p_val is None:
                viol = {
                    "rule": list(rule),
                    "ok": False,
                    "reason": "missing_or_unverified_operand",
                    "table_item": t_item,
                    "prose_field": fname,
                }
                checks.append(viol)
                violations.append(viol)
                continue
            t_val = float(t_item["value"])
            lim = max(r_tol, rel_tol * max(abs(t_val), abs(p_val)))
            if op == "table_prose_eq":
                passed = abs(t_val - p_val) <= lim
            elif op == "table_prose_le":
                passed = t_val <= p_val + lim
            else:
                passed = t_val >= p_val - lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "table_value": t_val,
                "prose_value": p_val,
                "table_verbatim": t_item["verbatim"],
                "prose_verbatim": p_entry.get("verbatim") if isinstance(p_entry, dict) else "",
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)

        elif op == "table_prose_sum_eq":
            rkey_raw, pkey_raw, fnames = str(rule[1]), str(rule[2]), list(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            rkey, _ = _canon_row_key(rkey_raw)
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            t_item = by_key.get((rkey, pkey))
            p_vals = [_parse_prose_number(prose_map.get(fn)) for fn in fnames]

            if not t_item or t_item.get("decision") != "VERIFIED" or not t_item.get("grounded") or any(v is None for v in p_vals):
                viol = {
                    "rule": list(rule),
                    "ok": False,
                    "reason": "missing_or_unverified_operand",
                    "table_item": t_item,
                }
                checks.append(viol)
                violations.append(viol)
                continue
            t_val = float(t_item["value"])
            sum_p = sum(float(v) for v in p_vals if v is not None)
            lim = max(r_tol, rel_tol * max(abs(t_val), abs(sum_p)))
            passed = abs(t_val - sum_p) <= lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "table_value": t_val,
                "prose_sum": sum_p,
                "parts": [float(v) for v in p_vals if v is not None],
                "table_verbatim": t_item["verbatim"],
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)

        elif op == "table_sum_eq":
            part_rows_raw, tot_row_raw, pkey_raw = list(rule[1]), str(rule[2]), str(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            tot_key, _ = _canon_row_key(tot_row_raw)
            t_tot = by_key.get((tot_key, pkey))
            part_items = [by_key.get((_canon_row_key(str(pr))[0], pkey)) for pr in part_rows_raw]

            if (
                not t_tot or t_tot.get("decision") != "VERIFIED" or not t_tot.get("grounded")
                or any(not pi or pi.get("decision") != "VERIFIED" or not pi.get("grounded") for pi in part_items)
            ):
                viol = {"rule": list(rule), "ok": False, "reason": "missing_or_unverified_operand"}
                checks.append(viol)
                violations.append(viol)
                continue
            parts_sum = sum(float(pi["value"]) for pi in part_items if pi is not None)
            tot_val = float(t_tot["value"])
            lim = max(r_tol, rel_tol * max(abs(tot_val), abs(parts_sum)))
            passed = abs(parts_sum - tot_val) <= lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "parts_sum": parts_sum,
                "total_value": tot_val,
                "total_verbatim": t_tot["verbatim"],
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)
        else:
            raise ValueError(f"unsupported table_prose rule operator {op!r}")

    overall = (
        "VERIFIED"
        if (tbl_res["decision"] == "VERIFIED" and not violations)
        else "NEEDS_REVIEW"
    )
    out = {
        "decision": overall,
        "tables": tbl_res,
        "prose": prose_map,
        "checks": checks,
        "violations": violations,
    }
    if heal and violations:
        try:
            from ..heal import heal_table_prose_result as _heal_tp
            pdf_map: dict[str, bytes] = dict(pdf_data_by_doc or {})
            if pdf_data is not None and not pdf_map and len(entries) == 1:
                pdf_map[entries[0][0]] = pdf_data
            docs_by_id = {did: d for did, d, _ in entries}
            _heal_tp(out, docs_by_id, rules, pdf_data_by_doc=pdf_map,
                     heal_fn=heal_fn, model=heal_model,
                     max_heal_rounds=max_heal_rounds, max_heal_crops=max_heal_crops,
                     tol_default=tol, rel_tol=rel_tol)
        except Exception:
            pass
    if "repair_trace" not in out:
        out["repair_trace"] = []
    return out
