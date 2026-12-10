"""Closed-loop self-healing extraction: residual localizer plus surgical cell repair.

Stdlib plus internal ingest plus normalize modules only: zero fitz import
(raster work stays quarantined inside qleric.ingest.images), zero mandatory
ML deps, zero domain vocabulary. All vision calls stay behind explicit
opt-in flags and injectable stubs so keyless runs cost exactly $0.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from . import grounding
from .documents import Document
from .ingest.images import crop_page_region
from .normalize.canonical import _extract_numeric

MAX_HEAL_ROUNDS = 2
MAX_HEAL_CROPS = 6
HEAL_DPI = 200
HEAL_PAD = 8.0

_HEAL_SYSTEM = (
    "You are a precise document reader. Transcribe ONLY what is visibly printed "
    "inside the cropped image. Return JSON only. Never compute sums, never adjust "
    "digits to match any sum, never guess blurred characters. When the crop does "
    "not clearly show a number, return null transcription."
)

_HEAL_USER = (
    "TASK: Literal transcription of the cropped numeric cell.\n"
    "1. Copy the exact characters printed (digits, commas, decimal point, marks).\n"
    "2. State whether the number is wrapped in parentheses.\n"
    "3. State whether a leading minus sign is visible.\n"
    "4. Copy any scale words visible in the crop, or null.\n"
    "Return JSON matching the requested shape. Do NOT compute or mention any sum."
)

_HEAL_BANNER_USER = (
    "TASK: Literal transcription of the cropped header banner.\n"
    "1. Copy the exact banner text printed (units, scale words, marks).\n"
    "2. State which scale word appears: hundred, thousand, million, billion, or null.\n"
    "Return JSON matching the requested shape. Do NOT compute or mention any sum."
)

_HEAL_SCHEMA_HINT = json.dumps({
    "transcription": "<exact printed string or null>",
    "has_parentheses": "<bool>",
    "has_minus": "<bool>",
    "scale_text": "<string or null>",
    "confidence": "high|medium|low",
})

_BANNER_SCHEMA_HINT = json.dumps({
    "transcription": "<exact banner string or null>",
    "scale_text": "<string or null>",
    "confidence": "high|medium|low",
})

_SCALE_WORD_MULT = {
    "hundred": 100.0,
    "hundreds": 100.0,
    "thousand": 1_000.0,
    "thousands": 1_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "billions": 1_000_000_000.0,
}
_SCALE_WORD_RE = re.compile(r"(?i)\b(hundreds?|thousands?|millions?|billions?)\b")
_NUM_CHECK_RE = re.compile(r"^-?\s*(?:\(\s*)?[$\u20ac\u00a3\u00a5]?\s*\d[\d,]*(?:\.\d+)?\s*(?:\))?\s*%?$")
_FN_TRAIL_RE = re.compile(r"(?:\s*(?:\(\s*[1-9a-h*\u2020\u2021]\d?\s*\)|\[\s*[1-9a-h*\u2020\u2021]\d?\s*\]|[*\u2020\u2021\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079]))+$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_DIGIT_ALT = {
    "8": ("3", "6", "0", "9", "5"),
    "3": ("8", "6", "9"),
    "6": ("8", "5", "0", "3"),
    "0": ("8", "6", "9"),
    "5": ("6", "8", "3"),
    "9": ("8", "0", "3"),
    "1": ("7",),
    "7": ("1", "2"),
    "2": ("7",),
}

_HEAL_CALL_KINDS = ("field", "table_row_cell", "table_item", "prose_field", "scale_banner")


def parse_heal_number(raw: Any) -> float | None:
    """Parse a numeric literal with table-style parenthesis sign handling."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = " ".join(str(raw).split()).strip()
    if not s or s in ("-", "\u2014", "\u2013", "--", "N/A", "n/a", "nil"):
        return None
    s = _FN_TRAIL_RE.sub("", s).strip()
    neg = s.startswith("(") and s.endswith(")")
    core = s[1:-1].strip() if neg else s
    num = _extract_numeric(core)
    if num is None and _NUM_CHECK_RE.match(s):
        num = _extract_numeric(core)
    if num is None:
        return None
    if neg and num > 0:
        num = -num
    return float(num)


def parse_scale_multiplier(text: Any) -> float | None:
    """Map banner scale words to a numeric multiplier, or None when absent."""
    if text is None:
        return None
    m = _SCALE_WORD_RE.search(str(text))
    if not m:
        return None
    return _SCALE_WORD_MULT.get(m.group(1).lower())


def _is_hex64(s: Any) -> bool:
    return isinstance(s, str) and bool(_HEX64_RE.match(s))


def _valid_bbox(bb: Any) -> bool:
    return (
        isinstance(bb, (list, tuple)) and len(bb) == 4
        and all(isinstance(v, (int, float)) and v == v for v in bb)
        and float(bb[2]) > float(bb[0]) and float(bb[3]) > float(bb[1])
    )


def _first_box(rec: dict[str, Any]) -> list[float] | None:
    bb = rec.get("bbox")
    if _valid_bbox(bb):
        return [float(v) for v in bb]
    if isinstance(bb, list) and bb and isinstance(bb[0], (list, tuple)):
        for cand in bb:
            if _valid_bbox(cand):
                return [float(v) for v in cand]
    boxes = rec.get("bboxes")
    if isinstance(boxes, list):
        for cand in boxes:
            if _valid_bbox(cand):
                return [float(v) for v in cand]
    return None


def _page_by_num(doc: Document) -> dict[int, Any]:
    return {p.number: p for p in doc.pages}


def _ocr_conf(doc: Document, page_num: int) -> float | None:
    try:
        m = doc.meta.get("ocr_confidence") if isinstance(doc.meta, dict) else None
    except Exception:
        return None
    if not isinstance(m, dict):
        return None
    for k, v in m.items():
        try:
            if int(k) == int(page_num) and isinstance(v, (int, float)):
                return float(v)
        except Exception:
            continue
    return None


def _operand_from_field(fname: str, rec: dict[str, Any], doc: Document) -> dict[str, Any] | None:
    if not isinstance(rec, dict) or not rec.get("grounded") or rec.get("value") is None:
        return None
    num = parse_heal_number(rec.get("value"))
    if num is None:
        verb = rec.get("verbatim") if isinstance(rec.get("verbatim"), str) else ""
        num = parse_heal_number(verb)
    if num is None:
        return None
    pages = _page_by_num(doc)
    pno = rec.get("page_number")
    pg = pages.get(pno) if isinstance(pno, int) else None
    return {
        "key": fname,
        "kind": "field",
        "field_name": fname,
        "page_number": pno if isinstance(pno, int) else None,
        "bbox": _first_box(rec),
        "verbatim": rec.get("verbatim") if isinstance(rec.get("verbatim"), str) else None,
        "before_value": float(num),
        "before_literal": str(rec.get("value")),
        "confidence": str(rec.get("confidence") or ""),
        "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
        "scale_multiplier": 1.0,
    }


def _row_cell_box(row: dict[str, Any], col_key: str) -> list[float] | None:
    boxes = row.get("bboxes")
    if isinstance(boxes, dict):
        cand = boxes.get(col_key)
        if _valid_bbox(cand):
            return [float(v) for v in cand]
        for cand in boxes.values():
            if _valid_bbox(cand):
                return [float(v) for v in cand]
        return None
    if isinstance(boxes, list) and boxes:
        keys = [k for k in row.keys() if k not in ("verbatim", "bboxes", "page_number")]
        if col_key in keys:
            idx = keys.index(col_key)
            if idx < len(boxes) and _valid_bbox(boxes[idx]):
                return [float(v) for v in boxes[idx]]
        for cand in boxes:
            if _valid_bbox(cand):
                return [float(v) for v in cand]
    cand = row.get("bbox")
    if _valid_bbox(cand):
        return [float(v) for v in cand]
    return None


def _operand_from_row_cell(
    tfield: str,
    row_idx: int,
    col_key: str,
    row: dict[str, Any],
    field_rec: dict[str, Any],
    doc: Document,
    tables_json: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(row, dict) or col_key not in row:
        return None
    num = parse_heal_number(row.get(col_key))
    if num is None:
        return None
    pno = row.get("page_number")
    if not isinstance(pno, int):
        pno = field_rec.get("page_number")
    pages = _page_by_num(doc)
    pg = pages.get(pno) if isinstance(pno, int) else None
    box = _row_cell_box(row, col_key)
    if box is None and tables_json:
        want = " ".join(str(row.get(col_key) or "").split())
        for tj in tables_json:
            for r in tj.get("rows") or []:
                vals = r.get("values") or {}
                if col_key in vals and " ".join(str(vals[col_key]).split()) == want:
                    bbs = r.get("bboxes") or {}
                    cand = bbs.get(col_key)
                    if _valid_bbox(cand):
                        box = [float(v) for v in cand]
                        pno = r.get("page_number") if isinstance(r.get("page_number"), int) else pno
                        pg = pages.get(pno) if isinstance(pno, int) else pg
                        break
            if box is not None:
                break
    return {
        "key": f"{tfield}[{row_idx}].{col_key}",
        "kind": "table_row_cell",
        "field_name": tfield,
        "row_idx": row_idx,
        "col_key": col_key,
        "page_number": pno if isinstance(pno, int) else None,
        "bbox": box,
        "verbatim": str(row.get(col_key)),
        "before_value": float(num),
        "before_literal": str(row.get(col_key)),
        "confidence": str(field_rec.get("confidence") or row.get("confidence") or ""),
        "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
        "scale_multiplier": 1.0,
    }


def _operand_from_table_item(item: dict[str, Any], doc: Document) -> dict[str, Any] | None:
    if not isinstance(item, dict) or not item.get("grounded") or item.get("value") is None:
        return None
    try:
        val = float(item["value"])
    except Exception:
        return None
    mult = item.get("scale_multiplier")
    try:
        mult_f = float(mult) if mult is not None else 1.0
    except Exception:
        mult_f = 1.0
    pno = item.get("page_number")
    pages = _page_by_num(doc)
    pg = pages.get(pno) if isinstance(pno, int) else None
    box = None
    cand = item.get("bbox")
    if _valid_bbox(cand):
        box = [float(v) for v in cand]
    key = f"{item.get('row_key')}|{item.get('period_key')}"
    return {
        "key": key,
        "kind": "table_item",
        "page_number": pno if isinstance(pno, int) else None,
        "bbox": box,
        "verbatim": item.get("verbatim") if isinstance(item.get("verbatim"), str) else None,
        "before_value": float(val),
        "before_literal": str(item.get("raw_value") or item.get("verbatim") or val),
        "confidence": "",
        "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
        "scale_multiplier": mult_f,
        "row_key": str(item.get("row_key") or ""),
        "period_key": str(item.get("period_key") or ""),
        "doc_id": item.get("doc_id"),
    }


def _banner_operands(
    tables_json: Sequence[dict[str, Any]] | None,
    doc: Document,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not tables_json:
        return out
    pages = _page_by_num(doc)
    for ti, tj in enumerate(tables_json):
        su = tj.get("scale_unit") if isinstance(tj, dict) else None
        if not isinstance(su, dict):
            continue
        raw = str(su.get("raw") or "").strip()
        try:
            mult = float(su.get("multiplier") or 1.0)
        except Exception:
            mult = 1.0
        pno = su.get("page_number")
        if not isinstance(pno, int):
            pgs = tj.get("pages") or []
            pno = pgs[0] if pgs and isinstance(pgs[0], int) else None
        box = su.get("bbox")
        bbox = [float(v) for v in box] if _valid_bbox(box) else None
        if bbox is None and raw:
            hit = grounding.locate(raw, doc.pages, exact=True, ocr_tolerant=True)
            if hit and isinstance(hit.get("page_number"), int):
                pno = hit["page_number"]
        pg = pages.get(pno) if isinstance(pno, int) else None
        out.append({
            "key": f"scale_banner[{ti}]",
            "kind": "scale_banner",
            "table_idx": ti,
            "page_number": pno if isinstance(pno, int) else None,
            "bbox": bbox,
            "verbatim": raw or None,
            "before_value": float(mult),
            "before_literal": raw or str(mult),
            "confidence": "",
            "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
            "scale_multiplier": float(mult),
        })
    return out


def _would_fix(old: float, new: float, residual: float, is_target: bool, tol: float) -> bool:
    new_res = (residual - old + new) if is_target else (residual + old - new)
    return abs(new_res) <= tol


def _sign_flip_fixes(op_val: float, residual: float, is_target: bool, tol: float) -> bool:
    if abs(op_val) < 1e-12:
        return False
    return _would_fix(op_val, -op_val, residual, is_target, tol)


def _scale_shift_fixes(op_val: float, residual: float, is_target: bool, tol: float) -> int | None:
    if abs(op_val) < 1e-12:
        return None
    for k in (3, 6, 9, 2, 1):
        for cand in (op_val * (10.0 ** k), op_val / (10.0 ** k)):
            if _would_fix(op_val, cand, residual, is_target, tol):
                return k
    return None


def _digit_variants(raw: str) -> list[str]:
    s = " ".join((raw or "").split())
    if not s or not any(ch.isdigit() for ch in s):
        return []
    out: list[str] = []
    for i, ch in enumerate(s):
        if ch not in _DIGIT_ALT:
            continue
        for alt in _DIGIT_ALT[ch]:
            cand = s[:i] + alt + s[i + 1:]
            if cand != s:
                out.append(cand)
    return out[:24]


def _digit_swap_fixes(
    op: dict[str, Any],
    residual: float,
    is_target: bool,
    tol: float,
) -> bool:
    old = float(op.get("before_value") or 0.0)
    for cand_raw in _digit_variants(str(op.get("before_literal") or "")):
        cand = parse_heal_number(cand_raw)
        if cand is None:
            continue
        mult = float(op.get("scale_multiplier") or 1.0)
        if op.get("kind") == "table_item" and mult not in (0.0, 1.0):
            cand_scaled = cand * mult
        else:
            cand_scaled = cand
        if abs(cand_scaled - old) < 1e-12:
            continue
        if _would_fix(old, cand_scaled, residual, is_target, tol):
            return True
    return False


def _score_one(
    op: dict[str, Any],
    residual: float,
    tol: float,
    is_target: bool,
    doc: Document,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    if bool(op.get("ocr")):
        score += 3.0
        reasons.append("ocr_page")
    else:
        pno = op.get("page_number")
        if isinstance(pno, int):
            conf = _ocr_conf(doc, pno)
            if conf is not None and conf < 0.75:
                score += 2.0
                reasons.append("low_ocr_conf")
            elif conf is not None and conf < 0.85:
                score += 1.0
                reasons.append("soft_ocr_conf")
    if str(op.get("confidence") or "").lower() == "low":
        score += 2.0
        reasons.append("low_confidence")
    oval = float(op.get("before_value") or 0.0)
    if _sign_flip_fixes(oval, residual, is_target, tol):
        score += 3.0
        reasons.append("sign_flip_pattern")
    k = _scale_shift_fixes(oval, residual, is_target, tol)
    if k is not None:
        score += 3.0
        reasons.append(f"scale_10e{k}_pattern")
    if _digit_swap_fixes(op, residual, is_target, tol):
        score += 2.0
        reasons.append("digit_shape_pattern")
    if abs(abs(residual) - abs(oval)) <= tol and abs(oval) > 1e-12:
        score += 1.0
        reasons.append("delta_matches_magnitude")
    return score, reasons


def rank_suspects(
    target: dict[str, Any],
    parts: Sequence[dict[str, Any]],
    residual: float,
    tol: float,
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rank suspect operands for one violated sum-style rule.

    Returns suspect dicts sorted most-suspect-first. Each suspect carries
    ``score`` plus machine-readable ``reasons``. Pure $0: no raster, no model.
    """
    ranked: list[dict[str, Any]] = []
    for idx, op in enumerate([target, *parts]):
        is_target = idx == 0
        score, reasons = _score_one(op, residual, tol, is_target, doc)
        entry = dict(op)
        entry["score"] = round(float(score), 3)
        entry["reasons"] = reasons
        entry["before_reason"] = ";".join(reasons) if reasons else "residual_candidate"
        entry["is_target"] = is_target
        entry["part_index"] = None if is_target else idx - 1
        ranked.append(entry)
    banners = _banner_operands(tables_json, doc)
    tval = float(target.get("before_value") or 0.0)
    psum = sum(float(p.get("before_value") or 0.0) for p in parts)
    ratio_flag = False
    if abs(psum) > 1e-12 and abs(tval) > 1e-12:
        ratio = abs(tval) / abs(psum) if abs(psum) > abs(tval) else abs(psum) / abs(tval)
        for k in (3.0, 6.0, 9.0, 2.0):
            if abs(ratio - (10.0 ** k)) / (10.0 ** k) < 0.02:
                ratio_flag = True
                break
    for b in banners:
        score = 1.0
        reasons = ["header_banner"]
        if bool(b.get("ocr")):
            score += 2.0
            reasons.append("ocr_page")
        if ratio_flag:
            score += 3.0
            reasons.append("scale_ratio_pattern")
        entry = dict(b)
        entry["score"] = round(float(score), 3)
        entry["reasons"] = reasons
        entry["before_reason"] = ";".join(reasons)
        entry["is_target"] = False
        entry["part_index"] = None
        ranked.append(entry)
    ranked.sort(key=lambda e: (-float(e.get("score") or 0.0), str(e.get("key") or "")))
    return ranked


def localize_sum_eq(
    violation: dict[str, Any],
    fields_result: dict[str, dict[str, Any]],
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Localize one violated ``sum_eq`` rule to ranked suspect bboxes.

    Returns ``{residual, tol, target, parts, suspects}`` or None when operands
    are missing or unparsable. Pure $0.
    """
    rule = violation.get("rule") if isinstance(violation, dict) else None
    if not isinstance(rule, (list, tuple)) or len(rule) < 3 or str(rule[0]) != "sum_eq":
        return None
    parts_spec, total_field = rule[1], str(rule[2])
    tot_rec = (fields_result or {}).get(total_field)
    if not isinstance(tot_rec, dict):
        return None
    tot_num = parse_heal_number(tot_rec.get("value"))
    if tot_num is None:
        return None
    try:
        tol = float(rule[3]) if len(rule) >= 4 and rule[3] is not None else max(0.01, 1e-4 * abs(tot_num))
    except Exception:
        tol = max(0.01, 1e-4 * abs(tot_num))
    target = _operand_from_field(total_field, tot_rec, doc)
    if target is None:
        return None
    parts: list[dict[str, Any]] = []
    if isinstance(parts_spec, (list, tuple)) and len(parts_spec) == 3 and str(parts_spec[0]) == "table":
        tfield, col_key = str(parts_spec[1]), str(parts_spec[2])
        tbl_rec = (fields_result or {}).get(tfield)
        if not isinstance(tbl_rec, dict) or not isinstance(tbl_rec.get("value"), list):
            return None
        for idx, row in enumerate(tbl_rec["value"]):
            if not isinstance(row, dict) or col_key not in row:
                continue
            op = _operand_from_row_cell(tfield, idx, col_key, row, tbl_rec, doc, tables_json)
            if op is None:
                return None
            parts.append(op)
        if not parts:
            return None
    elif isinstance(parts_spec, (list, tuple)) and parts_spec:
        for pf in parts_spec:
            rec = (fields_result or {}).get(str(pf))
            op = _operand_from_field(str(pf), rec if isinstance(rec, dict) else {}, doc)
            if op is None:
                return None
            parts.append(op)
    else:
        return None
    psum = sum(float(p["before_value"]) for p in parts)
    residual = float(tot_num) - psum
    if abs(residual) <= tol:
        return None
    suspects = rank_suspects(target, parts, residual, tol, doc, tables_json=tables_json)
    return {
        "op": "sum_eq",
        "rule": list(rule),
        "tol": float(tol),
        "residual": float(residual),
        "target": target,
        "parts": parts,
        "suspects": suspects,
    }


def localize_table_sum_eq(
    rule: Sequence[Any],
    by_key: dict[tuple[str, str], dict[str, Any]],
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
    tol_default: float = 0.01,
    rel_tol: float = 0.005,
) -> dict[str, Any] | None:
    """Localize one violated ``table_sum_eq`` rule. Pure $0."""
    from .tables.reconcile import _canon_row_key as _crk
    from .tables.reconcile import _parse_col_period_and_qual as _pcp
    try:
        part_rows_raw, tot_row_raw, pkey_raw = list(rule[1]), str(rule[2]), str(rule[3])
    except Exception:
        return None
    try:
        base_tol = float(rule[4]) if len(rule) > 4 else tol_default
    except Exception:
        base_tol = tol_default
    pkey = _pcp(pkey_raw)[0]
    tot_key = _crk(tot_row_raw)[0]
    t_tot = by_key.get((tot_key, pkey))
    part_items = [by_key.get((_crk(str(pr))[0], pkey)) for pr in part_rows_raw]
    if not t_tot or not t_tot.get("grounded") or t_tot.get("value") is None:
        return None
    if any(not pi or not pi.get("grounded") or pi.get("value") is None for pi in part_items):
        return None
    target = _operand_from_table_item(t_tot, doc)
    parts: list[dict[str, Any]] = []
    for pi in part_items:
        op = _operand_from_table_item(pi, doc)  # type: ignore[arg-type]
        if op is None:
            return None
        parts.append(op)
    assert target is not None
    psum = sum(float(p["before_value"]) for p in parts)
    tval = float(target["before_value"])
    tol = max(float(base_tol), float(rel_tol) * max(abs(tval), abs(psum)))
    residual = tval - psum
    if abs(residual) <= tol:
        return None
    suspects = rank_suspects(target, parts, residual, tol, doc, tables_json=tables_json)
    return {
        "op": "table_sum_eq",
        "rule": list(rule),
        "tol": float(tol),
        "residual": float(residual),
        "target": target,
        "parts": parts,
        "suspects": suspects,
    }


def localize_table_prose_eq(
    rule: Sequence[Any],
    table_item: dict[str, Any] | None,
    prose_entry: dict[str, Any] | None,
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
    tol_default: float = 0.01,
    rel_tol: float = 0.005,
    field_name: str = "",
) -> dict[str, Any] | None:
    """Localize one violated ``table_prose_eq``-style rule. Pure $0."""
    if not isinstance(table_item, dict) or not isinstance(prose_entry, dict):
        return None
    target = _operand_from_table_item(table_item, doc)
    part_num = parse_heal_number(prose_entry.get("value"))
    if target is None or part_num is None:
        return None
    pages = _page_by_num(doc)
    pno = prose_entry.get("page_number")
    pg = pages.get(pno) if isinstance(pno, int) else None
    part = {
        "key": field_name or "prose",
        "kind": "prose_field",
        "field_name": field_name or None,
        "page_number": pno if isinstance(pno, int) else None,
        "bbox": _first_box(prose_entry),
        "verbatim": prose_entry.get("verbatim") if isinstance(prose_entry.get("verbatim"), str) else None,
        "before_value": float(part_num),
        "before_literal": str(prose_entry.get("value")),
        "confidence": str(prose_entry.get("confidence") or ""),
        "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
        "scale_multiplier": 1.0,
    }
    try:
        base_tol = float(rule[4]) if len(rule) > 4 else tol_default
    except Exception:
        base_tol = tol_default
    tval = float(target["before_value"])
    tol = max(float(base_tol), float(rel_tol) * max(abs(tval), abs(float(part_num))))
    residual = tval - float(part_num)
    if abs(residual) <= tol:
        return None
    suspects = rank_suspects(target, [part], residual, tol, doc, tables_json=tables_json)
    return {
        "op": str(rule[0]) if rule else "table_prose_eq",
        "rule": list(rule),
        "tol": float(tol),
        "residual": float(residual),
        "target": target,
        "parts": [part],
        "suspects": suspects,
    }


def localize_table_prose_sum_eq(
    rule: Sequence[Any],
    table_item: dict[str, Any] | None,
    prose_entries: Sequence[dict[str, Any] | None],
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
    tol_default: float = 0.01,
    rel_tol: float = 0.005,
    field_names: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Localize one violated ``table_prose_sum_eq`` rule. Pure $0."""
    if not isinstance(table_item, dict):
        return None
    target = _operand_from_table_item(table_item, doc)
    if target is None:
        return None
    pages = _page_by_num(doc)
    parts: list[dict[str, Any]] = []
    for idx, entry in enumerate(prose_entries):
        if not isinstance(entry, dict):
            return None
        num = parse_heal_number(entry.get("value"))
        if num is None:
            return None
        pno = entry.get("page_number")
        pg = pages.get(pno) if isinstance(pno, int) else None
        fname = field_names[idx] if idx < len(field_names) else f"prose_{idx}"
        parts.append({
            "key": fname,
            "kind": "prose_field",
            "field_name": fname,
            "page_number": pno if isinstance(pno, int) else None,
            "bbox": _first_box(entry),
            "verbatim": entry.get("verbatim") if isinstance(entry.get("verbatim"), str) else None,
            "before_value": float(num),
            "before_literal": str(entry.get("value")),
            "confidence": str(entry.get("confidence") or ""),
            "ocr": bool(pg is not None and getattr(pg, "ocr", False)),
            "scale_multiplier": 1.0,
        })
    if not parts:
        return None
    try:
        base_tol = float(rule[4]) if len(rule) > 4 else tol_default
    except Exception:
        base_tol = tol_default
    tval = float(target["before_value"])
    psum = sum(float(p["before_value"]) for p in parts)
    tol = max(float(base_tol), float(rel_tol) * max(abs(tval), abs(psum)))
    residual = tval - psum
    if abs(residual) <= tol:
        return None
    suspects = rank_suspects(target, parts, residual, tol, doc, tables_json=tables_json)
    return {
        "op": "table_prose_sum_eq",
        "rule": list(rule),
        "tol": float(tol),
        "residual": float(residual),
        "target": target,
        "parts": parts,
        "suspects": suspects,
    }


def localize_violations(
    violations: Sequence[dict[str, Any]],
    fields_result: dict[str, dict[str, Any]],
    doc: Document,
    *,
    tables_json: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Localize every healable ``sum_eq`` violation in one fields map. Pure $0."""
    out: list[dict[str, Any]] = []
    for v in violations or ():
        if not isinstance(v, dict) or str(v.get("op") or "") != "sum_eq":
            continue
        loc = localize_sum_eq(v, fields_result, doc, tables_json=tables_json)
        if loc is not None:
            out.append(loc)
    return out


def _call_heal_vlm(
    png: bytes,
    is_banner: bool,
    heal_fn: Callable[..., dict[str, Any]] | None,
    model: str | None,
) -> dict[str, Any]:
    system = _HEAL_SYSTEM
    user = _HEAL_BANNER_USER if is_banner else _HEAL_USER
    hint = _BANNER_SCHEMA_HINT if is_banner else _HEAL_SCHEMA_HINT
    if heal_fn is not None:
        try:
            return dict(heal_fn(system, user, [png], hint))
        except TypeError:
            try:
                return dict(heal_fn(png))  # type: ignore[call-arg]
            except TypeError:
                return dict(heal_fn(system, user, [png]))  # type: ignore[call-arg]
    from .lm import chat_vision as _chat_vision
    return dict(_chat_vision(system, user, [png], hint, model=model, detail="high"))


def parse_heal_reply(reply: dict[str, Any] | None) -> dict[str, Any]:
    """Pull a blind literal transcription out of a vision reply.

    Accepts several small shapes so stub and live models both work. Never
    reads an expected sum: only literal print fields are honored.
    """
    out = {"transcription": None, "has_parentheses": False, "has_minus": False,
           "scale_text": None, "confidence": "medium"}
    if not isinstance(reply, dict):
        return out
    src: dict[str, Any] = reply
    fields = reply.get("fields")
    if isinstance(fields, dict) and fields:
        first = next(iter(fields.values()))
        if isinstance(first, dict):
            src = first
    for key in ("transcription", "literal", "text", "reading", "value", "v"):
        val = src.get(key)
        if isinstance(val, str) and val.strip():
            out["transcription"] = val.strip()
            break
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out["transcription"] = str(val)
            break
    for key in ("has_parentheses", "parentheses", "in_parentheses", "paren"):
        if isinstance(src.get(key), bool):
            out["has_parentheses"] = bool(src[key])
            break
    for key in ("has_minus", "minus", "negative", "leading_minus"):
        if isinstance(src.get(key), bool):
            out["has_minus"] = bool(src[key])
            break
    for key in ("scale_text", "scale", "units", "banner"):
        val = src.get(key)
        if isinstance(val, str) and val.strip():
            out["scale_text"] = val.strip()
            break
    conf = str(src.get("confidence") or out["confidence"]).lower()
    if conf in ("high", "medium", "low"):
        out["confidence"] = conf
    tr = out["transcription"]
    if isinstance(tr, str):
        if tr.startswith("(") and tr.endswith(")"):
            out["has_parentheses"] = True
        if tr.lstrip().startswith("-"):
            out["has_minus"] = True
    return out


def transcription_to_number(parsed: dict[str, Any], *, apply_scale_text: bool = True) -> float | None:
    """Deterministically map a blind transcription to a number.

    No sum knowledge enters here: plain parse plus explicit paren/minus flags.
    """
    tr = parsed.get("transcription")
    if not isinstance(tr, str) or not tr.strip():
        return None
    num = parse_heal_number(tr)
    if num is None:
        core = tr.strip()
        if parsed.get("has_parentheses") and not (core.startswith("(") and core.endswith(")")):
            num = parse_heal_number(f"({core})")
        elif parsed.get("has_minus") and not core.startswith("-"):
            num = parse_heal_number(f"-{core}")
    if num is None:
        return None
    if num > 0 and (parsed.get("has_parentheses") or parsed.get("has_minus")):
        num = -abs(num)
    scale_text = parsed.get("scale_text")
    if apply_scale_text and isinstance(scale_text, str) and scale_text.strip() and abs(num) < 100_000:
        mult = parse_scale_multiplier(scale_text)
        if mult is not None:
            num = num * mult
    return float(num)


def _hypothetical_residual(
    loc: dict[str, Any],
    suspect: dict[str, Any],
    cand_scaled: float,
) -> float | None:
    try:
        residual = float(loc["residual"])
        tol = float(loc["tol"])
    except Exception:
        return None
    _ = tol
    if suspect.get("kind") == "scale_banner":
        return None
    old = float(suspect.get("before_value") or 0.0)
    is_target = bool(suspect.get("is_target"))
    return (residual - old + cand_scaled) if is_target else (residual + old - cand_scaled)


def _banner_hypothetical_residual(
    loc: dict[str, Any],
    suspect: dict[str, Any],
    new_mult: float,
    affected: Sequence[dict[str, Any]],
) -> float | None:
    try:
        residual = float(loc["residual"])
    except Exception:
        return None
    old_mult = float(suspect.get("before_value") or 1.0)
    if abs(old_mult) < 1e-12 or abs(new_mult - old_mult) < 1e-12:
        return None
    delta_target = 0.0
    delta_parts = 0.0
    target = loc.get("target") or {}
    parts = loc.get("parts") or []
    tkey = str(target.get("key") or "")
    aff_keys = {str(a.get("key") or "") for a in affected}
    if tkey and tkey in aff_keys and str(target.get("kind") or "") == "table_item":
        old_scaled = float(target.get("before_value") or 0.0)
        numeric = old_scaled / old_mult if abs(old_mult) > 1e-12 else old_scaled
        delta_target = numeric * new_mult - old_scaled
    for p in parts:
        if str(p.get("kind") or "") != "table_item":
            continue
        if str(p.get("key") or "") in aff_keys:
            old_scaled = float(p.get("before_value") or 0.0)
            numeric = old_scaled / old_mult if abs(old_mult) > 1e-12 else old_scaled
            delta_parts += numeric * new_mult - old_scaled
    return residual + delta_target - delta_parts


def _resolve_crop_bbox(
    suspect: dict[str, Any],
    doc: Document,
    pdf_data: bytes | None,
) -> list[float] | None:
    box = suspect.get("bbox")
    if _valid_bbox(box):
        return [float(v) for v in box]
    verb = suspect.get("verbatim")
    pno = suspect.get("page_number")
    if pdf_data and isinstance(verb, str) and verb.strip() and isinstance(pno, int):
        try:
            from . import highlight as _hl
            boxes = _hl.find_bboxes(pdf_data, pno, verb.strip())
            for cand in boxes or []:
                if _valid_bbox(cand):
                    return [float(v) for v in cand]
        except Exception:
            pass
    if isinstance(pno, int):
        pg = _page_by_num(doc).get(pno)
        blks = getattr(pg, "blocks", ()) if pg is not None else ()
        want = " ".join((str(verb or suspect.get("before_literal") or "")).split()).lower()
        if want and blks:
            for b in blks:
                bt = " ".join(str(getattr(b, "text", "") or "").split()).lower()
                if bt and (want in bt or bt in want) and _valid_bbox(getattr(b, "bbox", None)):
                    return [float(v) for v in b.bbox]
    return None


def _trace_entry(
    suspect: dict[str, Any],
    loc: dict[str, Any],
    *,
    crop_sha256: str | None,
    crop_bbox: list[float] | None,
    after_value: float | None,
    after_literal: str | None,
    new_residual: float | None,
    status: str,
    page_number: int | None,
    dpi: int,
    doc_id: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "field_or_cell": str(suspect.get("key") or ""),
        "kind": str(suspect.get("kind") or ""),
        "before_value": suspect.get("before_value"),
        "before_literal": suspect.get("before_literal"),
        "before_reason": suspect.get("before_reason") or ";".join(suspect.get("reasons") or []),
        "residual": float(loc.get("residual") or 0.0),
        "tol": float(loc.get("tol") or 0.0),
        "rule": list(loc.get("rule") or []),
        "crop_sha256": crop_sha256,
        "crop_bbox": crop_bbox,
        "crop_dpi": int(dpi),
        "page_number": page_number,
        "after_value": after_value,
        "after_literal": after_literal,
        "new_residual": new_residual,
        "status": status,
    }
    if doc_id is not None:
        entry["doc_id"] = doc_id
    return entry


def heal_localizations(
    localizations: Sequence[dict[str, Any]],
    doc: Document,
    *,
    pdf_data: bytes | None,
    heal_fn: Callable[..., dict[str, Any]] | None = None,
    model: str | None = None,
    max_heal_rounds: int = MAX_HEAL_ROUNDS,
    max_heal_crops: int = MAX_HEAL_CROPS,
    dpi: int = HEAL_DPI,
    pad: float = HEAL_PAD,
    apply: Callable[[dict[str, Any], dict[str, Any], float, str], None] | None = None,
    banner_affected: Callable[[dict[str, Any]], Sequence[dict[str, Any]]] | None = None,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Run the surgical crop repair loop over pre-localized violations.

    Blind by design: the vision prompt never carries an expected sum. A
    candidate is accepted only when it strictly removes the residual within
    tolerance. Caps: ``max_heal_rounds`` attempts per violation and
    ``max_heal_crops`` rasterizations in total.
    """
    locs = [loc for loc in (localizations or []) if isinstance(loc, dict)]
    trace: list[dict[str, Any]] = []
    crops_used = 0
    rounds_used = 0
    fixed = [False] * len(locs)
    tried_idx = [0] * len(locs)
    max_rounds = max(0, int(max_heal_rounds))
    max_crops = max(0, int(max_heal_crops))
    if doc.format != "PDF" or not pdf_data:
        return {"repaired": False, "repair_trace": trace, "crops_used": 0,
                "rounds_used": 0, "fixed_count": 0, "total": len(locs),
                "note": "heal needs PDF bytes"}
    for rnd in range(max_rounds):
        if all(fixed) or crops_used >= max_crops or not locs:
            break
        crops_before_round = crops_used
        for li, loc in enumerate(locs):
            if fixed[li] or crops_used >= max_crops:
                continue
            suspects = loc.get("suspects") or []
            if tried_idx[li] >= len(suspects):
                continue
            suspect = suspects[tried_idx[li]]
            tried_idx[li] += 1
            if not isinstance(suspect, dict):
                continue
            pno = suspect.get("page_number")
            if not isinstance(pno, int) or not (1 <= pno <= len(doc.pages)):
                continue
            box = _resolve_crop_bbox(suspect, doc, pdf_data)
            if box is None:
                continue
            try:
                png, crop_bbox, sha = crop_page_region(pdf_data, pno, box, pad=pad, dpi=dpi)
            except Exception:
                trace.append(_trace_entry(
                    suspect, loc, crop_sha256=None, crop_bbox=None,
                    after_value=None, after_literal=None, new_residual=None,
                    status="crop_failed", page_number=pno, dpi=dpi, doc_id=doc_id))
                continue
            if not _is_hex64(sha):
                continue
            crops_used += 1
            is_banner = suspect.get("kind") == "scale_banner"
            try:
                reply = _call_heal_vlm(png, is_banner, heal_fn, model)
            except Exception:
                trace.append(_trace_entry(
                    suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                    after_value=None, after_literal=None, new_residual=None,
                    status="vlm_error", page_number=pno, dpi=dpi, doc_id=doc_id))
                continue
            # Blind guard audit: prompt path never interpolates sums; reply
            # handling below uses only literal print fields.
            parsed = parse_heal_reply(reply)
            tol = float(loc.get("tol") or 0.01)
            old_res = float(loc.get("residual") or 0.0)
            if is_banner:
                scale_src = parsed.get("scale_text") or parsed.get("transcription")
                new_mult = parse_scale_multiplier(scale_src)
                if new_mult is None:
                    trace.append(_trace_entry(
                        suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                        after_value=None, after_literal=parsed.get("transcription"),
                        new_residual=None, status="unreadable",
                        page_number=pno, dpi=dpi, doc_id=doc_id))
                    continue
                aff: Sequence[dict[str, Any]] = ()
                if banner_affected is not None:
                    try:
                        aff = banner_affected(suspect) or ()
                    except Exception:
                        aff = ()
                if not aff:
                    aff = [loc.get("target")] + list(loc.get("parts") or [])
                    aff = [a for a in aff if isinstance(a, dict) and a.get("kind") == "table_item"]
                new_res = _banner_hypothetical_residual(loc, suspect, float(new_mult), aff)
                after_lit = str(scale_src)
                if new_res is not None and abs(new_res) <= tol and abs(new_res) < abs(old_res) - 1e-9:
                    entry = _trace_entry(
                        suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                        after_value=float(new_mult), after_literal=after_lit,
                        new_residual=float(new_res), status="repaired",
                        page_number=pno, dpi=dpi, doc_id=doc_id)
                    if apply is not None:
                        try:
                            apply(loc, suspect, float(new_mult), after_lit)
                        except Exception:
                            entry["status"] = "apply_failed"
                            trace.append(entry)
                            continue
                    loc["residual"] = float(new_res)
                    fixed[li] = True
                    trace.append(entry)
                else:
                    old_mult = float(suspect.get("before_value") or 1.0)
                    status = "confirmed_source_error" if abs(float(new_mult) - old_mult) < 1e-9 else "residual_persists"
                    trace.append(_trace_entry(
                        suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                        after_value=float(new_mult), after_literal=after_lit,
                        new_residual=new_res, status=status,
                        page_number=pno, dpi=dpi, doc_id=doc_id))
                continue
            mult = float(suspect.get("scale_multiplier") or 1.0)
            is_table_scaled = suspect.get("kind") == "table_item" and abs(mult - 1.0) > 1e-9
            cand_num = transcription_to_number(parsed, apply_scale_text=not is_table_scaled)
            after_lit = parsed.get("transcription")
            if cand_num is None:
                trace.append(_trace_entry(
                    suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                    after_value=None, after_literal=after_lit,
                    new_residual=None, status="unreadable",
                    page_number=pno, dpi=dpi, doc_id=doc_id))
                continue
            cand_scaled = cand_num * mult if suspect.get("kind") == "table_item" else cand_num
            new_res = _hypothetical_residual(loc, suspect, float(cand_scaled))
            if new_res is None:
                continue
            old_val = float(suspect.get("before_value") or 0.0)
            if abs(new_res) <= tol and abs(new_res) < abs(old_res) - 1e-9:
                entry = _trace_entry(
                    suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                    after_value=float(cand_scaled), after_literal=after_lit,
                    new_residual=float(new_res), status="repaired",
                    page_number=pno, dpi=dpi, doc_id=doc_id)
                if apply is not None:
                    try:
                        apply(loc, suspect, float(cand_scaled), str(after_lit or cand_num))
                    except Exception:
                        entry["status"] = "apply_failed"
                        trace.append(entry)
                        continue
                loc["residual"] = float(new_res)
                if suspect.get("is_target"):
                    try:
                        loc["target"]["before_value"] = float(cand_scaled)
                        loc["target"]["before_literal"] = str(after_lit or cand_num)
                    except Exception:
                        pass
                else:
                    try:
                        pi = suspect.get("part_index")
                        if isinstance(pi, int) and 0 <= pi < len(loc.get("parts") or []):
                            loc["parts"][pi]["before_value"] = float(cand_scaled)
                            loc["parts"][pi]["before_literal"] = str(after_lit or cand_num)
                    except Exception:
                        pass
                try:
                    suspect["before_value"] = float(cand_scaled)
                    suspect["before_literal"] = str(after_lit or cand_num)
                except Exception:
                    pass
                fixed[li] = True
                trace.append(entry)
            else:
                status = "confirmed_source_error" if abs(float(cand_scaled) - old_val) <= tol else "residual_persists"
                trace.append(_trace_entry(
                    suspect, loc, crop_sha256=sha, crop_bbox=list(crop_bbox),
                    after_value=float(cand_scaled), after_literal=after_lit,
                    new_residual=float(new_res), status=status,
                    page_number=pno, dpi=dpi, doc_id=doc_id))
        if crops_used > crops_before_round:
            rounds_used += 1
    repaired = bool(locs) and all(fixed)
    return {"repaired": repaired, "repair_trace": trace, "crops_used": crops_used,
            "rounds_used": rounds_used, "fixed_count": sum(1 for f in fixed if f),
            "total": len(locs)}


def heal_field_result(
    fields_result: dict[str, dict[str, Any]],
    violations: Sequence[dict[str, Any]],
    doc: Document,
    *,
    pdf_data: bytes | None,
    heal_fn: Callable[..., dict[str, Any]] | None = None,
    model: str | None = None,
    max_heal_rounds: int = MAX_HEAL_ROUNDS,
    max_heal_crops: int = MAX_HEAL_CROPS,
    dpi: int = HEAL_DPI,
    pad: float = HEAL_PAD,
    tables_json: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Heal violated ``sum_eq`` field invariants via surgical re-crops.

    Mutates ``fields_result`` only on strict residual removal. Returns the
    loop summary plus ``repair_trace``.
    """
    from .tables.hierarchy import tables_to_json as _tjs
    tjs = list(tables_json) if tables_json is not None else None
    if tjs is None and doc.format == "PDF":
        try:
            tjs = _tjs(doc)
        except Exception:
            tjs = []
    locs = localize_violations(violations, fields_result, doc, tables_json=tjs)

    def _apply(loc: dict[str, Any], suspect: dict[str, Any], cand_scaled: float, lit: str) -> None:
        kind = str(suspect.get("kind") or "")
        if kind in ("field", "prose_field"):
            fname = str(suspect.get("field_name") or suspect.get("key") or "")
            rec = fields_result.get(fname)
            if not isinstance(rec, dict):
                raise KeyError(fname)
            rec["value"] = lit
            rec["verbatim"] = None
            rec["verbatim_caption"] = ""
            rec["grounded"] = True
            rec["source"] = "vlm-crop"
            rec["confidence"] = "high"
            rec["healed"] = True
            rec["heal_literal"] = lit
            rec["before_value"] = suspect.get("before_value")
            if isinstance(suspect.get("page_number"), int):
                rec["page_number"] = suspect["page_number"]
        elif kind == "table_row_cell":
            fname = str(suspect.get("field_name") or "")
            rec = fields_result.get(fname)
            if not isinstance(rec, dict) or not isinstance(rec.get("value"), list):
                raise KeyError(fname)
            ri = suspect.get("row_idx")
            ck = suspect.get("col_key")
            if not isinstance(ri, int) or not isinstance(ck, str):
                raise KeyError(fname)
            row = rec["value"][ri]
            if not isinstance(row, dict):
                raise KeyError(fname)
            row[ck] = lit
            row[f"{ck}__healed"] = True
            row[f"{ck}__heal_literal"] = lit
            row[f"{ck}__before_value"] = suspect.get("before_value")
            rec["healed"] = True
        else:
            raise KeyError(f"unsupported heal kind {kind!r}")

    # Crop metadata is attached to the healed record after the loop, keyed by
    # field_or_cell, so proof bundles bind value to crop SHA.
    per_key_crop: dict[str, dict[str, Any]] = {}

    def _apply_wrap(loc: dict[str, Any], suspect: dict[str, Any], cand: float, lit: str) -> None:
        _apply(loc, suspect, cand, lit)

    summary = heal_localizations(
        locs, doc, pdf_data=pdf_data, heal_fn=heal_fn, model=model,
        max_heal_rounds=max_heal_rounds, max_heal_crops=max_heal_crops,
        dpi=dpi, pad=pad, apply=_apply_wrap,
    )
    for entry in summary.get("repair_trace") or []:
        if not isinstance(entry, dict) or entry.get("status") != "repaired":
            continue
        key = str(entry.get("field_or_cell") or "")
        per_key_crop[key] = entry
        if "[" in key and "]." in key:
            try:
                fname = key.split("[", 1)[0]
                rest = key.split("[", 1)[1]
                ri = int(rest.split("]", 1)[0])
                ck = rest.split("].", 1)[1]
                rec = fields_result.get(fname)
                if isinstance(rec, dict) and isinstance(rec.get("value"), list):
                    row = rec["value"][ri]
                    if isinstance(row, dict):
                        row[f"{ck}__crop_sha256"] = entry.get("crop_sha256")
                        row[f"{ck}__crop_bbox"] = entry.get("crop_bbox")
                        row[f"{ck}__crop_dpi"] = entry.get("crop_dpi")
            except Exception:
                pass
        else:
            rec = fields_result.get(key)
            if isinstance(rec, dict):
                rec["crop_sha256"] = entry.get("crop_sha256")
                rec["crop_bbox"] = entry.get("crop_bbox")
                rec["crop_dpi"] = entry.get("crop_dpi")
                if _valid_bbox(entry.get("crop_bbox")):
                    rec["bbox"] = [list(entry["crop_bbox"])]
    summary["healed_records"] = sorted(per_key_crop.keys())
    return summary


def heal_table_prose_result(
    recon: dict[str, Any],
    docs_by_id: dict[str, Document],
    rules: Sequence[Sequence[Any]],
    *,
    pdf_data_by_doc: dict[str, bytes] | None = None,
    heal_fn: Callable[..., dict[str, Any]] | None = None,
    model: str | None = None,
    max_heal_rounds: int = MAX_HEAL_ROUNDS,
    max_heal_crops: int = MAX_HEAL_CROPS,
    dpi: int = HEAL_DPI,
    pad: float = HEAL_PAD,
    tol_default: float = 0.01,
    rel_tol: float = 0.005,
) -> dict[str, Any]:
    """Heal violated table/prose arithmetic inside a reconciliation payload.

    Mutates ``recon`` (items plus prose map) only on strict residual removal
    and refreshes its checks/violations/decision view. Returns loop summary.
    """
    from .tables.hierarchy import tables_to_json as _tjs
    pdf_map = dict(pdf_data_by_doc or {})
    tables_block = recon.get("tables") if isinstance(recon, dict) else None
    by_key_raw = tables_block.get("by_key") if isinstance(tables_block, dict) else None
    by_key: dict[tuple[str, str], dict[str, Any]] = by_key_raw if isinstance(by_key_raw, dict) else {}
    prose_map = recon.get("prose") if isinstance(recon, dict) else None
    if not isinstance(prose_map, dict):
        prose_map = {}
        if isinstance(recon, dict):
            recon["prose"] = prose_map
    tjs_by_doc: dict[str, list[dict[str, Any]]] = {}
    for did, doc in (docs_by_id or {}).items():
        try:
            tjs_by_doc[did] = _tjs(doc)
        except Exception:
            tjs_by_doc[did] = []

    jobs: list[dict[str, Any]] = []
    for rule in rules or ():
        if not isinstance(rule, (list, tuple)) or not rule:
            continue
        op = str(rule[0])
        if op == "table_sum_eq":
            from .tables.reconcile import _canon_row_key as _crk
            from .tables.reconcile import _parse_col_period_and_qual as _pcp
            try:
                pkey = _pcp(str(rule[3]))[0]
                tot_key = _crk(str(rule[2]))[0]
            except Exception:
                continue
            tot_item = by_key.get((tot_key, pkey))
            doc_id = str(tot_item.get("doc_id")) if isinstance(tot_item, dict) else None
            doc = docs_by_id.get(doc_id or "")
            if doc is None and len(docs_by_id) == 1:
                doc_id, doc = next(iter(docs_by_id.items()))
            if doc is None:
                continue
            loc = localize_table_sum_eq(
                rule, by_key, doc, tables_json=tjs_by_doc.get(doc_id or ""),
                tol_default=tol_default, rel_tol=rel_tol)
            if loc is not None:
                jobs.append({"loc": loc, "doc": doc, "doc_id": doc_id})
        elif op in ("table_prose_eq", "table_prose_le", "table_prose_ge"):
            if op != "table_prose_eq":
                continue
            from .tables.reconcile import _canon_row_key as _crk2
            from .tables.reconcile import _parse_col_period_and_qual as _pcp2
            try:
                rkey = _crk2(str(rule[1]))[0]
                pkey = _pcp2(str(rule[2]))[0]
                fname = str(rule[3])
            except Exception:
                continue
            t_item = by_key.get((rkey, pkey))
            p_entry = prose_map.get(fname)
            doc_id = str(t_item.get("doc_id")) if isinstance(t_item, dict) else None
            doc = docs_by_id.get(doc_id or "")
            if doc is None and len(docs_by_id) == 1:
                doc_id, doc = next(iter(docs_by_id.items()))
            if doc is None:
                continue
            loc = localize_table_prose_eq(
                rule, t_item, p_entry if isinstance(p_entry, dict) else None,
                doc, tables_json=tjs_by_doc.get(doc_id or ""),
                tol_default=tol_default, rel_tol=rel_tol, field_name=fname)
            if loc is not None:
                jobs.append({"loc": loc, "doc": doc, "doc_id": doc_id})
        elif op == "table_prose_sum_eq":
            from .tables.reconcile import _canon_row_key as _crk3
            from .tables.reconcile import _parse_col_period_and_qual as _pcp3
            try:
                rkey = _crk3(str(rule[1]))[0]
                pkey = _pcp3(str(rule[2]))[0]
                fnames = [str(x) for x in rule[3]]
            except Exception:
                continue
            t_item = by_key.get((rkey, pkey))
            entries = [prose_map.get(fn) for fn in fnames]
            doc_id = str(t_item.get("doc_id")) if isinstance(t_item, dict) else None
            doc = docs_by_id.get(doc_id or "")
            if doc is None and len(docs_by_id) == 1:
                doc_id, doc = next(iter(docs_by_id.items()))
            if doc is None:
                continue
            loc = localize_table_prose_sum_eq(
                rule, t_item, entries, doc,
                tables_json=tjs_by_doc.get(doc_id or ""),
                tol_default=tol_default, rel_tol=rel_tol, field_names=fnames)
            if loc is not None:
                jobs.append({"loc": loc, "doc": doc, "doc_id": doc_id})

    full_trace: list[dict[str, Any]] = []
    crops_used = 0
    rounds_used = 0
    fixed_total = 0
    remaining_crops = max(0, int(max_heal_crops))

    for job in jobs:
        if remaining_crops <= 0:
            break
        loc = job["loc"]
        doc = job["doc"]
        did = job.get("doc_id")
        pdf_data = pdf_map.get(did or "") if did else None
        if pdf_data is None and len(pdf_map) == 1:
            pdf_data = next(iter(pdf_map.values()))

        def _apply_table(loc_in: dict[str, Any], suspect: dict[str, Any], cand: float, lit: str) -> None:
            kind = str(suspect.get("kind") or "")
            if kind == "table_item":
                rk = str(suspect.get("row_key") or "")
                pk = str(suspect.get("period_key") or "")
                item = by_key.get((rk, pk))
                if not isinstance(item, dict):
                    raise KeyError(f"{rk}|{pk}")
                if "orig_value" not in item:
                    item["orig_value"] = item.get("value")
                    item["orig_verbatim"] = item.get("verbatim")
                    item["orig_raw_value"] = item.get("raw_value")
                item["value"] = float(cand)
                item["raw_value"] = lit
                item["verbatim"] = lit
                item["healed"] = True
                item["heal_literal"] = lit
                item["before_value"] = suspect.get("before_value")
            elif kind == "prose_field":
                fname = str(suspect.get("field_name") or suspect.get("key") or "")
                rec = prose_map.get(fname)
                if not isinstance(rec, dict):
                    raise KeyError(fname)
                rec["value"] = lit
                rec["verbatim"] = None
                rec["verbatim_caption"] = ""
                rec["grounded"] = True
                rec["source"] = "vlm-crop"
                rec["confidence"] = "high"
                rec["healed"] = True
                rec["heal_literal"] = lit
                rec["before_value"] = suspect.get("before_value")
                if isinstance(suspect.get("page_number"), int):
                    rec["page_number"] = suspect["page_number"]
            elif kind == "scale_banner":
                ti = suspect.get("table_idx")
                old_mult = float(suspect.get("before_value") or 1.0)
                for item in by_key.values():
                    if not isinstance(item, dict):
                        continue
                    try:
                        cur = float(item.get("scale_multiplier") or 1.0)
                    except Exception:
                        continue
                    if abs(cur - old_mult) > 1e-9:
                        continue
                    if did is not None and str(item.get("doc_id") or "") != str(did):
                        continue
                    try:
                        old_scaled = float(item.get("value") or 0.0)
                    except Exception:
                        continue
                    numeric = old_scaled / old_mult if abs(old_mult) > 1e-12 else old_scaled
                    if "orig_value" not in item:
                        item["orig_value"] = item.get("value")
                        item["orig_scale_multiplier"] = cur
                    item["scale_multiplier"] = float(cand)
                    item["value"] = float(numeric * float(cand))
                    item["healed"] = True
                    item["heal_banner"] = lit
                try:
                    tjs = tjs_by_doc.get(did or "")
                    if isinstance(tjs, list) and isinstance(ti, int) and 0 <= ti < len(tjs):
                        su = tjs[ti].get("scale_unit")
                        if isinstance(su, dict):
                            su["multiplier"] = float(cand)
                            su["raw"] = lit
                except Exception:
                    pass
            else:
                raise KeyError(f"unsupported heal kind {kind!r}")

        def _affected_banner(suspect: dict[str, Any]) -> Sequence[dict[str, Any]]:
            old_mult = float(suspect.get("before_value") or 1.0)
            aff: list[dict[str, Any]] = []
            for cand in [loc_in_target(loc)] + list(loc.get("parts") or []):
                if not isinstance(cand, dict) or cand.get("kind") != "table_item":
                    continue
                try:
                    cur = float(cand.get("scale_multiplier") or 1.0)
                except Exception:
                    continue
                if abs(cur - old_mult) < 1e-9:
                    aff.append(cand)
            return aff

        def loc_in_target(loc_in: dict[str, Any]) -> dict[str, Any]:
            return loc_in.get("target") if isinstance(loc_in.get("target"), dict) else {}

        summary = heal_localizations(
            [loc], doc, pdf_data=pdf_data, heal_fn=heal_fn, model=model,
            max_heal_rounds=max_heal_rounds, max_heal_crops=remaining_crops,
            dpi=dpi, pad=pad, apply=_apply_table,
            banner_affected=_affected_banner, doc_id=did,
        )
        full_trace.extend(summary.get("repair_trace") or [])
        crops_used += int(summary.get("crops_used") or 0)
        rounds_used = max(rounds_used, int(summary.get("rounds_used") or 0))
        fixed_total += int(summary.get("fixed_count") or 0)
        remaining_crops = max(0, int(max_heal_crops) - crops_used)
        for entry in summary.get("repair_trace") or []:
            if not isinstance(entry, dict) or entry.get("status") != "repaired":
                continue
            key = str(entry.get("field_or_cell") or "")
            kind = str(entry.get("kind") or "")
            if kind == "table_item" and "|" in key:
                rk, pk = key.split("|", 1)
                item = by_key.get((rk, pk))
                if isinstance(item, dict):
                    item["crop_sha256"] = entry.get("crop_sha256")
                    item["crop_bbox"] = entry.get("crop_bbox")
                    item["crop_dpi"] = entry.get("crop_dpi")
                    if isinstance(entry.get("page_number"), int):
                        item["page_number"] = entry["page_number"]
            elif kind == "prose_field":
                rec = prose_map.get(key)
                if isinstance(rec, dict):
                    rec["crop_sha256"] = entry.get("crop_sha256")
                    rec["crop_bbox"] = entry.get("crop_bbox")
                    rec["crop_dpi"] = entry.get("crop_dpi")
                    if _valid_bbox(entry.get("crop_bbox")):
                        rec["bbox"] = [list(entry["crop_bbox"])]
            elif kind == "scale_banner":
                pass

    repaired = bool(jobs) and fixed_total == len(jobs)
    if isinstance(recon, dict):
        _refresh_table_prose_view(recon, rules, tol_default=tol_default, rel_tol=rel_tol)
        recon["repair_trace"] = full_trace
        recon["healed"] = bool(repaired)
        recon["heal_crops_used"] = crops_used
        recon["heal_rounds_used"] = rounds_used
        tbl = recon.get("tables")
        if isinstance(tbl, dict):
            tbl["repair_trace"] = full_trace
            tbl["healed"] = bool(repaired)
    return {"repaired": repaired, "repair_trace": full_trace, "crops_used": crops_used,
            "rounds_used": rounds_used, "fixed_count": fixed_total, "total": len(jobs)}


def _refresh_table_prose_view(
    recon: dict[str, Any],
    rules: Sequence[Sequence[Any]],
    *,
    tol_default: float = 0.01,
    rel_tol: float = 0.005,
) -> None:
    tables_block = recon.get("tables") if isinstance(recon.get("tables"), dict) else {}
    by_key = tables_block.get("by_key") if isinstance(tables_block.get("by_key"), dict) else {}
    prose_map = recon.get("prose") if isinstance(recon.get("prose"), dict) else {}
    checks: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    def _item_ok(item: Any) -> float | None:
        if not isinstance(item, dict) or not item.get("grounded") or item.get("value") is None:
            return None
        if "decision" in item and item.get("decision") != "VERIFIED":
            return None
        try:
            return float(item["value"])
        except Exception:
            return None

    for rule in rules or ():
        if not isinstance(rule, (list, tuple)) or not rule:
            continue
        op = str(rule[0])
        try:
            if op in ("table_prose_eq", "table_prose_le", "table_prose_ge"):
                from .tables.reconcile import _canon_row_key as _crk
                from .tables.reconcile import _parse_col_period_and_qual as _pcp
                rkey = _crk(str(rule[1]))[0]
                pkey = _pcp(str(rule[2]))[0]
                fname = str(rule[3])
                base = float(rule[4]) if len(rule) > 4 else tol_default
                t_item = by_key.get((rkey, pkey))
                p_entry = prose_map.get(fname)
                t_val = _item_ok(t_item)
                p_val = parse_heal_number(p_entry.get("value")) if isinstance(p_entry, dict) else None
                if t_val is None or p_val is None:
                    rec = {"rule": list(rule), "ok": False, "reason": "missing_or_unverified_operand"}
                    checks.append(rec)
                    violations.append(rec)
                    continue
                lim = max(float(base), float(rel_tol) * max(abs(t_val), abs(p_val)))
                if op == "table_prose_eq":
                    passed = abs(t_val - p_val) <= lim
                elif op == "table_prose_le":
                    passed = t_val <= p_val + lim
                else:
                    passed = t_val >= p_val - lim
                rec = {"rule": list(rule), "ok": passed, "table_value": t_val, "prose_value": p_val}
                checks.append(rec)
                if not passed:
                    violations.append(rec)
            elif op == "table_prose_sum_eq":
                from .tables.reconcile import _canon_row_key as _crk2
                from .tables.reconcile import _parse_col_period_and_qual as _pcp2
                rkey = _crk2(str(rule[1]))[0]
                pkey = _pcp2(str(rule[2]))[0]
                fnames = [str(x) for x in rule[3]]
                base = float(rule[4]) if len(rule) > 4 else tol_default
                t_item = by_key.get((rkey, pkey))
                t_val = _item_ok(t_item)
                p_vals = [parse_heal_number((prose_map.get(fn) or {}).get("value")) if isinstance(prose_map.get(fn), dict) else None for fn in fnames]
                if t_val is None or any(v is None for v in p_vals):
                    rec = {"rule": list(rule), "ok": False, "reason": "missing_or_unverified_operand"}
                    checks.append(rec)
                    violations.append(rec)
                    continue
                psum = sum(float(v) for v in p_vals if v is not None)
                lim = max(float(base), float(rel_tol) * max(abs(t_val), abs(psum)))
                passed = abs(t_val - psum) <= lim
                rec = {"rule": list(rule), "ok": passed, "table_value": t_val, "prose_sum": psum}
                checks.append(rec)
                if not passed:
                    violations.append(rec)
            elif op == "table_sum_eq":
                from .tables.reconcile import _canon_row_key as _crk3
                from .tables.reconcile import _parse_col_period_and_qual as _pcp3
                part_rows = [str(x) for x in rule[1]]
                tot_row = str(rule[2])
                pkey = _pcp3(str(rule[3]))[0]
                base = float(rule[4]) if len(rule) > 4 else tol_default
                tot_item = by_key.get((_crk3(tot_row)[0], pkey))
                part_items = [by_key.get((_crk3(pr)[0], pkey)) for pr in part_rows]
                t_val = _item_ok(tot_item)
                p_vals2 = [_item_ok(pi) for pi in part_items]
                if t_val is None or any(v is None for v in p_vals2):
                    rec = {"rule": list(rule), "ok": False, "reason": "missing_or_unverified_operand"}
                    checks.append(rec)
                    violations.append(rec)
                    continue
                psum = sum(float(v) for v in p_vals2 if v is not None)
                lim = max(float(base), float(rel_tol) * max(abs(t_val), abs(psum)))
                passed = abs(psum - t_val) <= lim
                rec = {"rule": list(rule), "ok": passed, "parts_sum": psum, "total_value": t_val}
                checks.append(rec)
                if not passed:
                    violations.append(rec)
            else:
                rec = {"rule": list(rule), "ok": False, "reason": f"unsupported_op:{op}"}
                checks.append(rec)
                violations.append(rec)
        except Exception:
            rec = {"rule": list(rule), "ok": False, "reason": "rule_eval_error"}
            checks.append(rec)
            violations.append(rec)
    recon["checks"] = checks
    recon["violations"] = violations
    tbl_dec = tables_block.get("decision") if isinstance(tables_block, dict) else "VERIFIED"
    recon["decision"] = "VERIFIED" if (tbl_dec == "VERIFIED" and not violations) else "NEEDS_REVIEW"


def maybe_heal_result(
    result: dict[str, Any],
    doc: Document,
    invariants: Sequence[Any],
    *,
    fields: Sequence[dict[str, Any]] | None = None,
    pdf_data: bytes | None = None,
    heal: bool = False,
    heal_fn: Callable[..., dict[str, Any]] | None = None,
    heal_model: str | None = None,
    model: str | None = None,
    max_heal_rounds: int = MAX_HEAL_ROUNDS,
    max_heal_crops: int = MAX_HEAL_CROPS,
    max_cost_usd: float | None = None,
    ledger: Any = None,
) -> dict[str, Any]:
    """Opt-in healing pass over a single-doc query result. Mutates ``result``.

    Runs only when ``heal`` is True, PDF bytes are present, and at least one
    healable violation exists. Keyless with no stub is a no-op at $0.
    """
    summary: dict[str, Any] = {"repaired": False, "repair_trace": [], "crops_used": 0,
                               "rounds_used": 0, "fixed_count": 0, "total": 0}
    if not heal or not isinstance(result, dict):
        return summary
    if doc.format != "PDF" or not pdf_data:
        return summary
    if max_cost_usd is not None and ledger is not None:
        try:
            if float(getattr(ledger, "cost_usd", 0.0) or 0.0) >= float(max_cost_usd):
                return summary
        except Exception:
            pass
    if heal_fn is None:
        try:
            from .lm import has_key as _has_key
            if not _has_key():
                return summary
        except Exception:
            return summary
    fields_result = result.get("fields")
    if not isinstance(fields_result, dict):
        return summary
    from .verify.invariants import check_invariants as _check
    violations = _check(fields_result, invariants or ())
    healable = [v for v in violations if isinstance(v, dict) and str(v.get("op") or "") == "sum_eq"]
    if not healable:
        return summary
    if max_cost_usd is not None and ledger is not None:
        from . import costs as _costs
        with _costs.track_costs() as tracker:
            summary = heal_field_result(
                fields_result, healable, doc, pdf_data=pdf_data, heal_fn=heal_fn,
                model=heal_model or model, max_heal_rounds=max_heal_rounds,
                max_heal_crops=max_heal_crops)
        try:
            snap = tracker.snapshot()
            ledger.cost_usd = round(float(getattr(ledger, "cost_usd", 0.0) or 0.0) + float(snap.get("cost_usd", 0.0)), 6)
            if float(getattr(ledger, "cost_usd", 0.0) or 0.0) >= float(max_cost_usd) and not summary.get("repaired"):
                ledger.budget_exceeded = True
        except Exception:
            pass
    else:
        summary = heal_field_result(
            fields_result, healable, doc, pdf_data=pdf_data, heal_fn=heal_fn,
            model=heal_model or model, max_heal_rounds=max_heal_rounds,
            max_heal_crops=max_heal_crops)
    meta = result.setdefault("meta", {})
    if isinstance(meta, dict):
        meta["repair_trace"] = list(summary.get("repair_trace") or [])
        meta["healed"] = bool(summary.get("repaired"))
        meta["heal_crops_used"] = int(summary.get("crops_used") or 0)
        meta["heal_rounds_used"] = int(summary.get("rounds_used") or 0)
        if summary.get("repaired"):
            for rec in fields_result.values():
                if isinstance(rec, dict):
                    rec.pop("invariant_violations", None)
            try:
                from .verify.gate import verify_result as _vr
                _vr(result, doc, fields, invariants=invariants or (), reconcile=False)
                meta2 = result.get("meta")
                if isinstance(meta2, dict):
                    meta2["repair_trace"] = list(summary.get("repair_trace") or [])
                    meta2["healed"] = True
                    meta2["heal_crops_used"] = int(summary.get("crops_used") or 0)
                    meta2["heal_rounds_used"] = int(summary.get("rounds_used") or 0)
            except Exception:
                pass
    return summary


def verify_repair_trace(
    trace: Sequence[dict[str, Any]],
    fields: dict[str, dict[str, Any]],
    doc: Document,
    *,
    pdf_data: bytes | None = None,
    table_items: Sequence[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Offline $0 replay of a repair trace with tamper checks.

    Validates crop SHA binding (when PDF bytes are given), literal-to-value
    mapping, strict residual removal, and value binding to healed records.
    """
    errors: list[str] = []
    if trace is None:
        return True, errors
    if not isinstance(trace, list):
        return False, ["repair_trace must be a list"]
    pages = {p.number: p for p in doc.pages}
    by_cell: dict[str, dict[str, Any]] = {}
    if table_items:
        for it in table_items:
            if isinstance(it, dict) and it.get("row_key") and it.get("period_key"):
                by_cell[f"{it['row_key']}|{it['period_key']}"] = it
    for idx, entry in enumerate(trace):
        tag = f"repair_trace[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{tag}: invalid entry")
            continue
        for req in ("field_or_cell", "before_value", "before_reason", "residual",
                    "crop_sha256", "crop_bbox", "after_value", "status"):
            if entry.get(req) is None and req not in ("after_value",):
                if req == "crop_sha256" and entry.get("status") in ("crop_failed",):
                    continue
                if req in ("crop_bbox",) and entry.get("status") in ("crop_failed",):
                    continue
                errors.append(f"{tag}: missing {req}")
        key = str(entry.get("field_or_cell") or "")
        status = str(entry.get("status") or "")
        sha = entry.get("crop_sha256")
        cbox = entry.get("crop_bbox")
        pno = entry.get("page_number")
        if status not in ("repaired", "confirmed_source_error", "residual_persists",
                          "unreadable", "vlm_error", "crop_failed", "apply_failed",
                          "budget_exceeded", "no_change"):
            errors.append(f"{tag}: invalid status {status!r}")
        if status in ("repaired", "confirmed_source_error", "residual_persists", "unreadable", "vlm_error"):
            if not _is_hex64(sha):
                errors.append(f"{tag}: invalid crop_sha256")
            if not _valid_bbox(cbox):
                errors.append(f"{tag}: invalid crop_bbox")
            if not (isinstance(pno, int) and pno in pages):
                errors.append(f"{tag}: invalid page_number")
            elif pdf_data is not None and doc.format == "PDF" and _is_hex64(sha) and _valid_bbox(cbox):
                try:
                    from .ingest.images import crop_bytes_sha256 as _sha_fn
                    dpi = int(entry.get("crop_dpi") or HEAL_DPI)
                    actual = _sha_fn(pdf_data, pno, cbox, dpi=dpi)
                    if actual != sha:
                        errors.append(f"{tag}: crop_sha256 mismatch")
                except Exception as e:
                    errors.append(f"{tag}: crop replay failed ({e})")
        if status == "repaired":
            try:
                before = float(entry["before_value"]) if entry.get("before_value") is not None else None
                after = float(entry["after_value"]) if entry.get("after_value") is not None else None
                res = float(entry.get("residual") or 0.0)
                new_res = entry.get("new_residual")
                new_res_f = float(new_res) if new_res is not None else None
                tol = float(entry.get("tol") or 0.01)
            except Exception:
                errors.append(f"{tag}: invalid numeric trace values")
                continue
            kind = str(entry.get("kind") or "")
            lit = entry.get("after_literal")
            if not isinstance(lit, str) or not lit.strip():
                errors.append(f"{tag}: missing after_literal")
            if new_res_f is None:
                errors.append(f"{tag}: missing new_residual")
            if kind == "scale_banner":
                if isinstance(lit, str) and lit.strip():
                    expect = parse_scale_multiplier(lit)
                    if expect is None:
                        errors.append(f"{tag}: scale_banner after_literal unparsable")
                    elif after is not None and abs(float(expect) - float(after)) > max(tol, 1e-6):
                        errors.append(f"{tag}: after_value diverges from scale_banner after_literal")
            else:
                if isinstance(lit, str) and lit.strip():
                    expect = parse_heal_number(lit)
                    if expect is None:
                        errors.append(f"{tag}: after_literal unparsable")
                    elif after is not None:
                        mult = 1.0
                        if kind == "table_item" and "|" in key and key in by_cell:
                            try:
                                mult = float(by_cell[key].get("scale_multiplier") or 1.0)
                            except Exception:
                                mult = 1.0
                        if abs(float(expect) * float(mult) - float(after)) > max(tol, 1e-6):
                            errors.append(f"{tag}: after_value diverges from after_literal")
            if before is not None and after is not None and abs(after - before) < 1e-12:
                errors.append(f"{tag}: repaired claim without value change")
            if abs(res) <= tol:
                errors.append(f"{tag}: before residual already within tolerance")
            if new_res_f is not None:
                if abs(new_res_f) > tol:
                    errors.append(f"{tag}: new residual still outside tolerance")
                if abs(new_res_f) >= abs(res) - 1e-9:
                    errors.append(f"{tag}: residual not strictly reduced")
            bound_ok = False
            if kind == "scale_banner":
                if not table_items:
                    errors.append(f"{tag}: scale_banner repair not bound to any healed table item")
                else:
                    matched_items = [
                        it for it in table_items
                        if isinstance(it, dict) and it.get("healed")
                        and after is not None
                        and abs(float(it.get("scale_multiplier") or 1.0) - float(after)) <= 1e-6
                    ]
                    if matched_items:
                        bound_ok = True
                    else:
                        errors.append(f"{tag}: scale_banner repair not bound to any healed table item")
            elif "[" in key and "]." in key:
                try:
                    fname = key.split("[", 1)[0]
                    rest = key.split("[", 1)[1]
                    ri = int(rest.split("]", 1)[0])
                    ck = rest.split("].", 1)[1]
                    rec = fields.get(fname)
                    if isinstance(rec, dict) and isinstance(rec.get("value"), list):
                        row = rec["value"][ri]
                        if isinstance(row, dict):
                            rv = parse_heal_number(row.get(ck))
                            if rv is not None and after is not None and abs(float(rv) - float(after)) <= max(tol, 1e-6):
                                bound_ok = True
                            if str(row.get(f"{ck}__crop_sha256") or "") != str(sha or ""):
                                errors.append(f"{tag}: table cell crop binding mismatch")
                except Exception:
                    pass
                if not bound_ok:
                    errors.append(f"{tag}: healed table cell value mismatch")
            elif "|" in key and key in by_cell:
                try:
                    iv = float(by_cell[key].get("value"))
                    if after is not None and abs(iv - float(after)) <= max(tol, 1e-6):
                        bound_ok = True
                    it = by_cell[key]
                    if str(it.get("crop_sha256") or "") != str(sha or ""):
                        errors.append(f"{tag}: table item crop binding mismatch")
                except Exception:
                    errors.append(f"{tag}: healed table item value mismatch")
                if not bound_ok and not any(tag in e for e in errors):
                    errors.append(f"{tag}: healed table item value mismatch")
            elif key in fields and isinstance(fields.get(key), dict):
                rec = fields[key]
                try:
                    rv = parse_heal_number(rec.get("value"))
                    if rv is not None and after is not None and abs(float(rv) - float(after)) <= max(tol, 1e-6):
                        bound_ok = True
                except Exception:
                    pass
                if str(rec.get("crop_sha256") or "") != str(sha or ""):
                    errors.append(f"{tag}: field crop binding mismatch")
                if not bound_ok:
                    errors.append(f"{tag}: healed field value mismatch")
            else:
                errors.append(f"{tag}: healed target {key!r} not found")
        elif status == "confirmed_source_error":
            try:
                before = float(entry["before_value"]) if entry.get("before_value") is not None else None
                after = float(entry["after_value"]) if entry.get("after_value") is not None else None
                tol = float(entry.get("tol") or 0.01)
                if before is not None and after is not None and abs(after - before) > max(tol, 1e-6):
                    errors.append(f"{tag}: confirmed error must re-read the same figure")
            except Exception:
                pass
    return len(errors) == 0, errors


# Backwards-tolerant aliases for varied call sites.
localize_residual = localize_sum_eq
localize_violation = localize_sum_eq
heal_invariants = heal_field_result
heal_result = heal_field_result
heal_tables = heal_table_prose_result
maybe_run_heal = maybe_heal_result
