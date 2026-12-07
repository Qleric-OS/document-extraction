"""Context span indexing and pointer resolution for compact LLM extraction.

Domain-free, stdlib-only. Indexes retrieved context blocks into atomic [S#]
and [T#] spans and resolves model-returned span IDs back to exact unmodified
source substrings so downstream grounding checks remain exact.
"""
from __future__ import annotations

import re as _re

_BLOCK_SEP = "\n\n---\n\n"
_HDR_RE = _re.compile(r"^(\[(?:Page\s+\d+[^\]\n]*)\])\s*(.*)$", _re.DOTALL)
_SENT_SPLIT_RE = _re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"“])")
_CLAUSE_SPLIT_RE = _re.compile(r"(?<=;)\s+|(?=\([ivxIVX]{1,4}\)\s|\([a-z0-9]\)\s)")
_DIGIT_RUNS_RE = _re.compile(r"\d+")
_NUM_WORD_RE = _re.compile(
    r"(?i)\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b"
)


def _merge_short(parts: list[str], min_len: int = 12) -> list[str]:
    """Merge tiny fragments with neighbors without dropping characters."""
    out: list[str] = []
    carry = ""
    for p in parts:
        s = p.strip()
        if not s:
            continue
        cur = f"{carry} {s}".strip() if carry else s
        carry = ""
        if len(cur) < min_len:
            if out:
                out[-1] = f"{out[-1]} {cur}".strip()
            else:
                carry = cur
        else:
            out.append(cur)
    if carry:
        if out:
            out[-1] = f"{out[-1]} {carry}".strip()
        else:
            out.append(carry)
    return out


def _split_prose_spans(body: str) -> list[str]:
    """Split prose body into atomic spans while packing tiny lines to curb tag overhead."""
    spans: list[str] = []
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if len(ln) <= 120:
            spans.append(ln)
            continue
        sents = _merge_short([p.strip() for p in _SENT_SPLIT_RE.split(ln) if p.strip()], min_len=45)
        if len(sents) <= 1:
            sents = [ln]
        for seg in sents:
            if len(seg) <= 320:
                spans.append(seg)
                continue
            sub = _merge_short([c.strip() for c in _CLAUSE_SPLIT_RE.split(seg) if c.strip()], min_len=45)
            spans.extend(sub if len(sub) >= 2 else [seg])
    return _merge_short(spans, min_len=55)


def _split_table_spans(body: str) -> list[str]:
    """Split formatted table block into exact table span chunks."""
    if " | " in body:
        parts = [p.strip() for p in body.split(" | ") if p.strip()]
        if parts:
            return parts
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines if lines else ([body.strip()] if body.strip() else [])


def index_context_spans(context: str) -> tuple[str, dict[str, str]]:
    """Tag retrieved context blocks with sequential [S#] and [T#] span IDs.

    Returns `(indexed_context, span_map)` where `span_map[sid]` stores the
    exact unmodified substring from `context`.
    """
    if not context or not context.strip():
        return context, {}
    blocks = context.split(_BLOCK_SEP) if _BLOCK_SEP in context else [b for b in context.split("\n\n") if b.strip()]
    span_map: dict[str, str] = {}
    out_blocks: list[str] = []
    s_num = 0
    t_num = 0
    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        m = _HDR_RE.match(blk_s)
        hdr = m.group(1) if m else ""
        body = (m.group(2) if m else blk_s).strip()
        if not body:
            if hdr:
                out_blocks.append(hdr)
            continue
        is_table = bool(hdr and _re.search(r"\bTable\b", hdr))
        lines_out: list[str] = [hdr] if hdr else []
        if is_table:
            for chunk in _split_table_spans(body):
                t_num += 1
                sid = f"T{t_num}"
                span_map[sid] = chunk
                lines_out.append(f"[{sid}] {chunk}")
        else:
            for chunk in _split_prose_spans(body):
                s_num += 1
                sid = f"S{s_num}"
                span_map[sid] = chunk
                lines_out.append(f"[{sid}] {chunk}")
        out_blocks.append("\n".join(lines_out))
    return _BLOCK_SEP.join(out_blocks), span_map


def _norm_sid(raw_id: object) -> str:
    if not isinstance(raw_id, str):
        return ""
    return raw_id.strip().strip("[]").strip().upper()


def _slice_by_anchors(text: str, start_anchor: object, end_anchor: object) -> str:
    """Extract exact original-case slice bounded by start/end anchors inside `text`."""
    low = text.lower()
    i_start = 0
    if isinstance(start_anchor, str) and start_anchor.strip():
        sa = " ".join(start_anchor.strip().lower().split())
        pos = low.find(sa)
        if pos < 0:
            return text
        i_start = pos
    i_end = len(text)
    if isinstance(end_anchor, str) and end_anchor.strip():
        ea = " ".join(end_anchor.strip().lower().split())
        pos = low.find(ea, i_start)
        if pos < 0:
            return text
        i_end = pos + len(ea)
    if i_end <= i_start:
        return text
    sliced = text[i_start:i_end].strip()
    return sliced if len(sliced) >= 4 else text


def _passes_numeric_guard(value: object, spans: list[str]) -> bool:
    """Reject misindexed numeric claims whose IDs point to digitless prose."""
    if not isinstance(value, str) or not value.strip() or not spans:
        return True
    val_digits = _DIGIT_RUNS_RE.findall(value)
    if not val_digits:
        return True
    combined = " ".join(spans)
    if _DIGIT_RUNS_RE.search(combined) or _NUM_WORD_RE.search(combined):
        return True
    return False


def resolve_span_item(item: dict, span_map: dict[str, str]) -> dict:
    """Resolve compact `sid`/`sids` + boundary anchors + `v` into `{value, verbatim}`."""
    if not isinstance(item, dict):
        return {}
    if "value" in item:
        val = item.get("value")
    elif "v" in item:
        val = item.get("v")
    else:
        val = None

    ids: list[str] = []
    raw_sids = item.get("sids")
    if isinstance(raw_sids, (list, tuple)):
        ids.extend(_norm_sid(x) for x in raw_sids)
    elif isinstance(raw_sids, str):
        ids.append(_norm_sid(raw_sids))
    raw_sid = item.get("sid")
    if isinstance(raw_sid, (list, tuple)):
        ids.extend(_norm_sid(x) for x in raw_sid)
    elif isinstance(raw_sid, str):
        ids.append(_norm_sid(raw_sid))

    resolved: list[str] = []
    seen_ids: set[str] = set()
    start_a = item.get("a") if "a" in item else item.get("start")
    end_a = item.get("z") if "z" in item else item.get("end")
    valid_ids = [sid for sid in ids if sid and sid in span_map and sid not in seen_ids and not seen_ids.add(sid)]
    for sid in valid_ids:
        txt = span_map[sid]
        if len(valid_ids) == 1 and (start_a or end_a):
            txt = _slice_by_anchors(txt, start_a, end_a)
        resolved.append(txt)

    if resolved and not _passes_numeric_guard(val, resolved):
        resolved = []

    out: dict = {"value": val}
    if resolved:
        out["verbatim"] = resolved[0] if len(resolved) == 1 else resolved
    elif "verbatim" in item:
        out["verbatim"] = item.get("verbatim")
    if "page_number" in item:
        out["page_number"] = item.get("page_number")
    return out
