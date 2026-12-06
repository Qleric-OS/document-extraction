"""Structural 2D retrieval units, header-preserving table slices, and 1-hop cross-ref resolution.

Stdlib + internal ingest/layout/tables modules only. Zero fitz, zero LLM,
zero domain vocabularies.
"""
from __future__ import annotations

import re as _re
from typing import Any, Callable, Sequence

from ..ingest.types import Document
from ..layout.tree import SectionNode, build_tree, iter_nodes
from ..tables.hierarchy import _extract_scale_unit
from ..tables.stitch import StitchedTable, _cell_rect_bbox, stitch_tables

_SUBCLAUSE_SPLIT_RE = _re.compile(
    r"(?m)(?=^\s*(?:\([a-z0-9]{1,3}\)|\d+\.\d+(?:\.\d+)*)\s+)"
)
_XREF_RE = _re.compile(
    r"(?i)\b(sections?|sec\.?|articles?|art\.?|clauses?|exhibits?|schedules?|"
    r"appendi(?:x|ces)|annex(?:es)?|tables?)\s+"
    r"((?:[IVXLC]+|[A-Z](?:\.\d+)*|\d+(?:\.\d+)*)"
    r"(?:\s*(?:,|and|&)\s*(?:(?:sections?|sec\.?|articles?|art\.?|clauses?|"
    r"exhibits?|schedules?)\s+)?(?:[IVXLC]+|[A-Z](?:\.\d+)*|\d+(?:\.\d+)*))*)"
)
_SECT_SYM_RE = _re.compile(r"§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?)")
_TYPE_ALIASES = {
    "sections": "section",
    "sec": "section",
    "sec.": "section",
    "articles": "article",
    "art": "article",
    "art.": "article",
    "clauses": "clause",
    "exhibits": "exhibit",
    "schedules": "schedule",
    "appendices": "appendix",
    "appendix": "appendix",
    "annexes": "annex",
    "annex": "annex",
    "tables": "table",
}
_LEADING_TYPE_RE = _re.compile(
    r"^(section|sec\.?|article|art\.?|clause|exhibit|schedule|appendix|annex|table|item|part|chapter)\s+",
    _re.I,
)
_PREF_RE = _re.compile(r"^\s*(?:\([a-z0-9]{1,3}\)|\d+(?:\.\d+)*)\b")


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _chunk_text_clean(text: str, max_len: int = 1400) -> list[str]:
    """Split an oversized block on paragraph or enumerated sub-clause bounds."""
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= max_len:
        return [s]
    paras = [p.strip() for p in _re.split(r"\n\s*\n+", s) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= max_len:
            units.append(p)
        else:
            subs = [x.strip() for x in _SUBCLAUSE_SPLIT_RE.split(p) if x.strip()]
            for sub in subs:
                if len(sub) <= max_len:
                    units.append(sub)
                else:
                    # Hard sentence split keeping <= max_len
                    sents = _re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"“])", sub)
                    cur = ""
                    for sent in sents:
                        sent = sent.strip()
                        if not sent:
                            continue
                        cand = f"{cur} {sent}".strip() if cur else sent
                        if len(cand) <= max_len:
                            cur = cand
                        else:
                            if cur:
                                units.append(cur)
                            cur = sent[:max_len]
                    if cur:
                        units.append(cur)

    # Pack adjacent small sub-units up to max_len so sub-clauses keep surrounding context
    packed: list[str] = []
    buf = ""
    for u in units:
        cand = f"{buf}\n{u}" if buf else u
        if len(cand) <= max_len:
            buf = cand
        else:
            if buf:
                packed.append(buf)
            buf = u
    if buf:
        packed.append(buf)
    return packed


def build_section_units(
    doc: Document,
    clean: Callable[[str], str],
    *,
    toc_re: _re.Pattern,
    max_chunk_chars: int = 900,
    tree: SectionNode | None = None,
) -> tuple[SectionNode, list[tuple[int, str, str, str, str]]]:
    """Build intact SectionNode retrieval units: ``(page, node_id, display, plain_body, title_low)``."""
    is_lazy = bool(doc.__dict__.get("_lazy_pdf_bytes"))
    if tree is not None:
        stree = tree
    elif not is_lazy and "_sec_tree_cache" in doc.__dict__:
        stree = doc.__dict__["_sec_tree_cache"]
    else:
        stree = build_tree(doc)
        if not is_lazy:
            doc.__dict__["_sec_tree_cache"] = stree
    units: list[tuple[int, str, str, str, str]] = []
    for node in iter_nodes(stree):
        if node.level == 0:
            continue
        title = _norm_ws(clean(node.title or ""))
        body = (clean(node.body or "")).strip()
        if not body and not title:
            continue
        if not body:
            # Skip bare container headings when descendants carry their own nodes
            if node.children:
                continue
        combined = f"{title}\n{body}".strip() if title and body else (body or title)
        if toc_re.search(combined) and len(combined) < 400:
            continue
        chunks = _chunk_text_clean(combined, max_len=max_chunk_chars)
        title_low = title.lower()
        for idx, ch in enumerate(chunks):
            ch_norm = _norm_ws(ch)
            if not ch_norm:
                continue
            prefix_title = f"{title}: " if (idx > 0 and title and not ch_norm.lower().startswith(title_low)) else ""
            disp = f"[Page {node.page_start}] {prefix_title}{ch_norm}"
            units.append((node.page_start, node.id, disp, ch_norm, title_low))
    return stree, units


def _format_table_row(row: Sequence[str]) -> str:
    return " | ".join(_norm_ws(c) for c in row if _norm_ws(c))


def format_stitched_tables(
    doc: Document,
    clean: Callable[[str], str],
    keys_by_field: dict[str, list[str]],
    *,
    stitched: list[StitchedTable] | None = None,
    budget: int = 1400,
) -> dict[str, list[str]]:
    """Produce intact (or header-preserving Top-K sliced) table strings per field."""
    is_lazy = bool(doc.__dict__.get("_lazy_pdf_bytes"))
    if stitched is not None:
        tables = stitched
    elif not is_lazy and "_stitched_tables_cache" in doc.__dict__:
        tables = doc.__dict__["_stitched_tables_cache"]
    else:
        tables = stitch_tables(doc) if doc.tables else []
        if not is_lazy:
            doc.__dict__["_stitched_tables_cache"] = tables
    if not tables:
        return {}
    pages_by_num = {p.number: p for p in doc.pages}
    all_tboxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for t in doc.tables:
        bb = _cell_rect_bbox(t)
        if bb is not None:
            all_tboxes.setdefault(t.page_number, []).append(bb)

    out: dict[str, list[str]] = {fn: [] for fn in keys_by_field}
    for st in tables:
        if not st.rows and not st.header_rows:
            continue
        # Fast raw text gate so irrelevant tables incur minimal cost
        raw_blob = " ".join(
            _norm_ws(c)
            for r in (st.header_rows + st.rows)
            for c in r
            if c and c.strip()
        ).lower()
        if not raw_blob:
            continue

        matching_fields = [
            (fn, ks)
            for fn, ks in keys_by_field.items()
            if any(k.lower() in raw_blob for k in ks)
        ]
        if not matching_fields:
            continue

        scale_unit, cleaned_hdrs = _extract_scale_unit(
            st.header_rows,
            pages_by_num,
            st.page_start,
            dict(st.bboxes_by_page or {}),
            all_tboxes,
        )
        hdr_lines = [_format_table_row(hr) for hr in cleaned_hdrs]
        hdr_lines = [ln for ln in hdr_lines if ln]
        unit_line = f"Scale: {scale_unit['raw']}" if scale_unit and scale_unit.get("raw") else ""
        head_block = "\n".join(([unit_line] if unit_line else []) + hdr_lines)

        row_lines = [_format_table_row(r) for r in st.rows]
        full_rows_str = "\n".join(ln for ln in row_lines if ln)
        full_body = f"{head_block}\n{full_rows_str}".strip() if head_block else full_rows_str
        full_cleaned = _norm_ws(clean(full_body))
        full_disp = f"[Page {st.page_start} Table] {full_cleaned}"

        if len(full_disp) <= budget:
            for fn, _ in matching_fields:
                out[fn].append(full_disp)
            continue

        # Oversized table: keep header block + Top-K keyword-matched rows (+1 neighbor) + tail summary
        foot_idxs = [
            idx
            for idx, ln in enumerate(row_lines)
            if ln and _re.search(r"(?i)\b(?:total|subtotal|note|source)\b", ln)
        ]
        for fn, ks in matching_fields:
            k_lows = [k.lower() for k in ks]
            scored_rows: list[tuple[int, int]] = []
            for idx, ln in enumerate(row_lines):
                if not ln:
                    continue
                ll = ln.lower()
                hits = sum(1 for k in k_lows if k in ll)
                if hits:
                    scored_rows.append((hits, idx))
            scored_rows.sort(key=lambda it: (-it[0], it[1]))

            picked_idxs: list[int] = []
            picked_set: set[int] = set()
            for _, idx in scored_rows:
                for cand in (idx, idx + 1):
                    if 0 <= cand < len(row_lines) and row_lines[cand] and cand not in picked_set:
                        picked_set.add(cand)
                        picked_idxs.append(cand)
                if len(picked_idxs) >= 12:
                    break
            for fidx in foot_idxs[-2:]:
                if fidx not in picked_set:
                    picked_set.add(fidx)
                    picked_idxs.append(fidx)
            if not picked_idxs:
                picked_idxs = list(range(min(6, len(row_lines))))
            picked_idxs.sort()

            parts: list[str] = [f"[Page {st.page_start} Table]"]
            if head_block:
                parts.append(head_block)
            cur_len = sum(len(p) + 1 for p in parts)
            for idx in picked_idxs:
                ln = row_lines[idx]
                if not ln:
                    continue
                if cur_len + len(ln) + 1 > budget:
                    break
                parts.append(ln)
                cur_len += len(ln) + 1
            sliced = _norm_ws(clean(" | ".join(parts)))
            out[fn].append(sliced[:budget])
    return out


def _build_node_lookup(tree: SectionNode) -> tuple[dict[str, list[SectionNode]], dict[str, list[SectionNode]]]:
    """Index SectionNodes by normalized typed key (``'section 12.4'``) and bare id (``'12.4'``)."""
    typed_idx: dict[str, list[SectionNode]] = {}
    bare_idx: dict[str, list[SectionNode]] = {}
    for node in iter_nodes(tree):
        if node.level == 0:
            continue
        nid = _norm_ws(node.id).lower().rstrip(".")
        if not nid:
            continue
        typed_idx.setdefault(nid, []).append(node)
        bare = _LEADING_TYPE_RE.sub("", nid).strip()
        if bare:
            bare_idx.setdefault(bare, []).append(node)
    return typed_idx, bare_idx


def _extract_xref_targets(text: str) -> list[tuple[str, str]]:
    """Extract ordered ``(kind, id_token)`` pairs from structural cross-references."""
    hits: list[tuple[str, str]] = []
    for m in _XREF_RE.finditer(text or ""):
        raw_kind = m.group(1).lower()
        kind = _TYPE_ALIASES.get(raw_kind, raw_kind.rstrip("."))
        tail = m.group(2) or ""
        # Split comma/'and'/'&' separated IDs keeping kind
        for tok in _re.findall(r"[IVXLC]+|[A-Z](?:\.\d+)*|\d+(?:\.\d+)*", tail):
            hits.append((kind, tok.lower().rstrip(".")))
    for m in _SECT_SYM_RE.finditer(text or ""):
        hits.append(("§", m.group(1).lower().rstrip(".")))
    return hits


def resolve_cross_refs(
    primary_texts: Sequence[str],
    tree: SectionNode,
    seen_node_ids: set[str],
    *,
    clean: Callable[[str], str],
    max_hop_chars: int,
    already_norm_ctx: str = "",
) -> list[tuple[str, str]]:
    """Resolve unambiguous depth=1 structural cross-references capped at ``max_hop_chars``.

    Returns list of ``(node_id, formatted_text)``. Strictly depth=1 (never scans
    hopped texts for secondary references) and skips duplicate/ambiguous namespaces.
    """
    if max_hop_chars <= 80 or not primary_texts:
        return []
    typed_idx, bare_idx = _build_node_lookup(tree)
    if not typed_idx and not bare_idx:
        return []

    resolved: list[tuple[str, str]] = []
    seen_ids = set(seen_node_ids)
    used_chars = 0
    low_ctx = already_norm_ctx.lower()

    for ptxt in primary_texts:
        for kind, tok in _extract_xref_targets(ptxt):
            typed_key = f"§ {tok}" if kind == "§" else f"{kind} {tok}"
            cands = typed_idx.get(typed_key)
            if cands is None:
                cands = bare_idx.get(tok, [])
            if len(cands) != 1:
                # Ambiguous duplicate namespace (e.g. Exhibit A Section 1 vs body Section 1)
                # or missing external target: never guess silently.
                continue
            target = cands[0]
            t_id_norm = _norm_ws(target.id).lower()
            if t_id_norm in seen_ids:
                continue
            body_txt = (clean(target.full_body() or "")).strip()
            title_txt = _norm_ws(clean(target.title or ""))
            content = _norm_ws(f"{title_txt}: {body_txt}" if title_txt and body_txt else (body_txt or title_txt))
            if not content or len(content) < 15:
                continue
            # Avoid duplicating a passage already present verbatim in primary context
            if content[:80].lower() in low_ctx:
                seen_ids.add(t_id_norm)
                continue
            remaining = max_hop_chars - used_chars
            if remaining < 80:
                return resolved
            entry = f"[Page {target.page_start} Ref {target.id}] {content}"
            if len(entry) > remaining:
                entry = entry[:remaining].rsplit(" ", 1)[0].strip()
            if len(entry) < 60:
                continue
            resolved.append((target.id, entry))
            seen_ids.add(t_id_norm)
            low_ctx += "\n" + content.lower()
            used_chars += len(entry)
    return resolved
