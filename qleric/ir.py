"""Canonical stateless DocumentIR and cited Markdown representation.

Zero state, zero fitz, zero domain vocabularies. Transforms any parsed Document
into reading-ordered headings, deduplicated paragraphs (tables/boilerplate
removed), and intact Table nodes with stable (page_number, bbox) provenance.
"""
from __future__ import annotations

import re
from statistics import median
from typing import Any, Sequence

from .ingest.types import Document, Table, TextBlock
from .layout.reading import block_in_rects, order_blocks
from .layout.tree import SectionNode, build_tree, iter_nodes

_LIST_OR_NUM_START_RE = re.compile(r"^(?:\d+[.)]|\([a-zA-Z0-9]{1,3}\)|[-*•▪])\s+")
_PAGE_NUM_RE = re.compile(r"^(?:\d{1,4}|page\s+\d+(?:\s+of\s+\d+)?)$", re.I)


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _box_union(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        round(min(a[0], b[0]), 2),
        round(min(a[1], b[1]), 2),
        round(max(a[2], b[2]), 2),
        round(max(a[3], b[3]), 2),
    )


def _table_bbox(tbl: Table) -> tuple[float, float, float, float] | None:
    rects = [c for row in (tbl.cells or ()) for c in row if len(c) == 4]
    if tbl.header_cells:
        rects.extend(c for c in tbl.header_cells if len(c) == 4)
    if not rects:
        return None
    return (
        round(min(r[0] for r in rects), 2),
        round(min(r[1] for r in rects), 2),
        round(max(r[2] for r in rects), 2),
        round(max(r[3] for r in rects), 2),
    )


def _serialize_sections(node: SectionNode) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in iter_nodes(node):
        if n.level == 0:
            continue
        out.append({
            "id": n.id,
            "title": n.title,
            "level": n.level,
            "page_start": n.page_start,
            "page_end": n.page_end,
            "parent_id": n.parent_id,
            "bbox": list(n.bbox) if n.bbox else [],
        })
    return out


def _serialize_table(
    tbl: Table,
    section_id: str | None,
    t_idx: int,
    bbox: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    bb = bbox if bbox is not None else _table_bbox(tbl)
    return {
        "kind": "table",
        "id": f"tbl_{tbl.page_number}_{t_idx}",
        "page_number": tbl.page_number,
        "bbox": list(bb) if bb else [],
        "section_id": section_id,
        "headers": list(tbl.headers),
        "rows": [list(r) for r in tbl.rows],
    }


def _is_real_unboxed_table(tbl: Table) -> bool:
    """Reject borderless two-column prose mis-segments from word-table heuristics."""
    if len(tbl.rows) < 2 or len(tbl.headers) < 2:
        return False
    for h in tbl.headers:
        hs = (h or "").strip()
        if len(hs) > 45 or len(hs.split()) > 6:
            return False
    cell_lens = [
        len(c.strip())
        for row in tbl.rows
        for c in row
        if c and c.strip()
    ]
    if not cell_lens or median(cell_lens) > 32:
        return False
    if len(tbl.headers) >= 3:
        return True
    non_first = [
        c.strip()
        for row in tbl.rows
        for c in row[1:]
        if c and c.strip()
    ]
    if not non_first:
        return False
    digit_hits = sum(1 for c in non_first if any(ch.isdigit() for ch in c))
    return digit_hits >= 0.30 * len(non_first)


def _normalize_blocks_for_tables(
    blocks: Sequence[TextBlock],
) -> list[tuple[TextBlock, str, set[str]]]:
    out: list[tuple[TextBlock, str, set[str]]] = []
    for blk in blocks:
        bn = _norm_key(blk.text)
        if not bn or len(bn) > 120:
            continue
        out.append((blk, bn, set(bn.split())))
    return out


def _ground_unboxed_table_bbox(
    tbl: Table,
    norm_blocks: Sequence[tuple[TextBlock, str, set[str]]],
) -> tuple[float, float, float, float] | None:
    """Ground an unboxed Table against pre-normalized page TextBlocks."""
    if not norm_blocks:
        return None
    sample_rows = list(tbl.rows[:6]) + (list(tbl.rows[-2:]) if len(tbl.rows) > 6 else [])
    phrase_toks: list[str] = []
    short_num_toks: set[str] = set()
    seen: set[str] = set()
    for cell in list(tbl.headers) + [c for r in sample_rows for c in r]:
        nk = _norm_key(cell)
        if not nk or nk in seen:
            continue
        seen.add(nk)
        if any(ch.isdigit() for ch in nk) and len(nk) <= 5:
            short_num_toks.update(w for w in nk.split() if len(w) >= 2 and any(ch.isdigit() for ch in w))
        if len(nk) >= 3:
            phrase_toks.append(nk)
    if not phrase_toks and not short_num_toks:
        return None

    matched: list[TextBlock] = []
    for blk, bn, bwords in norm_blocks:
        hit = False
        if short_num_toks and (bwords & short_num_toks):
            hit = True
        if not hit:
            for tok in phrase_toks:
                if len(tok) >= 5:
                    if tok in bn:
                        hit = True
                        break
                elif tok == bn or tok in bwords:
                    hit = True
                    break
        if hit:
            matched.append(blk)

    if len(matched) < 2:
        return None
    x0 = min(b.bbox[0] for b in matched)
    y0 = min(b.bbox[1] for b in matched)
    x1 = max(b.bbox[2] for b in matched)
    y1 = max(b.bbox[3] for b in matched)
    if y1 - y0 < 8.0:
        return None
    return (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))


def _match_heading(
    text: str,
    page_headings: Sequence[tuple[str, SectionNode]],
    title_only_lookup: dict[str, SectionNode],
) -> SectionNode | None:
    nk = _norm_key(text)
    if not nk:
        return None
    for hnk, node in page_headings:
        if hnk == nk:
            return node
    # Multi-line merged heading titles contain each constituent line
    if len(nk) >= 4 and len(nk.split()) <= 12:
        for hnk, node in page_headings:
            if nk in hnk or hnk in nk:
                return node
    return title_only_lookup.get(nk)


def _can_merge_para(
    cur: list[TextBlock],
    nxt: TextBlock,
    body_fs: float,
) -> bool:
    prev = cur[-1]
    if abs(nxt.font_size - prev.font_size) > 0.6 or nxt.bold != prev.bold:
        return False
    dy = nxt.bbox[1] - prev.bbox[3]
    if dy < -2.0 or dy > max(10.0, 1.35 * max(prev.font_size, nxt.font_size, body_fs, 8.0)):
        return False
    base_x0 = cur[0].bbox[0]
    if abs(nxt.bbox[0] - base_x0) > 30.0 and abs(nxt.bbox[0] - prev.bbox[0]) > 30.0:
        return False
    nt = nxt.text.strip()
    if _LIST_OR_NUM_START_RE.match(nt):
        return False
    return True


def _insert_table_index(
    ordered: list[TextBlock],
    tbox: tuple[float, float, float, float],
    used_indices: set[int],
) -> int:
    """Place a table at its column-local reading-order slot among ``ordered``."""
    tx0, ty0, tx1, _ = tbox
    tcx = (tx0 + tx1) / 2.0
    tw = max(tx1 - tx0, 1.0)
    # First check blocks in the same horizontal column strip whose top sits below ty0
    for idx, b in enumerate(ordered):
        if idx in used_indices:
            continue
        bcx = (b.bbox[0] + b.bbox[2]) / 2.0
        h_ov = min(tx1, b.bbox[2]) - max(tx0, b.bbox[0])
        same_col = h_ov > 0.2 * min(tw, max(b.bbox[2] - b.bbox[0], 1.0)) or abs(bcx - tcx) <= 80.0
        if same_col and b.bbox[1] >= ty0 - 2.0:
            return idx
    # Fallback for full-width spanning tables: first block below ty0
    for idx, b in enumerate(ordered):
        if idx in used_indices:
            continue
        if b.bbox[1] >= ty0 - 2.0:
            return idx
    return len(ordered)


def to_ir(doc: Document) -> dict[str, Any]:
    """Build a stateless, JSON-serializable DocumentIR with cell/block provenance."""
    if doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        from .ingest.pdf import materialize_pages
        materialize_pages(doc, None)
    tree = build_tree(doc)
    sections_meta = _serialize_sections(tree)
    headings_by_page: dict[int, list[tuple[str, SectionNode]]] = {}
    title_only_lookup: dict[str, SectionNode] = {}
    for n in iter_nodes(tree):
        if n.level == 0:
            continue
        nk = _norm_key(n.title)
        if nk:
            headings_by_page.setdefault(n.page_start, []).append((nk, n))
            title_only_lookup.setdefault(nk, n)

    skip = doc.boilerplate_lines
    tables_by_page: dict[int, list[tuple[int, Table, tuple[float, float, float, float] | None]]] = {}
    for idx, tbl in enumerate(doc.tables):
        tables_by_page.setdefault(tbl.page_number, []).append((idx, tbl, _table_bbox(tbl)))

    nodes: list[dict[str, Any]] = []
    tables_out: list[dict[str, Any]] = []
    active_section: str | None = None
    doc_title_key = _norm_key(tree.title)
    already_ordered = bool(doc.meta.get("ingest"))

    has_any_nonsparse = any(not p.sparse for p in doc.pages)
    for p in doc.pages:
        if has_any_nonsparse and p.sparse:
            continue
        pg_tables = tables_by_page.get(p.number, [])
        page_headings = headings_by_page.get(p.number, ())

        if p.blocks:
            eff_tables: list[tuple[int, Table, tuple[float, float, float, float]]] = []
            norm_blks: list[tuple[TextBlock, str, set[str]]] | None = None
            for t_idx, tbl, bb in pg_tables:
                if bb is not None:
                    eff_tables.append((t_idx, tbl, bb))
                elif _is_real_unboxed_table(tbl):
                    if norm_blks is None:
                        norm_blks = _normalize_blocks_for_tables(p.blocks)
                    gbb = _ground_unboxed_table_bbox(tbl, norm_blks)
                    if gbb is not None:
                        eff_tables.append((t_idx, tbl, gbb))

            t_rects = [bb for _, _, bb in eff_tables]
            ph = max(b.bbox[3] for b in p.blocks) + 20.0
            pw = max(b.bbox[2] for b in p.blocks) + 20.0
            clean_blks: list[TextBlock] = []
            for blk in p.blocks:
                s = blk.text.strip()
                if not s or s in skip:
                    continue
                if _PAGE_NUM_RE.match(s) and (blk.bbox[3] <= 0.08 * ph or blk.bbox[1] >= 0.92 * ph):
                    continue
                if blk.bbox[3] <= 0.045 * ph or blk.bbox[1] >= 0.955 * ph:
                    if blk.font_size < 9.5 or len(s) <= 45:
                        continue
                clean_blks.append(blk)

            if already_ordered:
                ordered = [b for b in clean_blks if not block_in_rects(b.bbox, t_rects)] if t_rects else clean_blks
            else:
                ordered = order_blocks(
                    clean_blks,
                    page_width=pw,
                    page_height=ph,
                    table_rects=t_rects,
                    exclude_tables=True,
                )
            fs_vals = [b.font_size for b in ordered if len(b.text) >= 25 and b.font_size > 0]
            body_fs = sorted(fs_vals)[len(fs_vals) // 2] if fs_vals else 10.0

            # Compute insertion slots for positioned tables on this page
            table_slots: dict[int, list[tuple[int, Table, tuple[float, float, float, float]]]] = {}
            for t_idx, tbl, tbox in eff_tables:
                slot = _insert_table_index(ordered, tbox, set())
                table_slots.setdefault(slot, []).append((t_idx, tbl, tbox))

            para_buf: list[TextBlock] = []
            consumed_heading_keys: set[str] = set()

            def _flush_para() -> None:
                if not para_buf:
                    return
                bb = para_buf[0].bbox
                for b in para_buf[1:]:
                    bb = _box_union(bb, b.bbox)
                txt = "\n".join(b.text.strip() for b in para_buf if b.text.strip())
                if txt:
                    nodes.append({
                        "kind": "paragraph",
                        "text": txt,
                        "page_number": p.number,
                        "bbox": list(bb),
                        "section_id": active_section,
                    })
                para_buf.clear()

            def _emit_tables(items: list[tuple[int, Table, tuple[float, float, float, float]]]) -> None:
                for t_idx, tbl, tbox in items:
                    ser = _serialize_table(tbl, active_section, t_idx, bbox=tbox)
                    nodes.append(ser)
                    tables_out.append(ser)

            for idx, blk in enumerate(ordered):
                if idx in table_slots:
                    _flush_para()
                    _emit_tables(table_slots[idx])

                txt = blk.text.strip()
                if p.number == 1 and doc_title_key and _norm_key(txt) == doc_title_key and len(nodes) < 3:
                    _flush_para()
                    nodes.append({
                        "kind": "heading",
                        "level": 1,
                        "text": txt,
                        "page_number": p.number,
                        "bbox": list(blk.bbox),
                        "section_id": None,
                    })
                    continue

                hnode = _match_heading(txt, page_headings, title_only_lookup)
                if hnode is not None:
                    h_key = f"{p.number}:{hnode.id}"
                    if h_key not in consumed_heading_keys:
                        _flush_para()
                        consumed_heading_keys.add(h_key)
                        active_section = hnode.id
                        nodes.append({
                            "kind": "heading",
                            "level": hnode.level,
                            "text": hnode.title,
                            "page_number": p.number,
                            "bbox": list(hnode.bbox) if hnode.bbox else list(blk.bbox),
                            "section_id": hnode.id,
                        })
                        continue
                    # Continuation line of a wrapped heading already emitted as hnode.title
                    if _norm_key(txt) in _norm_key(hnode.title):
                        continue

                if para_buf and not _can_merge_para(para_buf, blk, body_fs):
                    _flush_para()
                para_buf.append(blk)

            _flush_para()
            if len(ordered) in table_slots:
                _emit_tables(table_slots[len(ordered)])
        else:
            # Flat text / DOCX fallback without spatial TextBlocks
            for chunk in re.split(r"\n\s*\n+", p.text):
                st = chunk.strip()
                if not st or st in skip:
                    continue
                hnode = _match_heading(st.splitlines()[0], page_headings, title_only_lookup)
                if hnode is not None and len(st.splitlines()) == 1:
                    active_section = hnode.id
                    nodes.append({
                        "kind": "heading",
                        "level": hnode.level,
                        "text": hnode.title,
                        "page_number": p.number,
                        "bbox": [],
                        "section_id": hnode.id,
                    })
                else:
                    nodes.append({
                        "kind": "paragraph",
                        "text": st,
                        "page_number": p.number,
                        "bbox": [],
                        "section_id": active_section,
                    })
            for t_idx, tbl, _ in pg_tables:
                ser = _serialize_table(tbl, active_section, t_idx)
                nodes.append(ser)
                tables_out.append(ser)

    return {
        "version": 1,
        "format": doc.format,
        "title": tree.title,
        "page_count": len(doc.pages),
        "nodes": nodes,
        "sections": sections_meta,
        "tables": tables_out,
    }


def _fmt_cite(page_number: int, bbox: list[float]) -> str:
    if bbox and len(bbox) == 4:
        return f"[p.{page_number} @ {bbox[0]:.1f},{bbox[1]:.1f},{bbox[2]:.1f},{bbox[3]:.1f}]"
    return f"[p.{page_number}]"


def _md_cell(s: str) -> str:
    return " ".join((s or "").split()).replace("|", "\\|")


def to_markdown(doc: Document, *, citations: bool = True) -> str:
    """Render DocumentIR cleanly to deterministic Markdown with optional bbox cites."""
    ir = to_ir(doc)
    parts: list[str] = []
    for node in ir["nodes"]:
        kind = node["kind"]
        cite = f" {_fmt_cite(node['page_number'], node.get('bbox') or [])}" if citations else ""
        if kind == "heading":
            lvl = max(1, min(int(node.get("level") or 1), 6))
            parts.append(f"{'#' * lvl} {node['text']}{cite}")
        elif kind == "paragraph":
            parts.append(f"{node['text']}{cite}")
        elif kind == "table":
            headers = [_md_cell(h) for h in (node.get("headers") or [])]
            rows = node.get("rows") or []
            if not headers and rows:
                headers = [f"Col {i + 1}" for i in range(len(rows[0]))]
            if not headers:
                continue
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            for r in rows:
                padded = list(r) + [""] * max(0, len(headers) - len(r))
                lines.append("| " + " | ".join(_md_cell(c) for c in padded[:len(headers)]) + " |")
            if citations:
                lines.append(_fmt_cite(node["page_number"], node.get("bbox") or []))
            parts.append("\n".join(lines))
    return "\n\n".join(parts)
