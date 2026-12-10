"""Exhaustive CoverageLedger & overlapping Map-Filter-Reduce full-read engine.

Stdlib + internal qleric modules only. Zero ML deps, zero domain vocabularies.
Completes Half 2 (completeness / negative proof) alongside exact positive grounding:
every readable page is tracked through an explicit state machine and abstentions
classify into typed fail-closed categories.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import contextvars
from dataclasses import dataclass, field
import hashlib
import re as _re
import threading
import time
from typing import Any, Callable, Literal, Sequence

from . import costs
from .documents import Document, Page
from .layout.graph import DocumentGraph, build_graph, expand_dependency_closure
from .layout.tree import SectionNode, iter_nodes
from .lm import LMError
from .retrieval.compress import index_context_spans, resolve_span_item
from .retrieval.context import _compose_cleaners

# Per-page coverage states
SCREENED_DETERMINISTIC = "SCREENED_DETERMINISTIC"
SCREENED_MAP = "SCREENED_MAP"
INSPECTED_DEEP = "INSPECTED_DEEP"
SKIPPED_SPARSE = "SKIPPED_SPARSE"
SKIPPED_LOW_QUALITY_SCAN = "SKIPPED_LOW_QUALITY_SCAN"
UNINSPECTED_BUDGET_CAP = "UNINSPECTED_BUDGET_CAP"
UNINSPECTED_ERROR = "UNINSPECTED_ERROR"
UNINSPECTED_NOT_RUN = "UNINSPECTED_NOT_RUN"

# Typed abstention reasons (fail-closed)
CERTIFIED_ABSENT = "CERTIFIED_ABSENT"
EXTERNAL_DEPENDENCY_GAP = "EXTERNAL_DEPENDENCY_GAP"
LOW_QUALITY_SCAN_GAP = "LOW_QUALITY_SCAN_GAP"
UNVERIFIED_VISUAL_GAP = "UNVERIFIED_VISUAL_GAP"
UNVERIFIED_BUDGET_CAP = "UNVERIFIED_BUDGET_CAP"
UNVERIFIED_ERROR = "UNVERIFIED_ERROR"
UNVERIFIED_KEYLESS = "UNVERIFIED_KEYLESS"
FAST_PARTIAL_READ = "FAST_PARTIAL_READ"

_INSPECTED_STATES = frozenset({SCREENED_DETERMINISTIC, SCREENED_MAP, INSPECTED_DEEP})
_SKIPPED_STATES = frozenset({SKIPPED_SPARSE, SKIPPED_LOW_QUALITY_SCAN})
_STEM5_RE = _re.compile(r"[a-z]{5,}")

_MAP_SYSTEM = (
    "You are a high-recall document scanner. Given FIELDS and numbered text blocks [B1]..[BN], "
    "list EVERY block ID that directly answers, defines, limits, modifies, overrides, or "
    "plausibly discusses each field — including paraphrases and indirect wording. "
    "When uncertain whether a block is relevant, INCLUDE its ID. "
    'Return JSON: {"hits": {"<field>": ["B1", "B4"]}} (omit fields with zero relevant blocks, '
    'or return {"hits": {}} if no block matches any field).'
)

_RECONCILE_SYSTEM = (
    "You are a precise document reader auditing multi-section documents for conflicts and overrides. "
    "Extract EVERY distinct grounded mention or rule for each requested field that appears in DOCUMENT. "
    'For each field, return {"claims": [{"verbatim": "...", "value": "..."}, ...]} listing each '
    "distinct passage (INCLUDING any 'Notwithstanding...' or 'Subject to...' override text at the start "
    "of the quote so precedence stays clear) paired with its concise scalar value when applicable, "
    "or null if DOCUMENT does not answer the field. Copy quotes exactly; never guess."
)


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


@dataclass(frozen=True)
class MapBlock:
    block_id: str
    page_number: int
    text: str
    node_id: str | None
    span_hash: str


@dataclass
class MapChunk:
    chunk_id: int
    blocks: list[MapBlock]
    pages: list[int]


@dataclass
class CoverageLedger:
    mode: Literal["fast", "full"]
    pages_total: int
    page_states: dict[int, str] = field(default_factory=dict)
    low_quality_scan_pages: list[int] = field(default_factory=list)
    uninspected_visual_pages: list[int] = field(default_factory=list)
    external_gaps: list[dict[str, Any]] = field(default_factory=list)
    chunks_total: int = 0
    chunks_screened: int = 0
    budget_exceeded: bool = False
    max_cost_usd: float | None = None
    cost_usd: float = 0.0
    wall_ms: float = 0.0
    field_candidate_pages: dict[str, list[int]] = field(default_factory=dict)

    @property
    def uninspected_pages(self) -> list[int]:
        return sorted(p for p, st in self.page_states.items()
                      if st not in _INSPECTED_STATES and st not in _SKIPPED_STATES)

    @property
    def readable_pages(self) -> list[int]:
        return sorted(p for p, st in self.page_states.items() if st not in _SKIPPED_STATES)

    @property
    def pages_inspected(self) -> int:
        return sum(1 for st in self.page_states.values() if st in _INSPECTED_STATES)

    @property
    def coverage_ratio(self) -> float:
        readable = len(self.readable_pages)
        if readable == 0:
            return 1.0 if not self.low_quality_scan_pages and not self.uninspected_visual_pages else 0.0
        inspected_readable = sum(1 for p in self.readable_pages if self.page_states.get(p) in _INSPECTED_STATES)
        return round(inspected_readable / readable, 4)

    def mark_pages(self, pages: Sequence[int], state: str, *, promote_only: bool = True) -> None:
        rank = {
            UNINSPECTED_NOT_RUN: 0,
            UNINSPECTED_BUDGET_CAP: 1,
            UNINSPECTED_ERROR: 2,
            SCREENED_DETERMINISTIC: 3,
            SCREENED_MAP: 4,
            INSPECTED_DEEP: 5,
        }
        for pno in pages:
            cur = self.page_states.get(pno, UNINSPECTED_NOT_RUN)
            if cur not in _SKIPPED_STATES and (not promote_only or rank.get(state, 0) >= rank.get(cur, 0)):
                self.page_states[pno] = state

    def mark_error_if_uninspected(self, pages: Sequence[int]) -> None:
        for pno in pages:
            if self.page_states.get(pno, UNINSPECTED_NOT_RUN) not in _SKIPPED_STATES | _INSPECTED_STATES:
                self.page_states[pno] = UNINSPECTED_ERROR

    def mark_budget_cap_if_uninspected(self, pages: Sequence[int]) -> None:
        for pno in pages:
            if self.page_states.get(pno, UNINSPECTED_NOT_RUN) not in _SKIPPED_STATES | _INSPECTED_STATES:
                self.page_states[pno] = UNINSPECTED_BUDGET_CAP

    def classify_abstention(
        self,
        field_spec: dict[str, Any],
        *,
        field_candidate_pages: Sequence[int] | None = None,
        deep: bool = True,
    ) -> str:
        """Fail-closed abstention classifier: CERTIFIED_ABSENT requires 100% clean coverage."""
        if self.mode != "full":
            return FAST_PARTIAL_READ
        if not deep:
            return UNVERIFIED_KEYLESS
        if self.budget_exceeded or any(st == UNINSPECTED_BUDGET_CAP for st in self.page_states.values()):
            return UNVERIFIED_BUDGET_CAP
        if any(st in (UNINSPECTED_ERROR, UNINSPECTED_NOT_RUN) for st in self.page_states.values()):
            return UNVERIFIED_ERROR
        if self.low_quality_scan_pages:
            return LOW_QUALITY_SCAN_GAP
        if self.uninspected_visual_pages:
            return UNVERIFIED_VISUAL_GAP
        if self.external_gaps:
            cand_set = set(field_candidate_pages or self.field_candidate_pages.get(field_spec.get("name", ""), ()))
            f_text = " ".join([str(field_spec.get("hint") or "")] + [str(a) for a in (field_spec.get("retrieve") or ())]
                              + [str(a) for a in (field_spec.get("anchors") or ())]).lower()
            f_stems = {w[:5] for w in _STEM5_RE.findall(f_text)} - {"agree", "secti", "under", "other", "quote", "exact"}
            for gap in self.external_gaps:
                g_stems = {w[:5] for w in _STEM5_RE.findall(str(gap.get("citing_verbatim") or "").lower())}
                if (cand_set and gap.get("citing_page") in cand_set) or (f_stems and f_stems & g_stems):
                    return EXTERNAL_DEPENDENCY_GAP
        return CERTIFIED_ABSENT

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "pages_total": self.pages_total, "pages_inspected": self.pages_inspected,
            "coverage_ratio": self.coverage_ratio, "uninspected_pages": self.uninspected_pages,
            "low_quality_scan_pages": list(self.low_quality_scan_pages),
            "uninspected_visual_pages": list(self.uninspected_visual_pages),
            "chunks_total": self.chunks_total, "chunks_screened": self.chunks_screened,
            "budget_exceeded": self.budget_exceeded, "max_cost_usd": self.max_cost_usd,
            "cost_usd": round(self.cost_usd, 6), "wall_ms": round(self.wall_ms, 1),
            "page_states": dict(self.page_states),
        }


def build_initial_ledger(
    doc: Document,
    *,
    mode: Literal["fast", "full"],
    max_cost_usd: float | None = None,
) -> CoverageLedger:
    """Initialize CoverageLedger from Document pages and ingest scan/image metadata."""
    meta = doc.meta if isinstance(doc.meta, dict) else {}
    ingest = meta.get("ingest") if isinstance(meta.get("ingest"), dict) else {}

    low_q: set[int] = {int(p) for p in (meta.get("low_quality_pages") or ()) if isinstance(p, int)}
    ocr_conf = meta.get("ocr_confidence") if isinstance(meta.get("ocr_confidence"), dict) else {}
    for pno, conf in ocr_conf.items():
        try:
            if float(conf) < 0.45:
                low_q.add(int(pno))
        except (TypeError, ValueError):
            pass
    reading_orders = ingest.get("reading_order") or ()
    low_q |= {idx for idx, ro in enumerate(reading_orders, start=1) if ro in ("ocr-low-quality", "ocr-empty")}

    visual_pages: set[int] = set()
    pages_by_num = {p.number: p for p in doc.pages}
    imgs_meta = ingest.get("images") or ()
    for idx, p_img in enumerate(imgs_meta, start=1):
        pg = pages_by_num.get(idx)
        if idx in low_q or not isinstance(p_img, dict) or pg is None or not (pg.sparse or len((pg.text or "").strip()) < 30):
            continue
        for pl in p_img.get("images") or ():
            if isinstance(pl, dict) and not pl.get("icon", False) and (pl.get("width") or 0) >= 200 and (pl.get("height") or 0) >= 150:
                visual_pages.add(idx)
                break
    # Pure-vector visual regions (Leg 28): sparse/short pages with any vector
    # cluster, plus chart clusters anywhere (quantitative ink outside text).
    vec_regions = meta.get("vector_regions") or meta.get("vectors") or ()
    if isinstance(vec_regions, dict):
        vec_regions = vec_regions.get("regions") or ()
    if isinstance(vec_regions, (list, tuple)):
        for reg in vec_regions:
            if not isinstance(reg, dict):
                continue
            try:
                pno = int(reg.get("page_number") or 0)
            except Exception:
                continue
            if pno in low_q or pno not in pages_by_num:
                continue
            pg = pages_by_num[pno]
            kind = str(reg.get("kind") or "vector").lower()
            short = bool(pg.sparse or len((pg.text or "").strip()) < 30)
            if short or kind == "chart":
                visual_pages.add(pno)
    page_states: dict[int, str] = {}
    for p in doc.pages:
        if p.number in low_q:
            page_states[p.number] = SKIPPED_LOW_QUALITY_SCAN
        elif p.sparse or not (p.text or "").strip():
            page_states[p.number] = SKIPPED_SPARSE
        else:
            page_states[p.number] = UNINSPECTED_NOT_RUN

    return CoverageLedger(mode=mode, pages_total=len(doc.pages), page_states=page_states,
        low_quality_scan_pages=sorted(low_q), uninspected_visual_pages=sorted(visual_pages),
        max_cost_usd=max_cost_usd)


def _split_page_blocks(
    page: Page,
    clean: Callable[[str], str],
    *,
    max_block_chars: int = 900,
) -> list[str]:
    """Split a page into atomic paragraph/line blocks preserving clean substrings."""
    cleaned = clean(page.text or "").strip()
    if not cleaned:
        return []
    paras = [p.strip() for p in _re.split(r"\n\s*\n+", cleaned) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= max_block_chars:
            units.append(p)
            continue
        buf: list[str] = []
        buf_len = 0
        for raw_ln in p.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if len(ln) > max_block_chars:
                if buf:
                    units.append("\n".join(buf))
                    buf, buf_len = [], 0
                sbuf = ""
                for s in (x.strip() for x in _re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“])", ln)):
                    if not s:
                        continue
                    cand = f"{sbuf} {s}".strip() if sbuf else s
                    if len(cand) <= max_block_chars:
                        sbuf = cand
                    else:
                        if sbuf:
                            units.append(sbuf)
                        sbuf = s[:max_block_chars]
                if sbuf:
                    units.append(sbuf)
                continue
            if buf and buf_len + 1 + len(ln) > max_block_chars:
                units.append("\n".join(buf))
                buf, buf_len = [ln], len(ln)
            else:
                buf.append(ln)
                buf_len += (1 if buf_len else 0) + len(ln)
        if buf:
            units.append("\n".join(buf))

    packed: list[str] = []
    cur = ""
    for u in units:
        cand = f"{cur}\n\n{u}" if cur else u
        if cur and (len(cand) > max_block_chars or len(cur) >= 220):
            packed.append(cur)
            cur = u
        else:
            cur = cand
    if cur:
        packed.append(cur)
    return packed


def _index_nodes_by_page(tree: SectionNode | None) -> dict[int, list[SectionNode]]:
    by_pg: dict[int, list[SectionNode]] = {}
    if tree is None:
        return by_pg
    for n in iter_nodes(tree):
        if n.level == 0:
            continue
        for pno in range(n.page_start, n.page_end + 1):
            by_pg.setdefault(pno, []).append(n)
    return by_pg


def _match_block_node(blk_text: str, page_nodes: list[SectionNode]) -> str | None:
    if not page_nodes:
        return None
    if len(page_nodes) == 1:
        return page_nodes[0].id
    low = _norm_ws(blk_text).lower()
    for n in page_nodes:
        t = _norm_ws(n.title or "").lower()
        if t and len(t) >= 4 and t in low:
            return n.id
    for n in page_nodes:
        b = _norm_ws(n.body or "")[:50].lower()
        if b and len(b) >= 12 and b in low:
            return n.id
    return page_nodes[0].id


def _page_block_index(
    doc: Document,
    clean: Callable[[str], str],
    *,
    skip_pages: set[int] | None = None,
) -> dict[int, list[str]]:
    skip = skip_pages or set()
    out: dict[int, list[str]] = {}
    for p in doc.pages:
        if p.sparse or p.number in skip:
            continue
        try:
            blks = _split_page_blocks(p, clean)
        except Exception:
            blks = []
        if blks:
            out[p.number] = blks
    return out


def expand_paragraph_window(
    doc: Document,
    flagged: Sequence[MapBlock],
    *,
    clean: Callable[[str], str] = lambda s: s,
    radius: int = 1,
    max_extra_chars: int = 2000,
    skip_pages: set[int] | None = None,
    page_block_index: dict[int, list[str]] | None = None,
    seen_prefixes: set[str] | None = None,
) -> list[str]:
    """Soft neighbor expansion around flagged blocks (exact page substrings only).

    Pulls up to ``radius`` adjacent blocks per flagged block from the same
    page so multi-clause sections stay whole in Reduce. Returns display
    strings only; grounding still checks verbatims exactly, so no new
    strings can slip into quotes.
    """
    if radius <= 0 or max_extra_chars <= 0 or not flagged:
        return []
    try:
        index = page_block_index if page_block_index is not None else _page_block_index(doc, clean, skip_pages=skip_pages)
    except Exception:
        return []
    seen = set(seen_prefixes or ())
    for b in flagged:
        try:
            seen.add(_norm_ws(b.text).lower()[:160])
        except Exception:
            continue
    # Normalized lookup per page for robust index match.
    norm_index: dict[int, list[str]] = {}
    for pno, blks in index.items():
        norm_index[pno] = [_norm_ws(t).lower() for t in blks]
    out: list[str] = []
    used = 0
    for b in flagged:
        try:
            pno = int(b.page_number)
        except (TypeError, ValueError):
            continue
        blks = index.get(pno)
        norms = norm_index.get(pno)
        if not blks or not norms:
            continue
        key = _norm_ws(b.text).lower()
        idx = -1
        for i, n in enumerate(norms):
            if n == key or (key and (n.startswith(key[:120]) or key.startswith(n[:120])) and abs(len(n) - len(key)) < 40):
                idx = i
                break
        if idx < 0:
            continue
        for j in range(max(0, idx - radius), min(len(blks), idx + radius + 1)):
            if j == idx:
                continue
            cand = blks[j]
            ck = _norm_ws(cand).lower()[:160]
            if not ck or ck in seen:
                continue
            disp = f"[Page {pno}] {cand}"
            if used + len(disp) > max_extra_chars:
                continue
            seen.add(ck)
            out.append(disp)
            used += len(disp)
            if used >= max_extra_chars:
                return out
    return out


paragraph_boundary_expansion = expand_paragraph_window
expand_block_window = expand_paragraph_window


def pull_cross_definition_context(
    graph: DocumentGraph,
    seed_nids: Sequence[str],
    seed_texts: Sequence[str] = (),
    *,
    already_ctx: str = "",
    query_terms: Sequence[str] = (),
    max_chars: int = 3500,
    max_def_chars: int | None = None,
    seen_node_ids: set[str] | None = None,
    clean: Callable[[str], str] = lambda s: s,
    corpus_graph: Any = None,
    doc_id: str | None = None,
    extra_turns: int = 1,
    max_depth: int = 2,
) -> dict[str, Any]:
    """Multi-turn definition closure over local plus peer graphs.

    First turn pulls depth-bounded overrides, cross-refs, and defined
    terms (term chains unrolled to def_depth); each extra turn re-seeds
    from newly pulled node ids plus their texts so chains cited only
    inside pulled entries keep resolving. All turns share one char
    budget and one seen set, so output stays bounded and exact.
    """
    seen: set[str] = set(seen_node_ids or ())
    first_budget = max_chars
    if extra_turns > 0 and max_chars > 1200:
        first_budget = max(800, int(max_chars * 0.65))
    try:
        merged = expand_dependency_closure(
            graph, list(seed_nids), seed_texts=list(seed_texts), seen_node_ids=set(seen),
            clean=clean, max_chars=first_budget, max_def_chars=max_def_chars,
            already_norm_ctx=already_ctx, query_terms=list(query_terms),
            max_depth=max_depth, corpus_graph=corpus_graph, doc_id=doc_id,
            def_depth=5,
        )
    except TypeError:
        merged = expand_dependency_closure(
            graph, list(seed_nids), seed_texts=list(seed_texts), seen_node_ids=set(seen),
            clean=clean, max_chars=first_budget, max_def_chars=max_def_chars,
            already_norm_ctx=already_ctx, query_terms=list(query_terms), max_depth=max_depth,
            def_depth=5,
        )
    if not isinstance(merged, dict):
        return {"entries": [], "hops": [], "overrides": [], "definitions": [], "turns": 1}
    entries = list(merged.get("entries") or [])
    hops = list(merged.get("hops") or [])
    overrides = list(merged.get("overrides") or [])
    defs = list(merged.get("definitions") or [])
    used = sum(len(str(t)) for _, _, t in entries if isinstance(t, str))
    low_ctx = (already_ctx + "\n" + "\n".join(str(t) for _, _, t in entries)).lower()
    for nid in [str(n) for _, n, _ in entries if n]:
        seen.add(nid.strip().lower())
    for nid in [str(n) for n in (seed_nids or []) if n]:
        seen.add(str(nid).strip().lower())
    turns = 1
    for _ in range(max(0, int(extra_turns or 0))):
        remaining = max_chars - used
        if remaining < 400:
            break
        new_seeds = [str(n) for _, n, _ in entries if n]
        if not new_seeds:
            break
        # Re-seed from pulled entry texts: chained terms are cited inside
        # pulled definitions, not in the original seed texts.
        turn_seed_texts = list(seed_texts) + [str(t) for _, _, t in entries if t]
        try:
            nxt = expand_dependency_closure(
                graph, new_seeds, seed_texts=turn_seed_texts, seen_node_ids=set(seen),
                clean=clean, max_chars=min(remaining, 1500),
                max_def_chars=min(1200, remaining) if max_def_chars is None else min(max_def_chars, remaining),
                already_norm_ctx=low_ctx, query_terms=list(query_terms),
                max_depth=max_depth, corpus_graph=corpus_graph, doc_id=doc_id,
                def_depth=5,
            )
        except TypeError:
            nxt = expand_dependency_closure(
                graph, new_seeds, seed_texts=turn_seed_texts, seen_node_ids=set(seen),
                clean=clean, max_chars=min(remaining, 1500),
                max_def_chars=min(1200, remaining) if max_def_chars is None else min(max_def_chars, remaining),
                already_norm_ctx=low_ctx, query_terms=list(query_terms), max_depth=max_depth,
                def_depth=5,
            )
        if not isinstance(nxt, dict):
            break
        added = 0
        for kind, nid, txt in (nxt.get("entries") or []):
            s_txt = str(txt or "")
            if not s_txt or s_txt[:80].lower() in low_ctx:
                continue
            entries.append((kind, nid, s_txt))
            low_ctx += "\n" + s_txt.lower()
            used += len(s_txt)
            added += 1
            if nid:
                seen.add(str(nid).strip().lower())
        for h in (nxt.get("hops") or []):
            if h not in hops:
                hops.append(h)
        for o in (nxt.get("overrides") or []):
            if o not in overrides:
                overrides.append(o)
        for d in (nxt.get("definitions") or []):
            if d not in defs:
                defs.append(d)
        turns += 1
        if added == 0:
            break
    out = dict(merged)
    out["entries"] = entries
    out["hops"] = hops
    out["overrides"] = overrides
    out["definitions"] = defs
    out["turns"] = turns
    return out


def build_overlapping_chunks(
    doc: Document,
    clean: Callable[[str], str] = lambda s: s,
    *,
    chunk_chars: int = 24000,
    overlap_chars: int = 600,
    tree: SectionNode | None = None,
    skip_pages: set[int] | None = None,
) -> list[MapChunk]:
    """Partition 100% of readable pages into overlapping boundary-safe MapChunks."""
    skip = skip_pages or set()
    by_pg = _index_nodes_by_page(tree)
    all_blocks: list[MapBlock] = []
    b_idx = 0
    for p in doc.pages:
        if p.sparse or p.number in skip:
            continue
        pnodes = by_pg.get(p.number, [])
        for raw_blk in _split_page_blocks(p, clean):
            b_idx += 1
            all_blocks.append(MapBlock(block_id=f"B{b_idx}", page_number=p.number, text=raw_blk,
                node_id=_match_block_node(raw_blk, pnodes),
                span_hash=hashlib.sha1(_norm_ws(raw_blk).lower().encode("utf-8", errors="ignore")).hexdigest()[:12]))
    if not all_blocks:
        return []

    chunks: list[MapChunk] = []
    start = 0
    cid = 0
    n_blocks = len(all_blocks)
    while start < n_blocks:
        cid += 1
        cur_blocks: list[MapBlock] = []
        cur_len = 0
        idx = start
        while idx < n_blocks:
            blk = all_blocks[idx]
            add_len = len(blk.text) + 16
            if cur_blocks and cur_len + add_len > chunk_chars:
                break
            cur_blocks.append(blk)
            cur_len += add_len
            idx += 1
        chunks.append(MapChunk(chunk_id=cid, blocks=cur_blocks,
                               pages=sorted({b.page_number for b in cur_blocks})))
        if idx >= n_blocks:
            break
        # Walk backwards by >= overlap_chars (min 1 full block) so no seam clause breaks
        ov_chars = 0
        next_start = idx
        min_next = start + 1
        while next_start > min_next and ov_chars < overlap_chars:
            next_start -= 1
            ov_chars += len(all_blocks[next_start].text)
        start = max(min_next, next_start)
    return chunks


def _format_map_chunk(chunk: MapChunk, fields: Sequence[dict]) -> tuple[str, dict[str, MapBlock]]:
    bmap: dict[str, MapBlock] = {}
    lines = ["FIELDS:", *(f"- {f['name']}: {f.get('hint', '')}" for f in fields), "\nBLOCKS:"]
    for b in chunk.blocks:
        bmap[b.block_id.upper()] = b
        lines.append(f"[{b.block_id} | Page {b.page_number}] {_norm_ws(b.text)}")
    return "\n".join(lines), bmap


def _parse_hit_ids(raw: Any, field_names: Sequence[str]) -> dict[str, list[str]]:
    if not isinstance(raw, dict):
        return {}
    hits_obj = raw.get("hits") if isinstance(raw.get("hits"), dict) else raw
    if not isinstance(hits_obj, dict):
        return {}
    out: dict[str, list[str]] = {}
    for fn in field_names:
        vals = hits_obj.get(fn)
        vals = [vals] if isinstance(vals, str) else vals
        if isinstance(vals, (list, tuple)) and (cleaned := [str(x).strip().strip("[]").upper() for x in vals if isinstance(x, str) and str(x).strip()]):
            out[fn] = cleaned
    return out


def _reconcile_hint(group_fields: list[dict]) -> str:
    names = ", ".join(f["name"] for f in group_fields)
    return (
        '{"<field>": {"claims": [{"verbatim": string, "value": string|null}]}}  '
        f"fields: {names}  "
        "(list EVERY distinct grounded passage/override/exception and concise value)"
    )


def _reduce_field_group(
    doc: Document,
    group_fields: list[dict],
    ctx_by_field: dict[str, list[str]],
    results: dict[str, dict],
    ledger: CoverageLedger,
    *,
    chat_fn: Callable,
    ground_fn: Callable[[Document, dict, dict], dict | None],
    field_line_fn: Callable[[dict, bool], str],
    system_prompt: str,
    schema_hint_fn: Callable[[list[dict]], str],
    system_compact: str,
    schema_hint_compact_fn: Callable[[list[dict]], str],
    compact: bool,
    tracker: costs.CostTracker,
    max_cost_usd: float | None,
    reduce_lock: threading.Lock,
    reconcile: bool = False,
) -> None:
    """Run grounded Reduce over deduplicated Map-flagged blocks (+ DAG closure)."""
    # Build merged context preserving unique blocks per group
    seen_txt: set[str] = set()
    merged_blocks: list[str] = []
    inspected_pages: set[int] = set()
    for f in group_fields:
        for blk_str in ctx_by_field.get(f["name"], ()):
            if (key := _norm_ws(blk_str).lower()[:160]) not in seen_txt:
                seen_txt.add(key)
                merged_blocks.append(blk_str)
            if m_pg := _re.match(r"^\[Page\s+(\d+)\b", blk_str):
                inspected_pages.add(int(m_pg.group(1)))
    if not merged_blocks:
        return
    if max_cost_usd is not None and tracker.cost_usd >= max_cost_usd:
        with reduce_lock:
            ledger.budget_exceeded = True
        return

    context = "\n\n---\n\n".join(merged_blocks)
    span_map: dict[str, str] = {}
    if reconcile and not compact:
        ctx_prompt = context
        sys_p = _RECONCILE_SYSTEM
        hint = _reconcile_hint(group_fields)
    elif compact:
        ctx_prompt, span_map = index_context_spans(context)
        sys_p = system_compact
        hint = schema_hint_compact_fn(group_fields)
    else:
        ctx_prompt = context
        sys_p = system_prompt
        hint = schema_hint_fn(group_fields)

    user = "FIELDS:\n" + "\n".join(field_line_fn(f, False) for f in group_fields)
    user += "\n\nDOCUMENT:\n" + ctx_prompt
    try:
        raw = chat_fn(sys_p, user[:100_000], hint, model=None)
    except LMError as e:
        with reduce_lock:
            for f in group_fields:
                results.setdefault(
                    f["name"],
                    {"value": None, "grounded": False, "source": f.get("strategy", "llm"), "confidence": "none", "note": str(e)},
                )
        return
    if not isinstance(raw, dict):
        raw = {}

    with reduce_lock:
        ledger.mark_pages(sorted(inspected_pages), INSPECTED_DEEP)
    for f in group_fields:
        item = raw.get(f["name"], {})
        if not isinstance(item, dict):
            item = {}
        raw_claims = item.get("claims") if reconcile else None
        if isinstance(raw_claims, list):
            grounded_claims: list[dict] = []
            for c_item in raw_claims:
                if isinstance(c_item, dict) and (gc := ground_fn(doc, f, resolve_span_item(c_item, span_map) if (compact and span_map) else c_item)):
                    gc["source"] = "llm-small"
                    grounded_claims.append(gc)
            if grounded_claims:
                primary = dict(grounded_claims[-1])
                if len(grounded_claims) >= 2:
                    primary["_candidates"] = [dict(c) for c in grounded_claims]
                with reduce_lock:
                    results[f["name"]] = primary
                continue
        resolved_item = resolve_span_item(item, span_map) if (compact and span_map) else item
        res = ground_fn(doc, f, resolved_item)
        if not res:
            res = {"value": None, "verbatim": resolved_item.get("verbatim") or item.get("verbatim"),
                   "grounded": False, "source": "llm-small", "confidence": "none",
                   "note": "unverified model output nulled", "page_number": item.get("page_number")}
        else:
            res["source"] = "llm-small"
        with reduce_lock:
            results[f["name"]] = res


def run_full_coverage_pass(
    doc: Document,
    llm_fields: list[dict],
    results: dict[str, dict],
    ledger: CoverageLedger,
    *,
    chat_fn: Callable,
    ground_fn: Callable[[Document, dict, dict], dict | None],
    should_escalate_fn: Callable[[dict, dict, dict], bool],
    field_line_fn: Callable[[dict, bool], str],
    system_prompt: str,
    schema_hint_fn: Callable[[list[dict]], str],
    system_compact: str,
    schema_hint_compact_fn: Callable[[list[dict]], str],
    big_model: str | None = None,
    max_cost_usd: float | None = None,
    max_workers: int = 12,
    chunk_chars: int = 24000,
    overlap_chars: int = 600,
    compact: bool = False,
    reconcile: bool = False,
    graph: DocumentGraph | None = None,
    corpus_graph: Any = None,
    doc_id: str | None = None,
    max_reduce_turns: int = 2,
    paragraph_radius: int = 1,
    paragraph_extra_chars: int = 2000,
) -> None:
    """Execute exhaustive Map-Filter -> DAG Closure -> Reduce -> Surgical Escalation."""
    if not llm_fields:
        return
    t0 = time.perf_counter()

    # Ensure lazy PDF text layers are materialized for all pages before scanning 100%
    if doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        from .ingest.pdf import materialize_pages
        materialize_pages(doc, [p.number for p in doc.pages])
        # Refresh initial ledger states after full page materialization
        refreshed = build_initial_ledger(doc, mode="full", max_cost_usd=max_cost_usd)
        ledger.page_states = refreshed.page_states
        ledger.low_quality_scan_pages = refreshed.low_quality_scan_pages
        ledger.uninspected_visual_pages = refreshed.uninspected_visual_pages

    clean = _compose_cleaners(llm_fields)
    graph = graph or build_graph(doc)
    ledger.external_gaps = [g.to_dict() for g in graph.external_gaps]

    skip_set = set(ledger.low_quality_scan_pages) | set(ledger.uninspected_visual_pages)
    chunks = build_overlapping_chunks(
        doc,
        clean,
        chunk_chars=chunk_chars,
        overlap_chars=overlap_chars,
        tree=graph.tree,
        skip_pages=skip_set,
    )
    ledger.chunks_total = len(chunks)
    if not chunks:
        ledger.wall_ms = (time.perf_counter() - t0) * 1000.0
        return

    field_names = [f["name"] for f in llm_fields]
    map_hint = '{"hits": {"<field>": ["B1", "B4"]}}'
    flagged_by_field: dict[str, list[MapBlock]] = {fn: [] for fn in field_names}
    seen_hashes: dict[str, set[tuple[int, str]]] = {fn: set() for fn in field_names}

    def _run_chunk(chunk: MapChunk) -> dict[str, list[MapBlock]]:
        user_txt, bmap = _format_map_chunk(chunk, llm_fields)
        # 1024: 512 starves reasoning-heavy chunks (finish=length, empty content -> page drops).
        raw = chat_fn(_MAP_SYSTEM, user_txt, map_hint, model=None, max_completion=1024)
        return {fn: matched for fn, ids in _parse_hit_ids(raw, field_names).items()
                if (matched := [bmap[bid] for bid in ids if bid in bmap])}

    def _record(ch: MapChunk, chunk_hits: dict[str, list[MapBlock]]) -> None:
        ledger.chunks_screened += 1
        ledger.mark_pages(ch.pages, SCREENED_MAP)
        for fn, blks in chunk_hits.items():
            for b in blks:
                if (hk := (b.page_number, b.span_hash)) not in seen_hashes[fn]:
                    seen_hashes[fn].add(hk)
                    flagged_by_field[fn].append(b)

    with costs.track_costs() as tracker:
        # Phase A: Bounded rolling concurrent Map-Filter with fail-closed budget check
        wave_size = max(1, int(max_workers or 1))
        if wave_size == 1 or len(chunks) == 1:
            for ch in chunks:
                if max_cost_usd is not None and tracker.cost_usd >= max_cost_usd:
                    ledger.budget_exceeded = True
                    ledger.mark_budget_cap_if_uninspected(ch.pages)
                    continue
                try:
                    _record(ch, _run_chunk(ch))
                except Exception:
                    ledger.mark_error_if_uninspected(ch.pages)
        else:
            with ThreadPoolExecutor(max_workers=min(wave_size, len(chunks))) as pool:
                pending: dict[Any, MapChunk] = {}
                next_idx = 0
                while next_idx < len(chunks) or pending:
                    while next_idx < len(chunks) and len(pending) < wave_size:
                        if max_cost_usd is not None and tracker.cost_usd >= max_cost_usd:
                            ledger.budget_exceeded = True
                            for rem_c in chunks[next_idx:]:
                                ledger.mark_budget_cap_if_uninspected(rem_c.pages)
                            next_idx = len(chunks)
                            break
                        ch = chunks[next_idx]
                        next_idx += 1
                        fut = pool.submit(contextvars.copy_context().run, _run_chunk, ch)
                        pending[fut] = ch
                    if not pending:
                        break
                    done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        ch = pending.pop(fut)
                        try:
                            _record(ch, fut.result())
                        except Exception:
                            ledger.mark_error_if_uninspected(ch.pages)

        # If budget ran out right after final wave before any Reduce
        if ledger.budget_exceeded:
            ledger.cost_usd = tracker.cost_usd
            ledger.wall_ms = (time.perf_counter() - t0) * 1000.0
            return

        # Phase B: Build DAG-expanded Reduce windows for every field with Map hits
        active_fields: list[dict] = []
        ctx_by_field: dict[str, list[str]] = {}
        seeds_by_field: dict[str, tuple[list[str], list[str], set[str]]] = {}
        closure_by_field: dict[str, dict[str, Any]] = {}
        flagged_sorted: dict[str, list[MapBlock]] = {}
        all_keys = [
            str(k)
            for f in llm_fields
            for k in (f.get("retrieve") or f.get("anchors") or _re.findall(r"[A-Za-z]{4,}", f.get("hint", "")))
        ]
        try:
            pg_index = _page_block_index(doc, clean, skip_pages=skip_set)
        except Exception:
            pg_index = {}
        for f in llm_fields:
            fn = f["name"]
            blks = flagged_by_field.get(fn) or []
            if not blks:
                continue
            blks.sort(key=lambda b: (b.page_number, int(b.block_id[1:])))
            ledger.field_candidate_pages[fn] = sorted({b.page_number for b in blks})
            blocks_out: list[str] = []
            tot_chars = 0
            per_field_cap = 11000 if len(llm_fields) == 1 else 6500
            seed_nids: list[str] = []
            seed_texts: list[str] = []
            seen_nids: set[str] = set()
            for b in blks:
                disp = f"[Page {b.page_number}] {b.text}"
                if blocks_out and tot_chars + len(disp) > per_field_cap:
                    continue
                blocks_out.append(disp)
                tot_chars += len(disp)
                seed_texts.append(b.text)
                if b.node_id:
                    seed_nids.append(b.node_id)
                    seen_nids.add(b.node_id.strip().lower())
            try:
                seen_pre = {_norm_ws(t).lower()[:160] for t in blocks_out}
                neighbors = expand_paragraph_window(
                    doc, blks, clean=clean, radius=int(paragraph_radius or 0),
                    max_extra_chars=min(max(0, int(paragraph_extra_chars or 0)), 2500),
                    skip_pages=skip_set, page_block_index=pg_index, seen_prefixes=seen_pre,
                )
            except Exception:
                neighbors = []
            neighbor_budget = min(max(0, int(paragraph_extra_chars or 0)), 2500)
            for nb in neighbors:
                if tot_chars + len(nb) > per_field_cap + neighbor_budget:
                    break
                blocks_out.append(nb)
                tot_chars += len(nb)
            hop_cap = min(3500, max(1200, 14000 - tot_chars))
            try:
                closure = pull_cross_definition_context(
                    graph, seed_nids, seed_texts, already_ctx="\n".join(blocks_out),
                    query_terms=all_keys, max_chars=hop_cap, max_def_chars=min(2000, hop_cap),
                    seen_node_ids=set(seen_nids), clean=lambda s: s,
                    corpus_graph=corpus_graph, doc_id=doc_id,
                    extra_turns=1 if int(max_reduce_turns or 1) >= 2 else 0, max_depth=2,
                )
            except Exception:
                closure = {"entries": [], "hops": [], "overrides": [], "definitions": []}
            for _, _, h_txt in (closure.get("entries") or []):
                blocks_out.append(h_txt)
            ctx_by_field[fn] = blocks_out
            seeds_by_field[fn] = (list(seed_nids), list(seed_texts), set(seen_nids))
            closure_by_field[fn] = closure if isinstance(closure, dict) else {"entries": []}
            flagged_sorted[fn] = list(blks)
            active_fields.append(f)

        # Group active fields into <= 14k Reduce batches so zero fields crowd out
        batches: list[list[dict]] = []
        cur_batch: list[dict] = []
        cur_chars = 0
        for f in active_fields:
            flen = sum(len(x) for x in ctx_by_field[f["name"]])
            if cur_batch and cur_chars + flen > 14000:
                batches.append(cur_batch)
                cur_batch, cur_chars = [], 0
            cur_batch.append(f)
            cur_chars += flen
        if cur_batch:
            batches.append(cur_batch)

        if batches:
            reduce_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                pending = []
                for batch in batches:
                    if max_cost_usd is not None and tracker.cost_usd >= max_cost_usd:
                        with reduce_lock:
                            ledger.budget_exceeded = True
                        break
                    pending.append(pool.submit(
                        contextvars.copy_context().run,
                        _reduce_field_group,
                        doc,
                        batch,
                        ctx_by_field,
                        results,
                        ledger,
                        chat_fn=chat_fn,
                        ground_fn=ground_fn,
                        field_line_fn=field_line_fn,
                        system_prompt=system_prompt,
                        schema_hint_fn=schema_hint_fn,
                        system_compact=system_compact,
                        schema_hint_compact_fn=schema_hint_compact_fn,
                        compact=compact,
                        tracker=tracker,
                        max_cost_usd=max_cost_usd,
                        reduce_lock=reduce_lock,
                        reconcile=reconcile,
                    ))
                for fut in pending:
                    fut.result()
        if int(max_reduce_turns or 1) >= 2 and not ledger.budget_exceeded:
            miss = [f for f in active_fields if not (results.get(f["name"], {}) or {}).get("grounded")]
            retry_lock = threading.Lock()

            def _retry_field(f: dict) -> None:
                fn = f["name"]
                base_ctx = list(ctx_by_field.get(fn, ()))
                if not base_ctx:
                    return
                seed_nids, seed_texts, seen_nids = seeds_by_field.get(fn, ([], [], set()))
                first_closure = closure_by_field.get(fn, {}) or {}
                new_seeds = [str(n) for _, n, _ in (first_closure.get("entries") or []) if n]
                retry_seeds = list(dict.fromkeys([*seed_nids, *new_seeds]))
                try:
                    seen_all = set(seen_nids or ()) | {s.strip().lower() for s in retry_seeds}
                    extra_closure = pull_cross_definition_context(
                        graph, retry_seeds, seed_texts, already_ctx="\n".join(base_ctx),
                        query_terms=all_keys, max_chars=1500, max_def_chars=1200,
                        seen_node_ids=seen_all, clean=lambda s: s,
                        corpus_graph=corpus_graph, doc_id=doc_id,
                        extra_turns=0, max_depth=3,
                    )
                except Exception:
                    extra_closure = {"entries": []}
                expanded = list(base_ctx)
                seen_exp = {_norm_ws(t).lower()[:160] for t in expanded}
                for _, _, h_txt in (extra_closure.get("entries") or []):
                    ck = _norm_ws(h_txt).lower()[:160]
                    if ck and ck not in seen_exp and sum(len(x) for x in expanded) + len(h_txt) <= 16000:
                        seen_exp.add(ck)
                        expanded.append(h_txt)
                try:
                    outer = expand_paragraph_window(
                        doc, flagged_sorted.get(fn, ()), clean=clean,
                        radius=int(paragraph_radius or 0) + 1, max_extra_chars=1200,
                        skip_pages=skip_set, page_block_index=pg_index, seen_prefixes=seen_exp,
                    )
                except Exception:
                    outer = []
                for nb in outer:
                    if sum(len(x) for x in expanded) + len(nb) > 16000:
                        break
                    expanded.append(nb)
                if len(expanded) <= len(base_ctx):
                    return
                ctx_by_field[fn] = expanded
                try:
                    _reduce_field_group(
                        doc, [f], ctx_by_field, results, ledger, chat_fn=chat_fn,
                        ground_fn=ground_fn, field_line_fn=field_line_fn,
                        system_prompt=system_prompt, schema_hint_fn=schema_hint_fn,
                        system_compact=system_compact,
                        schema_hint_compact_fn=schema_hint_compact_fn, compact=compact,
                        tracker=tracker, max_cost_usd=max_cost_usd, reduce_lock=retry_lock,
                        reconcile=reconcile,
                    )
                except Exception:
                    pass

            # Each retry touches only its own field key; shared results/ledger
            # writes already serialize on retry_lock inside _reduce_field_group.
            retry = [f for f in miss if ctx_by_field.get(f["name"])]
            if retry:
                with ThreadPoolExecutor(max_workers=min(4, len(retry))) as pool:
                    pending = []
                    for f in retry:
                        if max_cost_usd is not None and tracker.cost_usd >= max_cost_usd:
                            with retry_lock:
                                ledger.budget_exceeded = True
                            break
                        pending.append(pool.submit(contextvars.copy_context().run, _retry_field, f))
                    for fut in pending:
                        fut.result()

        # Phase C: Surgical big-tier escalation ONLY for evidence-backed uncertain/ungrounded claims
        if big_model and not ledger.budget_exceeded:
            big_fields: list[dict] = []
            for f in active_fields:
                fn = f["name"]
                synth_stats = {
                    "has_evidence": True,
                    "best_score": 100.0,
                    "sent": len(flagged_by_field[fn]),
                    "head": False,
                    "windows": len(flagged_by_field[fn]),
                }
                if should_escalate_fn(f, results.get(fn, {}), synth_stats):
                    big_fields.append(f)

            if big_fields and (max_cost_usd is None or tracker.cost_usd < max_cost_usd):
                merged_big: list[str] = []
                seen_big: set[str] = set()
                for f in big_fields:
                    for x in ctx_by_field.get(f["name"], ()):
                        if (k := _norm_ws(x).lower()[:160]) not in seen_big:
                            seen_big.add(k)
                            merged_big.append(x)
                if merged_big:
                    ctx_big = "\n\n---\n\n".join(merged_big)
                    user_big = "FIELDS:\n" + "\n".join(field_line_fn(f, False) for f in big_fields)
                    user_big += "\n\nDOCUMENT:\n" + ctx_big
                    try:
                        raw_big = chat_fn(system_prompt, user_big[:100_000], schema_hint_fn(big_fields), model=big_model)
                    except LMError:
                        raw_big = {}
                    if isinstance(raw_big, dict):
                        for f in big_fields:
                            item = raw_big.get(f["name"], {})
                            if isinstance(item, dict) and (res_b := ground_fn(doc, f, item)):
                                res_b["source"] = "llm-big"
                                results[f["name"]] = res_b

        ledger.cost_usd = tracker.cost_usd
    ledger.wall_ms = (time.perf_counter() - t0) * 1000.0
