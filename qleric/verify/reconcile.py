"""Override-DAG reconciliation of co-equal grounded candidates ($0, deterministic)."""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from .. import grounding
from ..documents import Document
from ..layout.graph import (
    _OVERRIDE_DEFER_RE,
    DocumentGraph,
    GraphEdge,
    _canon_bare,
    _canon_nid,
    build_graph,
)
from ..layout.tree import SectionNode, find_node_for_span, iter_nodes
from ..resolve import _claims_conflict


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


_LOCAL_SUPERSEDE_RE = re.compile(
    r"(?i)(?:\bnotwithstanding\s+(?:the\s+)?(?:foregoing|above|preceding)\b|"
    r"\b(?:supersedes?|in\s+lieu\s+of|controls?\s+over|prevails?\s+over)\s+(?:the\s+)?(?:foregoing|above|preceding)\b)"
)


def _build_lineage_map(tree: SectionNode) -> tuple[dict[str, SectionNode], dict[str, list[SectionNode]]]:
    by_canon: dict[str, SectionNode] = {}
    by_id: dict[str, SectionNode] = {}
    for n in iter_nodes(tree):
        by_id[n.id] = n
        if n.id != "root":
            by_canon[_canon_nid(n.id)] = n
    lineages: dict[str, list[SectionNode]] = {}
    for n in iter_nodes(tree):
        if n.id == "root":
            continue
        path: list[SectionNode] = []
        cur: SectionNode | None = n
        while cur is not None and cur.id != "root":
            path.append(cur)
            cur = by_id.get(cur.parent_id) if cur.parent_id else None
        lineages[_canon_nid(n.id)] = path
    return by_canon, lineages


def _candidate_lineage(
    cand: dict[str, Any],
    graph: DocumentGraph,
    by_canon: dict[str, SectionNode],
    lineages: dict[str, list[SectionNode]],
) -> list[SectionNode]:
    verb = str(cand.get("verbatim") or "")
    nodes: list[SectionNode] = []
    nid = cand.get("node_id")
    if isinstance(nid, str) and nid.strip():
        nc = _canon_nid(nid)
        if nc in lineages:
            return lineages[nc]
        if nc in by_canon:
            nodes.append(by_canon[nc])
    found = find_node_for_span(graph.tree, verb)
    if found:
        return found
    pno = cand.get("page_number")
    if isinstance(pno, int) and verb:
        norm_v = _norm_ws(verb).lower()[:80]
        for n in iter_nodes(graph.tree):
            if n.id == "root":
                continue
            if n.page_start <= pno <= n.page_end:
                txt = _norm_ws(f"{n.title}\n{n.body}").lower()
                if norm_v and norm_v[:40] in txt:
                    return lineages.get(_canon_nid(n.id), [n])
    return nodes


def _edge_to_dict(e: GraphEdge) -> dict[str, Any]:
    return {
        "source_id": e.source_id,
        "target_id": e.target_id,
        "kind": e.kind,
        "page_number": e.page_number,
        "verbatim": e.verbatim,
    }


def _direct_override_edges(
    src_lineage: list[SectionNode],
    tgt_lineage: list[SectionNode],
    graph: DocumentGraph,
) -> list[dict[str, Any]]:
    src_canons = {_canon_nid(n.id) for n in src_lineage}
    tgt_canons = {_canon_nid(n.id) for n in tgt_lineage}
    src_bares = {_canon_bare(n.id) for n in src_lineage if _canon_bare(n.id)}

    # 1. Explicit active incoming overrides pointing onto target (or target ancestor)
    for tn in tgt_lineage:
        for key in (_canon_nid(tn.id), _canon_bare(tn.id)):
            if not key:
                continue
            for edge in graph.incoming_overrides.get(key, ()):
                ec = _canon_nid(edge.source_id)
                eb = _canon_bare(edge.source_id)
                if ec in src_canons or (eb and eb in src_bares and ec.split(" ")[0] == next(iter(src_canons), "").split(" ")[0]):
                    return [_edge_to_dict(edge)]

    # 2. Explicit deferral overrides in target outgoing edges ("Subject to Schedule B...")
    for tn in tgt_lineage:
        tc = _canon_nid(tn.id)
        for edge in graph.outgoing.get(tc, ()):
            if edge.kind != "override" or not _OVERRIDE_DEFER_RE.search(edge.verbatim):
                continue
            ec = _canon_nid(edge.target_id)
            if ec in src_canons:
                return [_edge_to_dict(edge)]

    # 3. Any matching outgoing active override edge recorded directly under src_lineage
    for sn in src_lineage:
        sc = _canon_nid(sn.id)
        for edge in graph.outgoing.get(sc, ()):
            if edge.kind != "override" or _OVERRIDE_DEFER_RE.search(edge.verbatim):
                continue
            if _canon_nid(edge.target_id) in tgt_canons:
                return [_edge_to_dict(edge)]
    return []


def _beats(
    cand_b: dict[str, Any],
    lin_b: list[SectionNode],
    cand_a: dict[str, Any],
    lin_a: list[SectionNode],
    graph: DocumentGraph,
    lineages: dict[str, list[SectionNode]],
    doc: Document,
) -> list[dict[str, Any]]:
    """Return override evidence edges if cand_b overrides cand_a, else []."""
    b_canons = {_canon_nid(n.id) for n in lin_b}
    a_canons = {_canon_nid(n.id) for n in lin_a}

    # Rules 1-2: direct override edge
    if not (b_canons & a_canons and len(lin_b) == len(lin_a) and lin_b and lin_a and lin_b[0].id == lin_a[0].id):
        direct = _direct_override_edges(lin_b, lin_a, graph)
        if direct:
            return direct

        # Rule 3: 2-hop transitive override (B -> M -> A)
        if lin_b and lin_a:
            # Find intermediate nodes M overridden by B (or deferred to B)
            mid_nodes: list[SectionNode] = []
            for bn in lin_b:
                bc = _canon_nid(bn.id)
                for edge in graph.outgoing.get(bc, ()):
                    if edge.kind == "override" and not _OVERRIDE_DEFER_RE.search(edge.verbatim):
                        mc = _canon_nid(edge.target_id)
                        mn = graph.nodes_by_canon.get(mc)
                        if mn is not None:
                            mid_nodes.append(mn)
            for mn in mid_nodes:
                mlin = lineages.get(_canon_nid(mn.id), [mn])
                if not (_canon_nid(mn.id) in a_canons or _canon_nid(mn.id) in b_canons):
                    e1 = _direct_override_edges(lin_b, mlin, graph)
                    e2 = _direct_override_edges(mlin, lin_a, graph)
                    if e1 and e2:
                        return e1 + e2

    # Rule 4: global override ("Notwithstanding anything to the contrary herein")
    global_by_canon = {_canon_nid(gid): (gid, gpg, gv) for gid, gpg, gv in graph.global_overrides}
    b_globals = [global_by_canon[_canon_nid(n.id)] for n in lin_b if _canon_nid(n.id) in global_by_canon]
    a_globals = [global_by_canon[_canon_nid(n.id)] for n in lin_a if _canon_nid(n.id) in global_by_canon]
    if b_globals and not a_globals and not _direct_override_edges(lin_a, lin_b, graph):
        gid, gpg, gv = b_globals[0]
        tgt_id = lin_a[0].id if lin_a else f"Page {cand_a.get('page_number', 1)}"
        return [{
            "source_id": gid,
            "target_id": tgt_id,
            "kind": "global_override",
            "page_number": gpg,
            "verbatim": gv,
        }]

    # Rule 5: intra-section / sequential "Notwithstanding the foregoing..."
    vb = str(cand_b.get("verbatim") or "")
    va = str(cand_a.get("verbatim") or "")
    if _LOCAL_SUPERSEDE_RE.search(vb) and not _LOCAL_SUPERSEDE_RE.search(va):
        same_sec = bool(lin_a and lin_b and lin_a[0].id == lin_b[0].id)
        pa, pb = cand_a.get("page_number"), cand_b.get("page_number")
        if same_sec or (isinstance(pa, int) and isinstance(pb, int) and pa == pb):
            if _appears_after(doc, va, pa, vb, pb):
                src_id = lin_b[0].id if lin_b else f"Page {pb or 1}"
                tgt_id = lin_a[0].id if lin_a else f"Page {pa or 1}"
                return [{
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "kind": "local_override",
                    "page_number": pb or pa or 1,
                    "verbatim": _norm_ws(vb)[:240],
                }]
    return []


def _appears_after(doc: Document, va: str, pa: int | None, vb: str, pb: int | None) -> bool:
    if isinstance(pa, int) and isinstance(pb, int) and pb != pa:
        return pb > pa
    if isinstance(pa, int) and 1 <= pa <= len(doc.pages):
        txt = grounding.normalize_text_for_matching(doc.pages[pa - 1].text)
        na = grounding.normalize_text_for_matching(va)
        nb = grounding.normalize_text_for_matching(vb)
        ia = txt.find(na)
        ib = txt.find(nb)
        if ia >= 0 and ib >= 0:
            return ib > ia
    return False


def _clean_cand(c: dict[str, Any]) -> dict[str, Any]:
    out = {
        "value": c.get("value"),
        "verbatim": c.get("verbatim"),
        "page_number": c.get("page_number"),
    }
    if c.get("node_id"):
        out["node_id"] = c["node_id"]
    if c.get("source"):
        out["source"] = c["source"]
    if c.get("bbox"):
        out["bbox"] = c["bbox"]
    return out


def reconcile_candidates(
    doc: Document,
    field: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    *,
    graph: DocumentGraph | None = None,
    deep_nli: bool = False,
    comparator: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    """Reconcile multiple grounded candidates for one field via override DAG or co-equal conflict."""
    grounded_cands: list[dict[str, Any]] = []
    seen_keys: set[tuple[int | None, str, str]] = set()
    for raw_c in candidates:
        if not isinstance(raw_c, dict):
            continue
        val = raw_c.get("value")
        verb = str(raw_c.get("verbatim") or "").strip()
        if val is None or not verb:
            continue
        pno = raw_c.get("page_number")
        loc = None
        if isinstance(pno, int) and 1 <= pno <= len(doc.pages):
            loc = grounding.locate(verb, [doc.pages[pno - 1]], exact=True, ocr_tolerant=True)
        if not loc:
            loc = grounding.locate(verb, doc.pages, exact=True, ocr_tolerant=True)
        if not loc:
            continue
        pg = loc["page_number"]
        key = (pg, grounding.normalize_text_for_matching(verb), _norm_ws(str(val)).lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        item = dict(raw_c)
        item["page_number"] = pg
        item["grounded"] = True
        grounded_cands.append(item)

    if not grounded_cands:
        return {"status": "empty", "conflict": False, "alternatives": [], "chain": [], "superseded": [], "override_edges": []}
    if len(grounded_cands) == 1:
        return {
            "status": "single",
            "conflict": False,
            "winner": grounded_cands[0],
            "alternatives": [],
            "chain": [],
            "superseded": [],
            "override_edges": [],
        }

    g = graph or build_graph(doc)
    by_canon, lineages = _build_lineage_map(g.tree)
    cand_lins = [_candidate_lineage(c, g, by_canon, lineages) for c in grounded_cands]

    n = len(grounded_cands)
    beats_mat: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ev = _beats(grounded_cands[i], cand_lins[i], grounded_cands[j], cand_lins[j], g, lineages, doc)
            if ev:
                beats_mat[(i, j)] = ev

    beaten_indices: set[int] = set()
    override_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    superseded_indices: list[int] = []
    active_winners: set[int] = set()

    for j in range(n):
        beaters = [i for i in range(n) if i != j and (i, j) in beats_mat and (j, i) not in beats_mat]
        if beaters:
            beaten_indices.add(j)
            superseded_indices.append(j)
            for bi in beaters:
                active_winners.add(bi)
                for ed in beats_mat[(bi, j)]:
                    ek = (ed["source_id"], ed["target_id"], ed["kind"])
                    if ek not in seen_edges:
                        seen_edges.add(ek)
                        override_edges.append(ed)

    survivors = [i for i in range(n) if i not in beaten_indices]
    if not survivors:
        survivors = list(range(n))

    is_section = bool(field.get("section"))
    cmp_fn = comparator
    if cmp_fn is None and deep_nli:
        from ..resolve import _llm_nli_comparator
        cmp_fn = _llm_nli_comparator
    topic = str(field.get("hint") or field.get("name") or "")

    # Check pairwise conflict among undefeated survivors
    for ia in range(len(survivors)):
        for ib in range(ia + 1, len(survivors)):
            sa = grounded_cands[survivors[ia]]
            sb = grounded_cands[survivors[ib]]
            conflict = _claims_conflict(sa, sb, is_section=is_section)
            if not conflict and cmp_fn is not None and is_section:
                try:
                    verdict = cmp_fn(topic, str(sa.get("verbatim") or ""), str(sb.get("verbatim") or ""))
                    conflict = str(verdict).strip().lower() == "contradiction"
                except Exception:
                    conflict = False
            if conflict:
                return {
                    "status": "conflict",
                    "conflict": True,
                    "value": None,
                    "grounded": False,
                    "alternatives": [_clean_cand(sa), _clean_cand(sb)],
                    "superseded": [grounded_cands[k].get("value") for k in superseded_indices if grounded_cands[k].get("value") is not None],
                    "override_edges": override_edges,
                    "chain": [],
                    "note": "conflicting co-equal grounded claims: abstained",
                }

    # No co-equal conflict among survivors: select operative winner
    ranked_survivors = sorted(
        survivors,
        key=lambda idx: (
            0 if idx in active_winners else 1,
            0 if grounded_cands[idx].get("confidence") == "high" else 1,
            grounded_cands[idx].get("page_number") or 10**6,
        ),
    )
    win_idx = ranked_survivors[0]
    winner = dict(grounded_cands[win_idx])
    superseded_ordered = sorted(
        [grounded_cands[k] for k in superseded_indices],
        key=lambda c: (c.get("page_number") or 0),
    )
    chain: list[dict[str, Any]] = []
    sup_vals: list[Any] = []
    if override_edges:
        chain = [_clean_cand(s) for s in superseded_ordered] + [_clean_cand(winner)]
        sup_vals = [s.get("value") for s in superseded_ordered if s.get("value") is not None]

    return {
        "status": "override" if override_edges else "consistent",
        "conflict": False,
        "winner": winner,
        "alternatives": [],
        "chain": chain,
        "superseded": sup_vals,
        "override_edges": override_edges,
    }
