"""Clause-targeted retrieval: keyword windows per field, not the full dump.

Pluckable: stdlib only. The fuzzy scorer is injected by the caller;
the default is an exact-overlap scorer (same shape as local.score's
no-fuzz fallback). No packs, no LLM, no CUAD in here.
"""
from __future__ import annotations

import re as _re


_RE_WORDS = _re.compile(r"[A-Za-z]{4,}")
_RE_MONEY = _re.compile(r"\$[\d,]+|\b\d{1,3}(?:,\d{3})+\b")
_RE_STEMS = _re.compile(r"[a-z]{4,}")
_TOC_RE = _re.compile(r"table\s+of\s+contents", _re.IGNORECASE)


def re_words(s: str) -> list[str]:
    return _RE_WORDS.findall(s)


def _compose_cleaners(llm_fields: list[dict]):
    """Compose unique field-supplied `clean_context` hooks, or identity if none."""
    cleaners = []
    for f in llm_fields:
        fn = f.get("clean_context")
        if callable(fn) and fn not in cleaners:
            cleaners.append(fn)
    if not cleaners:
        return lambda t: t
    if len(cleaners) == 1:
        return cleaners[0]

    def _run(t: str) -> str:
        for fn in cleaners:
            t = fn(t)
        return t

    return _run


def _exact_score(span: str, anchors: list[str]) -> float:
    """Isolated default: exact word-overlap, no fuzzy lib needed."""
    words = set(span.lower().split())
    return max((len(set(a.lower().split()) & words) / max(len(a.split()), 1)
                for a in anchors), default=0.0) * 100


def _figures(text: str) -> int:
    """Money-figure density: $ amounts and comma-grouped runs. Years, section
    numbers, and URL digits don't count (running header stamps would swamp
    every window otherwise)."""
    return len(_money_figures(text))


def _money_figures(text: str) -> list[str]:
    """Distinct money-figure strings in a window (normalized, order-free)."""
    return sorted({m.replace("$", "").replace(",", "")
                   for m in _RE_MONEY.findall(text)})


def _setfreq(figs: list[str], poolsets: dict[tuple[str, ...], int]) -> int:
    """How many pool windows share exactly this figure-set (zone density)."""
    return poolsets.get(tuple(figs), 0)


def _snap(text: str, lo: int, hi: int, max_extra: int = 120, max_back: int = 500) -> tuple[int, int]:
    """Snap a window backward to its clause/sentence start and forward to sentence end.

    Tiling/overlap radii cut mid-word and mid-sentence; models then copy the
    fragment and miss opening conditions. Backward snapping recovers up to
    `max_back` chars to the preceding paragraph or sentence boundary so opening
    80+ chars of clauses remain intact without inflating budget.
    """
    lo = max(0, lo)
    hi = min(len(text), hi)
    # Snap lo backward to preceding sentence/paragraph boundary within max_back
    search_lo = max(0, lo - max_back)
    snap_lo = lo
    if lo > 0:
        para_idx = text.rfind("\n\n", search_lo, lo)
        best_bound = para_idx + 2 if para_idx >= 0 else -1
        for m in _re.finditer(r"(?:[.!?]|\n)\s+(?=[A-Z0-9(\"“])", text[search_lo:lo]):
            pos = search_lo + m.end()
            if pos > best_bound:
                best_bound = pos
        if best_bound >= search_lo:
            snap_lo = best_bound
        else:
            while snap_lo > 0 and (text[snap_lo - 1].isalnum() or text[snap_lo - 1] in "-/"):
                snap_lo -= 1
    lo = snap_lo
    while hi < len(text) and (text[hi].isalnum() or text[hi] in "-/"):
        hi += 1
    end = hi
    while end < min(len(text), hi + max_extra) and text[end] not in ".!?":
        end += 1
    if end < len(text) and text[end] in ".!?":
        hi = end + 1
    return lo, hi


def _window_page(disp: str) -> int | None:
    if disp.startswith("[Page "):
        rest = disp[6:]
        num = rest.split(" ", 1)[0].rstrip("]")
        if num.isdigit():
            return int(num)
    return None


def _body_words(disp: str) -> frozenset[str]:
    body = disp.split("]", 1)[1] if disp.startswith("[") and "]" in disp else disp
    return frozenset(_re.findall(r"[a-z0-9]{3,}", body.lower()))


def _is_near_dup(wset: frozenset[str], body_low: str, existing: list[tuple[frozenset[str], str]], thresh: float = 0.72) -> bool:
    if not wset or not existing:
        return False
    for ewset, ebody_low in existing:
        if body_low and ebody_low:
            if body_low in ebody_low or (len(ebody_low) >= 80 and ebody_low in body_low):
                return True
        if not ewset:
            continue
        inter = len(wset & ewset)
        union = len(wset) + len(ewset) - inter
        if union > 0 and (inter / union) >= thresh:
            return True
    return False


def _targeted_context(doc, llm_fields: list[dict], budget: int = 12000,
                      clean=None, scorer=None, radius: int = 600, snap: bool = False,
                      fair: bool = False, structural: bool | None = None,
                      reranker=None) -> tuple[str, dict]:
    """Clause-targeted retrieval: structural/keyword windows per field, not the full dump.

    Returns (context, stats). Stats ride in meta.retrieval; no module globals,
    so threaded servers can't cross-talk. `scorer` defaults to the exact
    overlap above; production injects the fuzzy span scorer. `radius` is the
    char window around each keyword hit (600 default; the LLM pass uses 300
    to pack more zones into the fixed budget).
    """
    if clean is None:
        clean = _compose_cleaners(llm_fields)
    if scorer is None:
        scorer = _exact_score
    use_structural = (structural is True) or (structural is None and (snap or fair))
    cleaned_pages = [(page.number, clean(page.text))
                     for page in doc.pages if not page.sparse]
    windows: list[tuple[float, str, str]] = []  # (score, field, text)
    by_field: dict[str, list[tuple[float, str, str]]] = {}
    per_field: dict[str, dict] = {}
    node_id_of: dict[str, str] = {}

    sec_tree = None
    bm25_idx = None
    struct_units: list[tuple[int, str, str, str, bool]] = []  # (pno, disp, plain_low, title_low, is_sec)
    table_wins_by_field: dict[str, list[str]] = {}
    if use_structural:
        from .hybrid import BM25PlusIndex, rerank_candidates
        from .structural import _chunk_text_clean, build_section_units, format_stitched_tables

        sec_chunk_limit = 650 if (len(llm_fields) >= 6 or (len(llm_fields) == 1 and len(cleaned_pages) > 6)) else (850 if len(llm_fields) > 1 else 1000)
        sec_tree, raw_sec_units = build_section_units(doc, clean, toc_re=_TOC_RE, max_chunk_chars=sec_chunk_limit)
        covered_chars_by_page: dict[int, int] = {}
        raw_plains: list[str] = []
        raw_titles: list[str] = []
        for pno, nid, disp, plain, title_low in raw_sec_units:
            node_id_of[disp] = nid
            covered_chars_by_page[pno] = covered_chars_by_page.get(pno, 0) + len(plain)
            struct_units.append((pno, disp, plain.lower(), title_low, True))
            raw_plains.append(plain)
            raw_titles.append(title_low)

        # Page-paragraph fallback for pages lacking SectionNode coverage (slide decks, prose reports)
        for pno, ctext in cleaned_pages:
            norm_len = len(" ".join(ctext.split()))
            if norm_len == 0 or covered_chars_by_page.get(pno, 0) >= 0.5 * norm_len:
                continue
            for ch in _chunk_text_clean(ctext, max_len=sec_chunk_limit):
                ch_norm = " ".join(ch.split())
                if not ch_norm or (_TOC_RE.search(ch_norm) and len(ch_norm) < 400):
                    continue
                disp = f"[Page {pno}] {ch_norm}"
                struct_units.append((pno, disp, ch_norm.lower(), "", False))
                raw_plains.append(ch_norm)
                raw_titles.append("")

        bm25_idx = BM25PlusIndex(raw_plains, titles=raw_titles) if raw_plains else BM25PlusIndex([t for _, t in cleaned_pages])

        if getattr(doc, "tables", None):
            keys_map = {
                f["name"]: (f.get("retrieve") or [w for w in re_words(f.get("hint", "")) if len(w) > 3])
                for f in llm_fields
                if not f.get("nopick")
            }
            table_wins_by_field = format_stitched_tables(
                doc, clean, keys_map, budget=min(1400, max(700, budget // 4))
            )

    for f in llm_fields:
        fname = f["name"]
        keys = f.get("retrieve") or [w for w in re_words(f.get("hint", "")) if len(w) > 3]
        hits = 0
        fwins: list[tuple[float, str, str]] = []
        by_field[fname] = fwins
        if f.get("nopick") or not keys:
            per_field[fname] = {"keys": len(keys), "windows": 0, "_keys": keys}
            continue
        r = f.get("radius", radius)
        flat_cands: list[tuple[float, str, int, str]] = []  # (score, disp, pnum, raw_seg_low)
        if f.get("overlap"):
            # Figure-answer fields whose evidence spans sentences: center
            # a window on EVERY key match instead of tiling, so a midpoint
            # window carrying both figures exists. Unflagged fields keep
            # tiling (single-field order byte-identical).
            key_res = [_re.compile(_re.escape(k), _re.IGNORECASE) for k in keys]
            for pnum, text in cleaned_pages:
                n = len(text)
                for kr in key_res:
                    for m in kr.finditer(text):
                        lo, hi = m.start() - r, m.end() + r
                        if snap or use_structural:
                            lo, hi = _snap(text, lo, hi)
                        seg = " ".join(text[max(0, lo):min(n, hi)].split())
                        if _TOC_RE.search(seg):
                            continue  # contents page: titles, never operative evidence
                        s = scorer(seg, keys)
                        disp = f"[Page {pnum}] {seg}"
                        flat_cands.append((s, disp, pnum, seg.lower()))
        else:
            kw_re = _re.compile("|".join(map(_re.escape, keys)), _re.IGNORECASE)
            max_klen = max((len(k) for k in keys), default=0)
            for pnum, text in cleaned_pages:
                pos = 0
                n = len(text)
                while pos < n:
                    m = kw_re.search(text, pos)
                    if not m:
                        break
                    lo = max(pos, m.start() - r)
                    limit = min(n, lo + r)
                    endcap = min(n, limit + max_klen)
                    best_m = m
                    idx = m.start() + 1
                    while idx <= limit:
                        m2 = kw_re.search(text, idx, endcap)
                        if not m2 or m2.start() > limit:
                            break
                        best_m = m2
                        idx = m2.start() + 1
                    hi = min(n, best_m.end() + r)
                    pos = hi if hi > pos else pos + 1
                    if snap or use_structural:
                        lo, hi = _snap(text, lo, hi)
                    seg = " ".join(text[lo:hi].split())
                    if _TOC_RE.search(seg):
                        continue  # contents page: titles, never operative evidence
                    s = scorer(seg, keys)  # same ranker family as span verdicts (raw counts overrank stuffing)
                    disp = f"[Page {pnum}] {seg}"
                    flat_cands.append((s, disp, pnum, seg.lower()))

        if use_structural:
            field_pool: list[tuple[float, str, bool, int, str]] = []  # (score, disp, exact, pno, body_low)
            if struct_units and bm25_idx is not None:
                bm_scores = bm25_idx.score_query(keys)
                for idx_u, (s_bm, exact_flag) in enumerate(bm_scores):
                    if s_bm <= 0.0:
                        continue
                    pno, sdisp, splain_low, _, is_sec = struct_units[idx_u]
                    if is_sec:
                        s_bm *= 1.06
                    field_pool.append((s_bm, sdisp, exact_flag, pno, splain_low))
            for tdisp in table_wins_by_field.get(fname, ()):
                s_tbl, tbl_exact = bm25_idx.score_external(tdisp, keys) if bm25_idx is not None else (scorer(tdisp, keys), False)
                if s_tbl > 0.0:
                    tpno = _window_page(tdisp) or 0
                    field_pool.append((s_tbl * 1.05, tdisp, tbl_exact, tpno, tdisp.lower()))
            for _, fdisp, fpno, fplain_low in flat_cands:
                s_bm, f_exact = bm25_idx.score_external(fplain_low, keys) if bm25_idx is not None else (scorer(fplain_low, keys), False)
                if s_bm > 0.0:
                    field_pool.append((s_bm, fdisp, f_exact, fpno, fplain_low))

            # Deduplicate near-identical windows on the same page before reranking
            field_pool.sort(key=lambda it: -it[0])
            deduped_items: list[tuple[float, str, str, bool]] = []
            seen_on_page: dict[int, list[tuple[frozenset[str], str]]] = {}
            max_per_page = 2 if (len(cleaned_pages) > 5 and len(llm_fields) == 1) else 100
            for s_item, disp_item, ex_flag, pno_item, body_low in field_pool:
                page_seen = seen_on_page.setdefault(pno_item, [])
                if len(page_seen) >= max_per_page:
                    continue
                wset = _body_words(disp_item)
                if _is_near_dup(wset, body_low, page_seen, thresh=0.72):
                    continue
                page_seen.append((wset, body_low))
                deduped_items.append((s_item, fname, disp_item, ex_flag))
                if len(deduped_items) >= 80:
                    break

            if reranker is not None and deduped_items:
                hint_txt = str(f.get("hint") or "").strip()
                kw_txt = " ".join(keys)
                q_str = (f"{hint_txt} {kw_txt}".strip() if hint_txt else kw_txt)[:240]
                final_items = rerank_candidates(q_str, deduped_items, reranker, max_rerank=30, timeout_ms=150.0)
            else:
                final_items = [(s_it, fn_it, disp_it) for s_it, fn_it, disp_it, _ in deduped_items]

            for item in final_items:
                windows.append(item)
                fwins.append(item)
                hits += 1
        else:
            for s_f, fdisp, _, _ in flat_cands:
                item = (s_f, fname, fdisp)
                windows.append(item)
                fwins.append(item)
                hits += 1
        per_field[fname] = {"keys": len(keys), "windows": hits, "_keys": keys}
    windows.sort(reverse=True)
    for fwins in by_field.values():
        fwins.sort(reverse=True)
    # Field-fair quotas: quota selection is unchanged (best window per field
    # per key); only the cross-field order moves from field-major to
    # coverage-greedy. Each step emits the pick covering the most not-yet-
    # covered fields (ties: score, then field order), because one clause zone
    # routinely carries several fields' anchors while round 0 alone can exceed
    # the budget. A window covers a field only on specific evidence: >=2
    # distinct keys or a multi-word key. A bare single-word mention must not
    # credit unrelated fields, or the real section window gets starved.
    # skip the greedy pass and emit byte-identical order to the old code
    # (quota picks in key order, then score-desc leftovers).
    keys_of: dict[str, list[str]] = {f["name"]: per_field[f["name"]].pop("_keys")
                                     for f in llm_fields}
    keys_low: dict[str, list[tuple[str, bool]]] = {
        name: [(k.lower(), " " in k) for k in ks]
        for name, ks in keys_of.items()
    }
    low_of: dict[str, str] = {}

    def _low(s: str) -> str:
        res = low_of.get(s)
        if res is None:
            res = s.lower()
            low_of[s] = res
        return res

    def _specific(name: str, text_low: str) -> bool:
        cnt = 0
        for kl, is_multi in keys_low[name]:
            if kl in text_low:
                if is_multi:
                    return True
                cnt += 1
                if cnt >= 2:
                    return True
        return False

    margin_of: dict[str, float] = {}
    for name, fw in by_field.items():
        if len(fw) <= 1:
            margin_of[name] = 1.0
        else:
            margin_of[name] = (fw[0][0] - fw[1][0]) / max(fw[0][0], 1e-6)

    quota: dict[str, list[tuple[float, str, str]]] = {}
    for f in llm_fields:
        fname = f["name"]
        picks = []
        if f.get("nopick"):
            # Cover-readable fields: share context windows without consuming dedicated picks.
            quota[fname] = picks
            continue
        fwins = by_field[fname]
        fkeys_low = keys_low[fname]
        if f.get("prefer_figures") or f.get("substance_key"):
            # Figure/state-answer fields race a single substance window, not
            # per-key bests (a bare mention outscores the substance and crowds
            # it out of the budget). Figure fields take the most figure-dense
            # specific window; substance_key fields take the best window
            # carrying that phrase. Either way the field is satisfied only by
            # its own window, never by family sharing (a mention is not the
            # answer).
            pool = {w[2]: w for kl, _ in fkeys_low for w in fwins
                    if kl in _low(w[2]) and _specific(fname, _low(w[2]))}
            if f.get("substance_key"):
                sk_low = f["substance_key"].lower()
                pool = {t: w for t, w in pool.items() if sk_low in _low(t)}
            want = max(1, int(f.get("picks", 1) or 1))
            if pool:
                if f.get("prefer_figures"):
                    figs_of = {t: tuple(_money_figures(t)) for t in pool}
                    poolsets: dict[tuple[str, ...], int] = {}
                    for key in figs_of.values():
                        poolsets[key] = poolsets.get(key, 0) + 1
                    ranked = sorted(pool.values(),
                                    key=lambda w: (len(figs_of[w[2]]),
                                                   poolsets.get(figs_of[w[2]], 0),
                                                   len(figs_of[w[2]]), -len(w[2]), w[0]),
                                    reverse=True)
                    seen_sets: set[tuple[str, ...]] = set()
                    for w in ranked:
                        if len(picks) >= want:
                            break
                        key = figs_of[w[2]]
                        if key in seen_sets:
                            continue  # prefer a window carrying different figures
                        picks.append(w)
                        seen_sets.add(key)
                    for w in ranked:  # backfill: same-set window beats no window
                        if len(picks) >= want:
                            break
                        if all(w[2] != p[2] for p in picks):
                            picks.append(w)
                else:
                    picks.append(max(pool.values(), key=lambda w: w[0]))
                    if want > 1:
                        taken = {p[2] for p in picks}
                        extra = [w for w in fwins
                                 if w[2] not in taken and _specific(fname, _low(w[2]))]
                        picks.extend(extra[:want - len(picks)])
            if use_structural and len(llm_fields) > 1 and picks and len(picks) < 2:
                # Pair figure/substance pick with top distinct BM25+ operative window.
                taken = {p[2] for p in picks}
                p_meta = [(_window_page(p[2]), _body_words(p[2])) for p in picks]
                for w in fwins:
                    if w[2] in taken:
                        continue
                    wp = _window_page(w[2])
                    ww = _body_words(w[2])
                    if any(wp is not None and pp == wp and ww and pw and (len(ww & pw) / max(len(ww | pw), 1)) >= 0.55 for pp, pw in p_meta):
                        continue
                    picks.append(w)
                    break
        if not picks:
            if use_structural and len(llm_fields) > 1 and fwins:
                # Adaptive score-margin budgeting: very sharp hits donate surplus without starving secondary clauses.
                m_val = margin_of.get(fname, 0.0)
                max_q = 1 if m_val >= 0.55 else (3 if m_val < 0.25 else 2)
                picked_meta: list[tuple[int | None, frozenset[str]]] = []
                for w in fwins:
                    wp = _window_page(w[2])
                    ww = _body_words(w[2])
                    distinct = True
                    for pp, pw in picked_meta:
                        if wp is not None and pp == wp and ww and pw:
                            inter = len(ww & pw)
                            union = len(ww) + len(pw) - inter
                            if union > 0 and (inter / union) >= 0.55:
                                distinct = False
                                break
                    if not distinct and picks:
                        continue
                    picks.append(w)
                    picked_meta.append((wp, ww))
                    if len(picks) >= max_q:
                        break
            elif use_structural and len(llm_fields) == 1:
                picks = []
            else:
                for kl, _ in fkeys_low:
                    best_k = next((w for w in fwins if kl in _low(w[2])), None)
                    if best_k is not None:
                        picks.append(best_k)
        quota[fname] = picks


    def _stems(name: str) -> set[str]:
        return {w[:5] for kl, _ in keys_low[name] for w in _RE_STEMS.findall(kl)}
    _fam = {f["name"]: _stems(f["name"]) for f in llm_fields}


    def _related(a: str, b: str) -> bool:
        # Sharing is legitimate within a clause family (shared vocabulary:
        # windows in the same section serve related fields); across families a
        # shared keyword is a decoy and must not satisfy an unrelated field.
        return a == b or bool(_fam[a] & _fam[b])
    # Which quota windows can evidence each field: specific match from a
    # related family's window. Fields with no such window anywhere (bare names
    # that live only on the cover page) are head-served, never starved.
    origins: dict[str, set[str]] = {}
    for f in llm_fields:
        for _, _, w in quota[f["name"]]:
            origins.setdefault(w, set()).add(f["name"])
    coverable: dict[str, set[str]] = {f["name"]: set() for f in llm_fields}
    for w, fams in origins.items():
        wl = _low(w)
        for name in keys_of:
            if _specific(name, wl) and any(_related(o, name) for o in fams):
                coverable[name].add(w)
    need = {name: 1.0 / len(ws) if ws else 0.0 for name, ws in coverable.items()}
    flagged = {f["name"] for f in llm_fields
               if f.get("prefer_figures") or f.get("substance_key")}
    cover_of = {}
    for w, fams in origins.items():
        wl = _low(w)
        # Substance-answer fields (figure caps/baskets, limitation sentences)
        # are never share-covered: a family window carrying the topic rarely
        # carries the exact figures or sentence, so only their own substance
        # window satisfies them.
        cover_of[w] = {name for name in keys_of if name not in flagged
                       and _specific(name, wl) and any(_related(o, name) for o in fams)}
    ordered, _seen = [], set()
    if len(llm_fields) == 1:
        for pick in quota[llm_fields[0]["name"]]:
            if pick[2] not in _seen:
                _seen.add(pick[2])
                ordered.append(pick)
        if use_structural:
            # Page-diverse round-robin over ranked BM25+ candidates so high-TF pages can't monopolize budget.
            single_wins = by_field[llm_fields[0]["name"]]
            buckets_by_page: dict[int | None, list[tuple[float, str, str]]] = {}
            for w in single_wins:
                if w[2] in _seen:
                    continue
                buckets_by_page.setdefault(_window_page(w[2]), []).append(w)
            idx_r = 0
            while True:
                added_any = False
                for p_bucket in buckets_by_page.values():
                    if idx_r < len(p_bucket):
                        w = p_bucket[idx_r]
                        if w[2] not in _seen:
                            _seen.add(w[2])
                            ordered.append(w)
                        added_any = True
                if not added_any:
                    break
                idx_r += 1
    else:
        covered: set[str] = {name for name, ws in coverable.items() if not ws}
        if fair:
            # Round 0: every field's top pick ships first -> 0 starved fields.
            for i, f in enumerate(llm_fields):
                for pick in quota[f["name"]][:1]:
                    if pick[2] in _seen:
                        continue
                    _seen.add(pick[2])
                    ordered.append(pick)
                    covered |= cover_of[pick[2]]
                    if f["name"] in flagged:
                        covered.add(f["name"])
            if use_structural:
                # Round 1 (adaptive): ambiguous/low-margin fields get their 2nd distinct pick before extra surplus.
                round1 = [
                    (i, quota[f["name"]][1])
                    for i, f in enumerate(llm_fields)
                    if len(quota[f["name"]]) > 1 and quota[f["name"]][1][2] not in _seen
                ]
                round1.sort(key=lambda ip: (0 if margin_of.get(llm_fields[ip[0]]["name"], 1.0) < 0.35 else 1, -ip[1][0], ip[0]))
                for i, pick in round1:
                    if pick[2] in _seen:
                        continue
                    _seen.add(pick[2])
                    ordered.append(pick)
                    covered |= cover_of[pick[2]]
                    if llm_fields[i]["name"] in flagged:
                        covered.add(llm_fields[i]["name"])
        pending = [(i, pick) for i, f in enumerate(llm_fields)
                   for pick in quota[f["name"]] if pick[2] not in _seen]
        # Rarest evidence first: a zone only one field can use (transfer-tax
        # section) outranks a zone dozens of windows cover (Article IX). A
        # flagged field's own pick carries its full need until ordered.
        while pending:
            def _value(i_pick) -> tuple[float, float, int]:
                i, p = i_pick
                own = llm_fields[i]["name"]
                v = sum(need[n] for n in cover_of[p[2]] - covered)
                if own in flagged and own not in covered:
                    v += need[own]
                return (v, p[0], -i)
            i_pick, pick = max(pending, key=_value)
            pending = [(i, p) for i, p in pending if p[2] != pick[2]]
            covered |= cover_of[pick[2]]
            if llm_fields[i_pick]["name"] in flagged:
                covered.add(llm_fields[i_pick]["name"])
            if pick[2] not in _seen:
                _seen.add(pick[2])
                ordered.append(pick)
    # Tail, rarest-zone first: leftover windows ordered by their own field's
    # need (a zone only its field can use outranks a third window for an
    # already-tagged field), then score. Zones for shared-covered fields beat
    # high-score filler this way. Single-field order unchanged (need is moot
    # with one family, and the stable sort preserves score-desc order).
    if use_structural and len(llm_fields) > 1:
        tail = sorted(
            (w for w in windows if w[2] not in _seen),
            key=lambda w: (-need[w[1]], 0 if margin_of.get(w[1], 1.0) < 0.25 else 1, -w[0]),
        )
    else:
        tail = sorted((w for w in windows if w[2] not in _seen),
                      key=lambda w: (-need[w[1]], -w[0]))
    for w in tail:
        _seen.add(w[2])
        ordered.append(w)
    out, total, used = [], 0, {}
    emitted_fams: set[str] = set()
    emitted_by_page: dict[int, list[tuple[frozenset[str], str]]] = {}
    first_fit = len(llm_fields) > 1
    for score, name, w in ordered:
        if total + len(w) > budget:
            if not first_fit:
                break
            continue  # multi-field first-fit: a smaller later window may pack
        if use_structural and first_fit and used.get(name, 0) > 0:
            wp = _window_page(w)
            if wp is not None:
                ww = _body_words(w)
                wl = _low(w)
                if _is_near_dup(ww, wl, emitted_by_page.get(wp, []), thresh=0.75):
                    continue
        out.append(w)
        total += len(w)
        used[name] = used.get(name, 0) + 1
        emitted_fams.add(name)
        if use_structural and first_fit:
            wp = _window_page(w)
            if wp is not None:
                emitted_by_page.setdefault(wp, []).append((_body_words(w), _low(w)))
    emitted = "\n".join(out).lower()

    def _covered(name: str) -> bool:
        # Tagged emission, or the field's specific evidence already rides in
        # context via a related family's shared window.
        if used.get(name, 0) > 0:
            return True
        return _specific(name, emitted) and any(
            _related(o, name) for o in emitted_fams)
    # Coverage repair: a field with no tagged window and no specific evidence
    # in context is still starved — offer its best candidates first.
    # Skip-don't-break: a smaller fitting window still helps. Single-field
    # calls always emit above, so this pass is a no-op for them. Fields with
    # no coverable window anywhere skip repair: the shared head is their best
    # evidence (bare cover-page names), and a tagged decoy would only displace
    # it.
    for f in llm_fields:
        name = f["name"]
        if _covered(name) or not coverable[name]:
            continue
        for w in by_field[name]:
            if w[2] in emitted:
                continue
            if total + len(w[2]) > budget:
                continue
            out.append(w[2])
            total += len(w[2])
            used[name] = used.get(name, 0) + 1
            emitted += "\n" + _low(w[2])
            emitted_fams.add(name)
            break
    # One shared letterhead fallback: bare names live in the page-1 head zone,
    # but it carries no clause evidence, so starved fields share a single copy
    # instead of each duplicating it outside the budget.
    pre = {f["name"]: _covered(f["name"]) for f in llm_fields}
    needy = [name for name, cov in pre.items() if not cov]
    head_only: set[str] = set()
    if needy and cleaned_pages:
        pnum, ctext = cleaned_pages[0]
        head = " ".join(ctext.split()[:120])
        out.append(f"[Page {pnum} head] {head}")
        head_only.update(needy)
        for name in needy:
            used[name] = used.get(name, 0) + 1
    # Dependency DAG closure (incoming overrides, outgoing xrefs, rare definitions) capped at <= 25% of budget
    hop_ids: list[str] = []
    override_ids: list[str] = []
    def_terms: list[str] = []
    ext_gaps_out: list[dict] = []
    if use_structural and sec_tree is not None and out:
        from ..layout.graph import _canon_bare, _canon_nid, build_graph, expand_dependency_closure

        graph = build_graph(doc, tree=sec_tree)
        ext_gaps_out = [g.to_dict() for g in graph.external_gaps]
        emitted_ids = {node_id_of[w].strip().lower() for w in out if w in node_id_of}
        seed_ids = [node_id_of[w] for w in out if w in node_id_of]
        hop_sources = [quota[f["name"]][0][2] for f in llm_fields if quota.get(f["name"])]
        if not hop_sources:
            hop_sources = out[: max(1, len(llm_fields))]

        def _has_seed_override() -> bool:
            for sid in seed_ids:
                cn = _canon_nid(sid)
                br = _canon_bare(cn)
                if graph.incoming_overrides.get(cn) or graph.incoming_overrides.get(br):
                    return True
            return False

        # Reserve up to 20% of budget for buried overrides when a full single-field tail crowds them out
        if len(llm_fields) == 1 and (budget - total) < 400 and len(out) > 1 and _has_seed_override():
            reserve = min(1200, int(0.25 * budget))
            min_keep = max(1, len(llm_fields))
            while len(out) > min_keep and (budget - total) < reserve:
                if out[-1].startswith("[Page ") and " head] " in out[-1]:
                    break
                dropped = out.pop()
                total -= len(dropped)
                dnid = node_id_of.get(dropped)
                if dnid:
                    emitted_ids.discard(dnid.strip().lower())

        hop_cap = min(int(0.25 * budget), max(0, budget - total))
        if hop_cap >= 80:
            all_keys = [k for ks in keys_of.values() for k in ks]
            closure = expand_dependency_closure(
                graph,
                seed_ids,
                seed_texts=hop_sources,
                seen_node_ids=emitted_ids,
                clean=clean,
                max_chars=hop_cap,
                max_def_chars=min(int(0.20 * budget), hop_cap),
                already_norm_ctx=emitted,
                query_terms=all_keys,
                max_depth=2,
            )
            for c_kind, c_id, h_txt in closure["entries"]:
                if total + len(h_txt) > budget:
                    continue
                out.append(h_txt)
                total += len(h_txt)
                if c_kind in ("override", "xref"):
                    hop_ids.append(c_id)
                if c_kind == "override":
                    override_ids.append(c_id)
                elif c_kind == "definition":
                    def_terms.append(c_id)

    for name, st in per_field.items():
        st["sent"] = used.get(name, 0)
        st["covered"] = pre[name]
        st["head"] = name in head_only
        best_score = round(by_field[name][0][0], 3) if by_field.get(name) else 0.0
        st["best_score"] = best_score
        st["has_evidence"] = bool(st["sent"] > 0 and not st["head"] and st["windows"] > 0 and best_score > 0.0)
    stats = {"budget": budget, "chars": total,
             "fallback": not bool(out), "fields": per_field,
             "structural": use_structural, "hops": hop_ids,
             "overrides": override_ids, "definitions": def_terms,
             "external_gaps": ext_gaps_out}
    if not out:  # nothing scored: full doc fallback (capped)
        out = [f"[Page {pnum}]\n{ctext}" for pnum, ctext in cleaned_pages]
        return "\n\n".join(out)[:100_000], stats
    return "\n\n---\n\n".join(out), stats
