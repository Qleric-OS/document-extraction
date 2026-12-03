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


def _snap(text: str, lo: int, hi: int, max_extra: int = 120) -> tuple[int, int]:
    """Snap a window to whole words, then extend to a sentence end (capped).

    Tiling/overlap radii cut mid-word and mid-sentence; models then copy the
    fragment ("6555 Wes") and miss. Snapping costs a few chars per window and
    guarantees quotable units. Only applied to multi-field LLM contexts;
    single-field meters stay byte-identical.
    """
    lo = max(0, lo)
    hi = min(len(text), hi)
    while lo > 0 and (text[lo - 1].isalnum() or text[lo - 1] in "-/"):
        lo -= 1
    while hi < len(text) and (text[hi].isalnum() or text[hi] in "-/"):
        hi += 1
    end = hi
    while end < min(len(text), hi + max_extra) and text[end] not in ".!?":
        end += 1
    if end < len(text) and text[end] in ".!?":
        hi = end + 1
    return lo, hi


def _targeted_context(doc, llm_fields: list[dict], budget: int = 12000,
                      clean=None, scorer=None, radius: int = 600, snap: bool = False,
                      fair: bool = False) -> tuple[str, dict]:
    """Clause-targeted retrieval: keyword windows per field, not the full dump.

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
    cleaned_pages = [(page.number, clean(page.text))
                     for page in doc.pages if not page.sparse]
    windows: list[tuple[float, str, str]] = []  # (score, field, text)
    by_field: dict[str, list[tuple[float, str, str]]] = {}
    per_field: dict[str, dict] = {}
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
                        if snap:
                            lo, hi = _snap(text, lo, hi)
                        seg = " ".join(text[max(0, lo):min(n, hi)].split())
                        if _TOC_RE.search(seg):
                            continue  # contents page: titles, never operative evidence
                        s = scorer(seg, keys)
                        item = (s, fname, f"[Page {pnum}] {seg}")
                        windows.append(item)
                        fwins.append(item)
                        hits += 1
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
                    if snap:
                        lo, hi = _snap(text, lo, hi)
                    seg = " ".join(text[lo:hi].split())
                    if _TOC_RE.search(seg):
                        continue  # contents page: titles, never operative evidence
                    s = scorer(seg, keys)  # same ranker family as span verdicts (raw counts overrank stuffing)
                    item = (s, fname, f"[Page {pnum}] {seg}")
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

    quota: dict[str, list[tuple[float, str, str]]] = {}
    for f in llm_fields:
        fname = f["name"]
        picks = []
        if f.get("nopick"):
            # Cover-readable fields (dates on the cover, N/A-expectations,
            # shared-zone answers) race no dedicated window; they read the
            # shared head and family windows. Saves budget for zoned fields.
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
                        # Second zone (Outside Date vs mutual-consent sentence):
                        # best specific windows outside the substance pool.
                        taken = {p[2] for p in picks}
                        extra = [w for w in fwins
                                 if w[2] not in taken and _specific(fname, _low(w[2]))]
                        picks.extend(extra[:want - len(picks)])
        if not picks:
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
    else:
        covered: set[str] = {name for name, ws in coverable.items() if not ws}
        if fair:
            # Fair round: every field's top pick ships first (field order),
            # so a common-zone field's best window isn't crowded out by rare
            # zones. The greedy below packs the remainder as before.
            for i, f in enumerate(llm_fields):
                for pick in quota[f["name"]][:1]:
                    if pick[2] in _seen:
                        continue
                    _seen.add(pick[2])
                    ordered.append(pick)
                    covered |= cover_of[pick[2]]
                    if f["name"] in flagged:
                        covered.add(f["name"])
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
    tail = sorted((w for w in windows if w[2] not in _seen),
                  key=lambda w: (-need[w[1]], -w[0]))
    for w in tail:
        _seen.add(w[2])
        ordered.append(w)
    out, total, used = [], 0, {}
    emitted_fams: set[str] = set()
    first_fit = len(llm_fields) > 1
    for score, name, w in ordered:
        if total + len(w) > budget:
            if not first_fit:
                break
            continue  # multi-field first-fit: a smaller later window may pack
        out.append(w)
        total += len(w)
        used[name] = used.get(name, 0) + 1
        emitted_fams.add(name)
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
    for name, st in per_field.items():
        st["sent"] = used.get(name, 0)
        st["covered"] = pre[name]
        st["head"] = name in head_only
    stats = {"budget": budget, "chars": total,
             "fallback": not bool(out), "fields": per_field}
    if not out:  # nothing scored: full doc fallback (capped)
        out = [f"[Page {pnum}]\n{ctext}" for pnum, ctext in cleaned_pages]
        return "\n\n".join(out)[:100_000], stats
    return "\n\n---\n\n".join(out), stats
