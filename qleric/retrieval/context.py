"""Clause-targeted retrieval: keyword windows per field, not the full dump.

Pluckable: stdlib only. The fuzzy scorer is injected by the caller;
the default is an exact-overlap scorer (same shape as local.score's
no-fuzz fallback). No packs, no LLM, no CUAD in here.
"""
from __future__ import annotations

import re as _re


def re_words(s: str) -> list[str]:
    return _re.findall(r"[A-Za-z]{4,}", s)


# Pack-specific cleaning hook (CUAD/SEC filing stamps ride in the text as
# "Source: ... 10-K ..." lines). Default preserves current behavior; pass
# clean= to override per call. Generic path owns no pack patterns.
_FILING_SRC = _re.compile(r"(?i)^\s*source\s*:.*\b(10-K|10-Q|8-K|S-1|20-F|485BPOS)\b.*$")


def _clean_filing_lines(t: str) -> str:
    return "\n".join(ln for ln in t.splitlines() if not _FILING_SRC.match(ln))


def _exact_score(span: str, anchors: list[str]) -> float:
    """Isolated default: exact word-overlap, no fuzzy lib needed."""
    words = set(span.lower().split())
    return max((len(set(a.lower().split()) & words) / max(len(a.split()), 1)
                for a in anchors), default=0.0) * 100


def _targeted_context(doc, llm_fields: list[dict], budget: int = 12000,
                      clean=None, scorer=None) -> tuple[str, dict]:
    """Clause-targeted retrieval: keyword windows per field, not the full dump.

    Returns (context, stats). Stats ride in meta.retrieval; no module globals,
    so threaded servers can't cross-talk. `scorer` defaults to the exact
    overlap above; production injects the fuzzy span scorer for identical
    ranking with verdicts.
    """
    if clean is None:
        clean = _clean_filing_lines
    if scorer is None:
        scorer = _exact_score
    windows: list[tuple[float, str, str]] = []  # (score, field, text)
    per_field: dict[str, dict] = {}
    for f in llm_fields:
        keys = f.get("retrieve") or [w for w in re_words(f.get("hint", "")) if len(w) > 3]
        hits = 0
        for page in doc.pages:
            if page.sparse:
                continue
            text = clean(page.text)
            for m in _re.finditer(r".{0,600}(?:" + "|".join(map(_re.escape, keys)) + r").{0,600}",
                                  text, _re.IGNORECASE | _re.DOTALL):
                seg = " ".join(m.group(0).split())
                s = scorer(seg, keys)  # same ranker family as span verdicts (raw counts overrank stuffing)
                windows.append((s, f["name"], f"[Page {page.number}] {seg}"))
                hits += 1
        per_field[f["name"]] = {"keys": len(keys), "windows": hits, "_keys": keys}
    windows.sort(reverse=True)
    # Per-key quotas first: every query term deserves representation, so a
    # keyword-stuffed window can't crowd out the only window carrying a rare
    # key. Quota order is field order, then key order — deterministic.
    ordered, _seen = [], set()
    for f in llm_fields:
        for k in per_field[f["name"]].pop("_keys"):
            cands = [w for w in windows
                     if w[1] == f["name"] and k.lower() in w[2].lower()]
            if cands:
                best = max(cands)
                if best[2] not in _seen:
                    _seen.add(best[2])
                    ordered.append(best)
    for w in windows:
        if w[2] not in _seen:
            _seen.add(w[2])
            ordered.append(w)
    out, total, used = [], 0, {}
    for score, name, w in ordered:
        if total + len(w) > budget:
            break
        out.append(w)
        total += len(w)
        used[name] = used.get(name, 0) + 1
    for f in llm_fields:
        if used.get(f["name"], 0) > 0:
            continue
        for page in doc.pages:  # starved field: letterhead zone (bare seller names live here)
            if page.sparse:
                continue
            head = " ".join(clean(page.text).split()[:120])
            out.append(f"[Page {page.number} head] {head}")
            used[f["name"]] = used.get(f["name"], 0) + 1
            break
    for name, st in per_field.items():
        st["sent"] = used.get(name, 0)
    stats = {"budget": budget, "chars": total,
             "fallback": not bool(out), "fields": per_field}
    if not out:  # nothing scored: full doc fallback (capped)
        out = [f"[Page {p.number}]\n{clean(p.text)}" for p in doc.pages if not p.sparse]
        return "\n\n".join(out)[:100_000], stats
    return "\n\n---\n\n".join(out), stats
