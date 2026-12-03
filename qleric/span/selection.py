"""Span selection: direct hits + scored spans. Pure (span, field) in, verdict out."""
from __future__ import annotations

import functools
import re

from qleric.layout.windows import candidates

from .scoring import score, score_lowered
from .types import SPAN_DEFAULTS


@functools.lru_cache(maxsize=512)
def _compile(pattern: str, flags: int = 0) -> re.Pattern:
    return re.compile(pattern, flags)


def find_span(text: str, anchors: list[str], pattern: str,
              reject: str | None = None) -> str | None:
    """Direct pattern hit for self-identifying values (email/phone).

    Prefers anchored spans (pattern + anchor words); falls back to bare values.
    Generic shapes (dates, money, ids) must go through the global assignment
    in core, not here. reject skips known traps (year ranges vs phone).
    """
    pat_re = _compile(pattern, re.IGNORECASE)
    rej_re = _compile(reject, re.IGNORECASE) if reject else None
    anchors_low = [a.lower() for a in anchors]
    cands = candidates(text)
    thresh = SPAN_DEFAULTS["anchor_similarity"]

    def _ok(s: str) -> bool:
        return not (rej_re and rej_re.search(s))

    anchored: list[tuple[float, str]] = []
    bare: str | None = None
    for s in cands:
        if pat_re.search(s) and _ok(s):
            if bare is None:
                bare = s
            sc = score_lowered(s, anchors_low)
            if sc > thresh:
                anchored.append((sc, s))
    if anchored:
        return max(anchored, key=lambda pair: pair[0])[1]
    return bare


def compile_field(f: dict) -> dict:
    """Pre-compile regexes and lowercased anchors/headings for fast span sweeps."""
    norm = f.get("normalize")
    pats = ([norm] if norm else []) + list(f.get("normalize_alt") or ())
    trig = (f.get("resolve") or {}).get("triggers") or ()
    return {
        "field": f,
        "anchors_low": tuple(a.lower() for a in (f.get("anchors") or ())),
        "value_first": bool(f.get("value_first")),
        "norm_pats": tuple((p, _compile(p, re.IGNORECASE)) for p in pats),
        "trig_res": tuple(_compile(t, re.IGNORECASE) for t in trig),
        "headings_low": tuple(h.lower() for h in (f.get("headings") or ())),
        "couple_res": tuple(_compile(p, re.IGNORECASE) for p in (f.get("couple") or ())),
        "demote_res": tuple(_compile(p, re.IGNORECASE) for p in (f.get("demote") or ())),
        "reject_span_re": _compile(f["reject_span"]) if f.get("reject_span") else None,
        "reject_re": _compile(f["reject"], re.IGNORECASE) if f.get("reject") else None,
    }


def _score_span_compiled(span: str, cf: dict,
                         norm_cache: dict[tuple[str, int], bool] | None = None,
                         span_idx: int = -1) -> tuple[float, set, float]:
    """Score one span using pre-compiled field regexes; returns (score, mechs, raw)."""
    raw = score_lowered(span, cf["anchors_low"])
    s = raw
    mechs: set = set()
    if cf["value_first"]:
        hit = False
        for p_str, p_re in cf["norm_pats"]:
            if norm_cache is not None and span_idx >= 0:
                key = (p_str, span_idx)
                matched = norm_cache.get(key)
                if matched is None:
                    matched = bool(p_re.search(span))
                    norm_cache[key] = matched
            else:
                matched = bool(p_re.search(span))
            if matched:
                hit = True
                break
        if hit:
            # distinctive shape admits the span; anchors decide rank
            s = max(s, SPAN_DEFAULTS["value_first_floor"]) + SPAN_DEFAULTS["value_first_bonus"]
            mechs.add("value_first")
    trig_res = cf["trig_res"]
    if trig_res and any(tr.search(span) for tr in trig_res):
        # pronominal reference: admit for backward resolution
        s = max(s, SPAN_DEFAULTS["span_threshold"] + 1.0)
        mechs.add("resolve_trigger")
    headings_low = cf["headings_low"]
    if headings_low:
        span_low = span.lower()
        for h in headings_low:
            if h in span_low:
                s += SPAN_DEFAULTS["headings_bonus"]  # field's own section heading
                mechs.add("headings")
                break
    for pat in cf["couple_res"]:
        if pat.search(span):
            s += SPAN_DEFAULTS["couple_bonus"]  # verb+value tight adjacency
            mechs.add("couple")
            break
    for pat in cf["demote_res"]:
        if pat.search(span):
            s -= SPAN_DEFAULTS["demote_penalty"]  # decoy context (incorporation/address)
            mechs.add("demote")
            break
    return s, mechs, raw


def _score_span(span: str, f: dict) -> tuple[float, set]:
    """Score a span, tracking which mechanisms fired. Pure function for attribution."""
    s, mechs, _ = _score_span_compiled(span, compile_field(f))
    return s, mechs
