"""Span scoring: fuzzy anchor match on the label. Stdlib-tolerant."""
from __future__ import annotations

import re

try:
    from rapidfuzz import fuzz
except ImportError:  # fallback: exact-word overlap only
    fuzz = None


_TAIL_CUR = re.compile(r"\s*(?:EUR|USD|GBP)\s*$", re.IGNORECASE)
_TAIL_NUM = re.compile(r"\s*[$€£]?\s*[0-9][0-9,./\-]*\s*$")
_TAIL_ID = re.compile(r"\s*[:#]\s*[A-Za-z0-9\-/]*$")
_HAS_ALPHA = re.compile(r"[a-zA-Z]")
_NUM_TAIL_CHARS = frozenset("0123456789,./-")
_NUM_PREFIX_CHARS = frozenset(" \t\r\n$€£0123456789,./-")


def _label(span: str) -> str:
    """Label part of a span: strip trailing values/ids, keep the words."""
    s = span
    r = s.rstrip()
    if len(r) >= 3 and r[-3:].upper() in ("EUR", "USD", "GBP"):
        s = _TAIL_CUR.sub("", s)  # trailing code
        r = s.rstrip()
    if r and r[-1] in _NUM_TAIL_CHARS:
        cut = len(s)
        while cut > 0 and s[cut - 1] in _NUM_PREFIX_CHARS:
            cut -= 1
        s = s[:cut] + _TAIL_NUM.sub("", s[cut:])  # trailing number/date
    idx = max(s.rfind(":"), s.rfind("#"))
    if idx >= 0:
        cut = idx
        while cut > 0 and s[cut - 1].isspace():
            cut -= 1
        s = s[:cut] + _TAIL_ID.sub("", s[cut:])  # trailing :id (only if label remains)
    return s if _HAS_ALPHA.search(s or "") else span


def score_lowered(
    span: str,
    anchors_low: tuple[str, ...] | list[str],
    *,
    label_low: str | None = None,
    min_cutoff: float = 0.0,
    max_anchor_len: int = 0,
) -> float:
    """Fast path when anchor strings are already lowercased."""
    if not anchors_low:
        return 0.0
    if label_low is None:
        label_low = _label(span).lower()
    if fuzz is None:
        words = set(label_low.split())
        best = max((len(set(a.split()) & words) / max(len(a.split()), 1)
                    for a in anchors_low), default=0.0) * 100
        return best if best >= min_cutoff else 0.0
    if min_cutoff > 0.0:
        if max_anchor_len <= 0:
            max_anchor_len = max(len(a) for a in anchors_low)
        if max_anchor_len * 200.0 < (min_cutoff - 1e-6) * (len(label_low) + max_anchor_len):
            return 0.0
    best = max(0.0, min_cutoff - 1e-6) if min_cutoff > 0.0 else 0.0
    hit = False
    for a in anchors_low:
        r = fuzz.ratio(label_low, a, score_cutoff=best)
        if r > best:
            best = r
            hit = True
    return best if hit else 0.0


_SCORE_ANCHOR_CACHE: dict[int, tuple[list[str], tuple[str, ...]]] = {}


def score(span: str, anchors: list[str]) -> float:
    """Full-string ratio on the label: substring luck (bill no vs Bill date)
    loses to true matches (Ref vs ref no). No partial fallback."""
    if not anchors:
        return 0.0
    if isinstance(anchors, list):
        aid = id(anchors)
        cached = _SCORE_ANCHOR_CACHE.get(aid)
        if cached is not None and cached[0] == anchors:
            anchors_low = cached[1]
        else:
            anchors_low = tuple(a.lower() for a in anchors)
            if len(_SCORE_ANCHOR_CACHE) > 256:
                _SCORE_ANCHOR_CACHE.clear()
            _SCORE_ANCHOR_CACHE[aid] = (list(anchors), anchors_low)
    else:
        anchors_low = tuple(a.lower() for a in anchors)
    return score_lowered(span, anchors_low)
