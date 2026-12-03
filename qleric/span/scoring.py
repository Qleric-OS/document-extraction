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


def score_lowered(span: str, anchors_low: tuple[str, ...] | list[str]) -> float:
    """Fast path when anchor strings are already lowercased."""
    if not anchors_low:
        return 0.0
    label_low = _label(span).lower()
    if fuzz is None:
        words = set(label_low.split())
        return max((len(set(a.split()) & words) / max(len(a.split()), 1)
                    for a in anchors_low), default=0.0) * 100
    best = 0.0
    for a in anchors_low:
        r = fuzz.ratio(label_low, a, score_cutoff=best)
        if r > best:
            best = r
    return best


def score(span: str, anchors: list[str]) -> float:
    """Full-string ratio on the label: substring luck (bill no vs Bill date)
    loses to true matches (Ref vs ref no). No partial fallback."""
    if not anchors:
        return 0.0
    return score_lowered(span, [a.lower() for a in anchors])
