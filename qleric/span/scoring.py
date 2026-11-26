"""Span scoring: fuzzy anchor match on the label. Stdlib-tolerant."""
from __future__ import annotations

import re

try:
    from rapidfuzz import fuzz
except ImportError:  # fallback: exact-word overlap only
    fuzz = None


def _label(span: str) -> str:
    """Label part of a span: strip trailing values/ids, keep the words."""
    s = re.sub(r"\s*(?:EUR|USD|GBP)\s*$", "", span, flags=re.IGNORECASE)  # trailing code
    s = re.sub(r"\s*[$€£]?\s*[0-9][0-9,./\-]*\s*$", "", s)  # trailing number/date
    s = re.sub(r"\s*[:#]\s*[A-Za-z0-9\-/]*$", "", s)  # trailing :id (only if label remains)
    return s if re.search(r"[a-zA-Z]", s or "") else span


def score(span: str, anchors: list[str]) -> float:
    """Full-string ratio on the label: substring luck (bill no vs Bill date)
    loses to true matches (Ref vs ref no). No partial fallback."""
    label = _label(span)
    if fuzz is None:
        words = set(label.lower().split())
        return max((len(set(a.lower().split()) & words) / max(len(a.split()), 1)
                    for a in anchors), default=0.0) * 100
    return max((fuzz.ratio(label.lower(), a.lower()) for a in anchors), default=0.0)
