"""Pluckable span select: score spans, pick winners. Fuzzy optional, stdlib fallback."""
from __future__ import annotations

from .scoring import score
from .selection import _score_span, find_span
from .types import SPAN_DEFAULTS

__all__ = ["SPAN_DEFAULTS", "_score_span", "find_span", "score"]
