"""Pluckable retrieval: windows + scoring + quotas. stdlib only (scorer injected)."""
from __future__ import annotations

from .context import _exact_score, _targeted_context, re_words
from .structural import resolve_cross_refs

__all__ = ["_exact_score", "_targeted_context", "re_words", "resolve_cross_refs"]
