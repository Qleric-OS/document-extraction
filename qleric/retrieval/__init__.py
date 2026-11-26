"""Pluckable retrieval: windows + scoring + quotas. stdlib only (scorer injected)."""
from __future__ import annotations

from .context import _clean_filing_lines, _exact_score, _targeted_context, re_words

__all__ = ["_clean_filing_lines", "_exact_score", "_targeted_context", "re_words"]
