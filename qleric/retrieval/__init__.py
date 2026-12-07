"""Pluckable retrieval: windows + scoring + quotas. stdlib only (scorer injected)."""
from __future__ import annotations

from .context import _exact_score, _targeted_context, re_words
from .hybrid import BM25PlusIndex, DenseReranker, OnnxDenseReranker, rerank_candidates, rrf_fuse
from .structural import resolve_cross_refs

__all__ = [
    "BM25PlusIndex",
    "DenseReranker",
    "OnnxDenseReranker",
    "_exact_score",
    "_targeted_context",
    "re_words",
    "rerank_candidates",
    "resolve_cross_refs",
    "rrf_fuse",
]
