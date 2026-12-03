"""Span → value: capture-group normalization. Pure stdlib, no domain knowledge."""
from __future__ import annotations

import functools
import re


@functools.lru_cache(maxsize=512)
def _compile(pat: str, flags: int = 0) -> re.Pattern:
    return re.compile(pat, flags)


def normalize(pattern: str | None, span: str, strip: list[str] | None = None,
              alternates: list[str] | None = None, clean=None) -> str | None:
    """Clean a span: capture group if pattern matches, else None (no value found).

    alternates: further patterns tried in order (longest-prefix-first grammars).
    clean: post-processor for the captured value, or the whole span when pattern is None (e.g. jurisdiction trimming).
    """
    if not pattern:
        val = span.strip()
        if clean is None:
            return val
        try:
            return clean(val)
        except Exception:
            return None
    m = _compile(pattern, re.IGNORECASE).search(span)
    if not m and alternates:
        for alt in alternates:
            m = _compile(alt, re.IGNORECASE).search(span)
            if m:
                break
    if not m:
        return None
    groups = [g for g in m.groups() if g]
    val = (groups[-1] if groups else m.group(0)).strip()
    if clean is not None:
        try:
            return clean(val)
        except Exception:
            return None
    if strip:
        for w in strip:
            val = _compile(rf"\s+{w}\s*$", re.IGNORECASE).sub("", val).strip()
    return val
