"""Span → value: capture-group normalization. Pure stdlib, no domain knowledge."""
from __future__ import annotations

import re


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
    m = re.search(pattern, span, re.IGNORECASE)
    if not m and alternates:
        for alt in alternates:
            m = re.search(alt, span, re.IGNORECASE)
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
            val = re.sub(rf"\s+{w}\s*$", "", val, flags=re.IGNORECASE).strip()
    return val
