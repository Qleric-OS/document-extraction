"""Local semantic layer: fuzzy span search, offline. Generalizes across packs.

Strategy: for each field, score candidate spans (lines + sliding windows)
against anchor phrases with rapidfuzz. Best span above threshold wins, then
an optional normalizer cleans the value (strip $, parse dates). Grounding
still gates everything downstream.
"""
from __future__ import annotations

import re

from .primitives.defterm import resolve_reference as resolve_reference  # moved here; re-exported for core + external callers
from .layout.sentences import _sentences as _sentences  # single source (moved verbatim)
from .layout.sections import find_section as find_section  # single source (moved verbatim + scorer)
from .layout.windows import candidates as candidates  # moved verbatim; stdlib only
from .span.scoring import score as score  # single source (moved verbatim)
from .span.selection import find_span as find_span  # single source (moved verbatim)


# All tunables in one place. Pack fields may override threshold via
# "threshold" key; everything else is global.
TUNE = {
    "span_threshold": 55.0,      # min anchor score to claim a span
    "proximity_floor": 30.0,     # anchor score that admits pattern boost
    "proximity_boost": 40.0,     # paragraph-embedded value bonus
    "value_first_floor": 41.0,   # distinctive shape admission floor
    "value_first_bonus": 15.0,   # ranking bonus on top of floor
    "heading_bonus": 25.0,       # numbered section heading in span
    "headings_bonus": 50.0,      # field's own section heading present
    "match_first_score": 101.0,  # self-identifying pattern direct hit
    "couple_bonus": 30.0,        # verb+jurisdiction tight adjacency
    "demote_penalty": 40.0,     # incorporation/address context present
    "stop_threshold": 60.0,      # rival-heading stop line
    "long_line": 160,            # paragraph-embedded split threshold
    "min_window": 15,            # shortest clause window kept
    "anchor_similarity": 30.0,   # match_first anchored preference floor
}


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
