"""Local semantic layer: offline span search. Mostly re-exports now.

Scoring/selection live in qleric.span, sections/windows in qleric.layout,
normalization in qleric.normalize. This module keeps the shared TUNE table
and re-exports the moved names so existing imports keep working.
"""
from __future__ import annotations

from .normalize import normalize as normalize  # single source (moved verbatim)
from .span.types import SPAN_DEFAULTS  # single source for span knobs (no copy)
from .primitives.defterm import resolve_reference as resolve_reference  # moved here; re-exported for core + external callers
from .layout.sentences import _sentences as _sentences  # single source (moved verbatim)
from .layout.sections import find_section as find_section  # single source (moved verbatim + scorer)
from .layout.windows import candidates as candidates  # moved verbatim; stdlib only
from .span.scoring import score as score  # single source (moved verbatim)
from .span.selection import find_span as find_span  # single source (moved verbatim)


# Span knobs live in qleric.span.types (read there); core/layout knobs stay
# here. TUNE merges both as the compat view. Nothing reads a per-field
# "threshold" key (removed as dead); global thresholds only.
TUNE = {
    **SPAN_DEFAULTS,
    "match_first_score": 101.0,  # self-identifying pattern direct hit
    "stop_threshold": 60.0,      # rival-heading stop line
    "long_line": 160,            # paragraph-embedded split threshold
    "min_window": 15,            # shortest clause window kept
}


