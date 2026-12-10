"""Packs-owned temporal cue vocabulary for ``qleric.temporal``.

The mechanism core (``qleric/temporal.py``) matches only genuinely
domain-neutral temporal cues (``dated``, ``as of``, ``from``, ``through``,
``until``, ``filed``, ...). Deal-room vocabulary such as "effective date",
"expires", or "terminates" lives here, alongside every other pack-owned
pattern, and callers pass it explicitly via ``from_cues`` / ``to_cues``::

    from qleric.packs.temporal_cues import TEMPORAL_FROM_CUES, TEMPORAL_TO_CUES
    resolve_as_of(docs, field, "2024-07-01",
                  from_cues=TEMPORAL_FROM_CUES, to_cues=TEMPORAL_TO_CUES)

Each entry is a regex string matched case-insensitively; the operative date
must closely follow the cue (same rule as neutral cues).
"""

from __future__ import annotations

__all__ = ["TEMPORAL_FILED_CUES", "TEMPORAL_FROM_CUES", "TEMPORAL_TO_CUES"]

TEMPORAL_FROM_CUES: tuple[str, ...] = (
    r"effective\w*\b\s*(?:as\s+of\s+|on\s+|from\s+|date\s*:?\s*)?",
)

TEMPORAL_TO_CUES: tuple[str, ...] = (
    r"expir\w*\b\s*(?:on|as\s+of)?\s*:?\s*",
    r"terminat\w*\b\s*(?:on|as\s+of)?\s*:?\s*",
)

TEMPORAL_FILED_CUES: tuple[str, ...] = ()
