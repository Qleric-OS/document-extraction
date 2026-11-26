"""Span scoring tunables. Mirrors the span-relevant subset of local.TUNE.

local.TUNE stays the compatibility table; these are the values the moved
scoring code actually reads. Any drift fails the blinds by construction.
"""
from __future__ import annotations

SPAN_DEFAULTS = {
    "span_threshold": 55.0,  # min anchor score to claim a span
    "proximity_floor": 30.0,  # anchor score that admits pattern boost
    "proximity_boost": 40.0,  # paragraph-embedded value bonus
    "value_first_floor": 41.0,  # distinctive shape admission floor
    "value_first_bonus": 15.0,  # ranking bonus on top of floor
    "heading_bonus": 25.0,  # numbered section heading in span
    "headings_bonus": 50.0,  # field's own section heading present
    "couple_bonus": 30.0,  # verb+value tight adjacency
    "demote_penalty": 40.0,  # incorporation/address context present
    "anchor_similarity": 30.0,  # match_first anchored preference floor
}
