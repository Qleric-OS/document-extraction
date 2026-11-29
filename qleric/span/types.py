"""Span scoring tunables. Single source: local.TUNE derives from these.

Every surviving knob names its blind in the S4 audit; removed knobs
(proximity_*) had zero movement across every keyless blind plus the full
corpus, no unit coverage, and no filed miss.
"""

from __future__ import annotations

SPAN_DEFAULTS = {
    "span_threshold": 55.0,  # min anchor score to claim a span
    "value_first_floor": 41.0,  # distinctive shape admission floor
    "value_first_bonus": 15.0,  # ranking bonus on top of floor
    "heading_bonus": 25.0,  # numbered section heading in span
    "headings_bonus": 50.0,  # field's own section heading present
    "couple_bonus": 30.0,  # verb+value tight adjacency
    "demote_penalty": 40.0,  # incorporation/address context present
    "anchor_similarity": 30.0,  # match_first anchored preference floor
}
