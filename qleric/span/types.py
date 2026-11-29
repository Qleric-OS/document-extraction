"""Span scoring tunables. Single source: local.TUNE derives from these.

Every surviving knob names its blind in the S4 audit; removed knobs had
zero movement across every keyless blind (proximity_*), or actively
promoted wrong spans with zero correct answers depending on them
(heading_bonus: numbered headings hijacked agreement/effective dates,
removal alone scores +6/+3 with zero correct-to-wrong flips).
"""

from __future__ import annotations

SPAN_DEFAULTS = {
    "span_threshold": 55.0,  # min anchor score to claim a span
    "value_first_floor": 41.0,  # distinctive shape admission floor
    "value_first_bonus": 15.0,  # ranking bonus on top of floor
    "headings_bonus": 50.0,  # field's own section heading present
    "couple_bonus": 30.0,  # verb+value tight adjacency
    "demote_penalty": 40.0,  # incorporation/address context present
    "anchor_similarity": 30.0,  # match_first anchored preference floor
}
