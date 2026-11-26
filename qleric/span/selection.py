"""Span selection: direct hits + scored spans. Pure (span, field) in, verdict out."""
from __future__ import annotations

import re

from qleric.layout.windows import candidates

from .scoring import score
from .types import SPAN_DEFAULTS


def find_span(text: str, anchors: list[str], pattern: str,
              reject: str | None = None) -> str | None:
    """Direct pattern hit for self-identifying values (email/phone).

    Prefers anchored spans (pattern + anchor words); falls back to bare values.
    Generic shapes (dates, money, ids) must go through the global assignment
    in core, not here. reject skips known traps (year ranges vs phone).
    """
    def _ok(s: str) -> bool:
        return not (reject and re.search(reject, s, re.IGNORECASE))
    anchored = [s for s in candidates(text)
                if re.search(pattern, s, re.IGNORECASE)
                and score(s, anchors) > SPAN_DEFAULTS["anchor_similarity"] and _ok(s)]
    if anchored:
        return max(anchored, key=lambda s: score(s, anchors))
    for s in candidates(text):  # bare value fallback (no label at all)
        if re.search(pattern, s, re.IGNORECASE) and _ok(s):
            return s
    return None


def _score_span(span: str, f: dict) -> tuple[float, set]:
    """Score a span, tracking which mechanisms fired. Pure function for attribution."""
    s = score(span, f.get("anchors", []))
    mechs: set = set()
    norm = f.get("normalize")
    pats = ([norm] if norm else []) + list(f.get("normalize_alt") or [])
    hit = next((p for p in pats if re.search(p, span, re.IGNORECASE)), None)
    if hit:
        if f.get("value_first"):
            # distinctive shape admits the span; anchors decide rank
            s = max(s, SPAN_DEFAULTS["value_first_floor"]) + SPAN_DEFAULTS["value_first_bonus"]
            mechs.add("value_first")
        elif s > SPAN_DEFAULTS["proximity_floor"]:
            s += SPAN_DEFAULTS["proximity_boost"]  # anchor-proximate value
            mechs.add("proximity")
    trig = (f.get("resolve") or {}).get("triggers", [])
    if trig and any(re.search(t, span, re.IGNORECASE) for t in trig):
        # pronominal reference: admit for backward resolution
        s = max(s, SPAN_DEFAULTS["span_threshold"] + 1.0)
        mechs.add("resolve_trigger")
    if re.match(r"\s*\d+\.\s+[A-Z][A-Z \-/&]+", span):
        s += SPAN_DEFAULTS["heading_bonus"]  # numbered section heading in span
        mechs.add("heading")
    for h in f.get("headings", []):
        if h.lower() in span.lower():
            s += SPAN_DEFAULTS["headings_bonus"]  # field's own section heading
            mechs.add("headings")
            break
    for pat in f.get("couple", []):
        if re.search(pat, span, re.IGNORECASE):
            s += SPAN_DEFAULTS["couple_bonus"]  # verb+value tight adjacency
            mechs.add("couple")
            break
    for pat in f.get("demote", []):
        if re.search(pat, span, re.IGNORECASE):
            s -= SPAN_DEFAULTS["demote_penalty"]  # decoy context (incorporation/address)
            mechs.add("demote")
            break
    return s, mechs
