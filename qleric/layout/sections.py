"""Section discovery: heading + contiguous body, member reassembly. No packs import."""
from __future__ import annotations

import re

from .sentences import _sentences
from .types import SECTION_DEFAULTS


_CLAUSE_SPLIT_RE = re.compile(r";|\(|\)|, the |, and |(?<!\d)\. ")


def _exact_score(span: str, anchors: list[str]) -> float:
    """Stdlib word-overlap scorer (isolated default, mirrors local's no-fuzz path).

    Production injects the fuzzy scorer explicitly. NOTE: this skips the
    label-stripping that `local.score` applies — the default is for
    portability, not parity. Isolated tests run both and record any split.
    """
    words = set(span.lower().split())
    return max((len(set(a.lower().split()) & words) / max(len(a.split()), 1)
                for a in anchors), default=0.0) * 100


def find_section(text: str, field: dict, stop_anchors: list[str] | None = None,
                 stop_fields: list[dict] | None = None, scorer=None) -> str | None:
    """Section body: heading + contiguous lines until a rival heading,
    plus doc-wide reassembly of member-pattern lines (shuffle-proof).

    Reads from the field dict: anchors, threshold, member, heading, exclude,
    qualify, reassemble. Only stop anchors stay external (they depend on sibling
    fields, not this one). `scorer` is injected (production passes the fuzzy
    one); the stdlib default keeps the package dependency-closed.
    """
    if scorer is None:
        scorer = _exact_score
    anchors = field.get("anchors", [])
    threshold = field.get("threshold", SECTION_DEFAULTS["span_threshold"])
    member = field.get("member")
    heading = field.get("heading")
    exclude = field.get("exclude")
    qualify = field.get("qualify")
    excl_re = re.compile(exclude, re.IGNORECASE) if exclude else None
    head_re = re.compile(heading, re.IGNORECASE) if heading else None
    mem_re = re.compile(member, re.IGNORECASE) if member else None
    qual_re = None if (not qualify or callable(qualify)) else re.compile(qualify, re.IGNORECASE)
    reassemble = field.get("reassemble", True)
    if stop_anchors is None:
        if stop_fields is None:
            raise ValueError("sections need stop_fields or stop_anchors (no pack default)")
        stop_anchors = [a for f in stop_fields if f.get("section")
                        for a in f.get("anchors", [])]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    starts: list[tuple[int, str]] = [(i, ln) for i, ln in enumerate(lines)]
    long_line = SECTION_DEFAULTS["long_line"]
    min_window = SECTION_DEFAULTS["min_window"]
    for i, ln in enumerate(lines):  # paragraph-embedded clauses: clause windows can start
        if len(ln) > long_line:
            for part in _CLAUSE_SPLIT_RE.split(ln):
                part = part.strip()
                if len(part) > min_window:
                    starts.append((i, part))  # origin line index preserves doc order
    cands: list[tuple[tuple[int, float], int, str]] = []
    for pos, (origin, ln) in enumerate(starts):
        if excl_re and excl_re.search(ln):
            continue  # false friend: never a section start
        if head_re and not head_re.search(ln):
            continue  # unheaded span: not a section start (body handled by member)
        s = scorer(ln, anchors)
        if s <= threshold:
            continue
        density = 0
        if mem_re:
            own = [t for o, t in starts[pos:pos + 4] if o == origin]
            density = len(mem_re.findall(" ".join(own)))
        cands.append(((density, s), origin, ln))
    cands.sort(reverse=True)  # densest, highest-scoring first
    stop_thresh = SECTION_DEFAULTS["stop_threshold"]
    order_map = None
    lines_set = None
    mem_lines = None
    mem_set = None
    if mem_re and cands:
        lines_set = set(lines)
        mem_lines = [ln for ln in lines if mem_re.search(ln)]
        mem_set = set(mem_lines)
    for _, origin, span in cands:
        body = []
        best_pos = next((p for p, (o, t) in enumerate(starts) if o == origin and t == span), -1)
        for o2, t2 in starts[best_pos + 1:]:
            if o2 != origin:
                break
            body.append(t2)
        for i, ln in enumerate(lines):
            if i <= origin:
                continue  # heading line itself; body follows (or window covers it)
            stop_s = scorer(ln, stop_anchors)
            if stop_s > stop_thresh and scorer(ln, anchors) <= stop_s:
                break  # a different section starts
            body.append(ln)
        if mem_re:
            # filter contiguous body to member lines (keeps section identity)
            body = [
                ln for ln in body
                if (ln in mem_set or (ln not in lines_set and mem_re.search(ln)))
            ]
            if reassemble:  # shuffled docs: pull scattered members doc-wide
                seen = set(body)
                for ln in mem_lines:
                    if ln not in seen:
                        body.append(ln)
                        seen.add(ln)
                if order_map is None:
                    order_map = {ln: i for i, ln in enumerate(lines)}
                body.sort(key=lambda ln: order_map.get(ln, 0))
        val = "\n".join([span, *body]) if body else span
        if qualify:
            ok = qualify(val) if callable(qualify) else bool(qual_re.search(val))
            if not ok:
                continue  # right shape, wrong substance: try next heading
        return val
    return None
