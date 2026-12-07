"""Ephemeral per-query span index: shape bitmasks, AST regex gates, and length-sorted lookup.

Stdlib + qleric.span.scoring only. No domain vocabulary, no pack/primitive imports.
"""
from __future__ import annotations

from bisect import bisect_right
import functools
import re
import re._constants as _rc
import re._parser as _rp
from typing import Sequence

from .scoring import _label, fuzz as _fuzz
from .types import SPAN_DEFAULTS

MASK_DIGIT = 1 << 0
MASK_AT = 1 << 1
MASK_2DIGIT = 1 << 2

_DIGIT_RE = re.compile(r"\d")
_DIGIT2_RE = re.compile(r"\d{2}")
_ASCII_WORDS_RE = re.compile(r"[a-z]{3,}")


def _and_clauses(
    left: tuple[tuple[int, tuple[str, ...]], ...],
    right: tuple[tuple[int, tuple[str, ...]], ...],
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    if not left or left == ((0, ()),):
        return right
    if not right or right == ((0, ()),):
        return left
    out: list[tuple[int, tuple[str, ...]]] = []
    for lm, ll in left:
        for rm, rl in right:
            lits = tuple(dict.fromkeys(ll + rl))
            out.append((lm | rm, lits))
            if len(out) > 24:
                common_mask = out[0][0]
                for mx, _ in out[1:]:
                    common_mask &= mx
                return ((common_mask, ()),)
    return _simplify_clauses(out)


def _or_clauses(
    groups: Sequence[tuple[tuple[int, tuple[str, ...]], ...]],
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    out: list[tuple[int, tuple[str, ...]]] = []
    for grp in groups:
        if not grp:
            return ((0, ()),)
        for cl in grp:
            if cl == (0, ()):
                return ((0, ()),)
            out.append(cl)
            if len(out) > 24:
                common_mask = out[0][0]
                for mx, _ in out[1:]:
                    common_mask &= mx
                return ((common_mask, ()),)
    return _simplify_clauses(out)


def _simplify_clauses(
    clauses: Sequence[tuple[int, tuple[str, ...]]],
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """Remove redundant stricter clauses when a looser clause already exists."""
    uniq = list(dict.fromkeys(clauses))
    kept: list[tuple[int, tuple[str, ...]]] = []
    for i, (mi, li) in enumerate(uniq):
        li_set = set(li)
        subsumed = False
        for j, (mj, lj) in enumerate(uniq):
            if i == j:
                continue
            # Clause j subsumes clause i when j requires at most i's mask and lits.
            if (mj & mi) == mj and set(lj).issubset(li_set):
                if mj == mi and set(lj) == li_set and j > i:
                    continue
                subsumed = True
                break
        if not subsumed:
            kept.append((mi, li))
    return tuple(kept) or ((0, ()),)


def _is_digit_charset(items) -> bool:
    if not items:
        return False
    for op, av in items:
        if op is _rc.NEGATE:
            return False
        if op is _rc.LITERAL and chr(av).isdigit():
            continue
        if op is _rc.RANGE and av[0] >= ord("0") and av[1] <= ord("9"):
            continue
        if op is _rc.CATEGORY and av is _rc.CATEGORY_DIGIT:
            continue
        return False
    return True


def _walk_subpattern(sub) -> tuple[tuple[int, tuple[str, ...]], ...]:
    cur: tuple[tuple[int, tuple[str, ...]], ...] = ((0, ()),)
    lit_buf: list[str] = []

    def _flush_lit() -> None:
        nonlocal cur
        if not lit_buf:
            return
        raw = "".join(lit_buf)
        lit_buf.clear()
        s = raw.lower()
        mask = MASK_DIGIT if any(ch.isdigit() for ch in s) else 0
        if _DIGIT2_RE.search(s) is not None:
            mask |= MASK_2DIGIT
        if "@" in s:
            mask |= MASK_AT
        words = tuple(
            w for w in _ASCII_WORDS_RE.findall(s)
            if "k" not in w and "s" not in w or all(ord(c) < 128 for c in raw)
        )
        if mask or words:
            cur = _and_clauses(cur, ((mask, words),))

    for op, av in sub:
        if op is _rc.LITERAL:
            ch = chr(av)
            if (ch.isascii() and ch.isalnum()) or ch == "@":
                lit_buf.append(ch)
                continue
        _flush_lit()
        if op is _rc.IN:
            if _is_digit_charset(av):
                cur = _and_clauses(cur, ((MASK_DIGIT, ()),))
            elif av and av[0][0] is not _rc.NEGATE and len(av) <= 4 and all(x[0] is _rc.LITERAL for x in av):
                chars = tuple(chr(x[1]).lower() for x in av)
                if all(c in "/-." for c in chars):
                    cur = _and_clauses(cur, tuple((0, (c,)) for c in dict.fromkeys(chars)))
        elif op is _rc.CATEGORY and av is _rc.CATEGORY_DIGIT:
            cur = _and_clauses(cur, ((MASK_DIGIT, ()),))
        elif op is _rc.SUBPATTERN:
            cur = _and_clauses(cur, _walk_subpattern(av[-1]))
        elif op in (_rc.MAX_REPEAT, _rc.MIN_REPEAT):
            if av[0] >= 1:
                sub_cl = _walk_subpattern(av[2])
                if av[0] >= 2:
                    sub_cl = tuple(
                        (m | MASK_2DIGIT if (m & MASK_DIGIT) else m, lits)
                        for m, lits in sub_cl
                    )
                cur = _and_clauses(cur, sub_cl)
        elif op is _rc.BRANCH:
            cur = _and_clauses(cur, _or_clauses([_walk_subpattern(b) for b in av[1]]))
    _flush_lit()
    return cur


@functools.lru_cache(maxsize=256)
def infer_pattern_clauses(patterns: tuple[str, ...]) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """Syntactically infer sound disjunctive requirements across regex patterns.

    Returns ``((mask, (lit, ...)), ...)``. If empty or ``((0, ()),)``, no fast
    pre-filter applies and every span remains eligible (guarantees zero misses).
    """
    if not patterns:
        return ((0, ()),)
    groups: list[tuple[tuple[int, tuple[str, ...]], ...]] = []
    for pat in patterns:
        try:
            parsed = _rp.parse(pat)
            groups.append(_walk_subpattern(parsed))
        except Exception:
            return ((0, ()),)
    return _or_clauses(groups)


class SpanIndex:
    """Single-pass span index avoiding redundant full sweeps across local fields."""

    __slots__ = (
        "cands",
        "n",
        "spans_low",
        "labels_low",
        "label_lens",
        "shape_masks",
        "by_len",
        "sorted_lens",
    )

    def __init__(self, cands: list[str]) -> None:
        self.cands = cands
        n = len(cands)
        self.n = n
        spans_low: list[str] = [sp.lower() for sp in cands]
        labels_low: list[str] = [_label(sp).lower() for sp in cands]
        label_lens: list[int] = [len(lb) for lb in labels_low]
        shape_masks: list[int] = [0] * n
        digit_search = _DIGIT_RE.search
        digit2_search = _DIGIT2_RE.search
        for i, sp in enumerate(cands):
            m = 0
            if digit_search(sp) is not None:
                m |= MASK_DIGIT
                if digit2_search(sp) is not None:
                    m |= MASK_2DIGIT
            if "@" in sp:
                m |= MASK_AT
            shape_masks[i] = m
        order = sorted(range(n), key=label_lens.__getitem__)
        self.spans_low = spans_low
        self.labels_low = labels_low
        self.label_lens = label_lens
        self.shape_masks = shape_masks
        self.by_len = order
        self.sorted_lens = [label_lens[i] for i in order]

    def _add_pattern_matches(self, patterns: tuple[str, ...], eligible: set[int]) -> bool:
        """Add all span indices matching inferred AST clauses. Returns False if unconstrained."""
        clauses = infer_pattern_clauses(patterns)
        if clauses == ((0, ()),):
            return False
        shape_masks = self.shape_masks
        spans_low = self.spans_low
        if len(clauses) == 1 and not clauses[0][1]:
            req_m = clauses[0][0]
            for i in range(self.n):
                if (shape_masks[i] & req_m) == req_m:
                    eligible.add(i)
            return True
        for i in range(self.n):
            if i in eligible:
                continue
            sm = shape_masks[i]
            sl = spans_low[i]
            for req_m, req_lits in clauses:
                if (sm & req_m) != req_m:
                    continue
                if not req_lits or all(lt in sl for lt in req_lits):
                    eligible.add(i)
                    break
        return True

    def candidate_flags(self, cf: dict, thresh: float) -> tuple[list[int], set[int], set[int], set[int]]:
        """Return ``(sorted_indices, vf_set, couple_set, trig_set)`` as exact sound supersets."""
        n = self.n
        if n == 0:
            return [], set(), set(), set()
        headings_low = cf["headings_low"]
        couple_res = cf["couple_res"]
        trig_res = cf["trig_res"]
        anchors_low = cf["anchors_low"]

        eligible: set[int] = set()
        vf_set: set[int] = set()
        couple_set: set[int] = set()
        trig_set: set[int] = set()

        # 1. Bare anchor similarity branch (raw > thresh), with cheap char-count bound when rapidfuzz active
        if anchors_low:
            if thresh <= 0.0 or _fuzz is None:
                eligible.update(range(n))
            else:
                max_a = cf.get("max_anchor_len") or max(len(a) for a in anchors_low)
                max_lbl_len = int(max_a * (200.0 - thresh + 1e-6) / max(thresh - 1e-6, 1e-9))
                cut = bisect_right(self.sorted_lens, max_lbl_len)
                eligible.update(self.by_len[:cut])

        # 2. Headings bonus branch
        if headings_low:
            spans_low = self.spans_low
            h_min_raw = thresh - SPAN_DEFAULTS["headings_bonus"] - (
                SPAN_DEFAULTS["couple_bonus"] if couple_res else 0.0
            )
            if not anchors_low or h_min_raw <= 0.0 or _fuzz is None:
                for i, sl in enumerate(spans_low):
                    if any(h in sl for h in headings_low):
                        eligible.add(i)
            else:
                max_a = cf.get("max_anchor_len") or max(len(a) for a in anchors_low)
                h_max_len = int(max_a * (200.0 - h_min_raw + 1e-6) / max(h_min_raw - 1e-6, 1e-9))
                label_lens = self.label_lens
                for i, sl in enumerate(spans_low):
                    if label_lens[i] <= h_max_len and any(h in sl for h in headings_low):
                        eligible.add(i)

        # 3. Couple bonus branch
        if couple_res:
            c_min_raw = thresh - SPAN_DEFAULTS["couple_bonus"]
            c_pats = tuple(p.pattern for p in couple_res)
            if not self._add_pattern_matches(c_pats, couple_set):
                couple_set.update(range(n))
            if not anchors_low or c_min_raw <= 0.0 or _fuzz is None:
                eligible.update(couple_set)
            else:
                max_a = cf.get("max_anchor_len") or max(len(a) for a in anchors_low)
                c_max_len = int(max_a * (200.0 - c_min_raw + 1e-6) / max(c_min_raw - 1e-6, 1e-9))
                label_lens = self.label_lens
                for i in couple_set:
                    if label_lens[i] <= c_max_len:
                        eligible.add(i)

        # 4. Value-shape gate branch
        if cf["value_first"]:
            pat_tuple = tuple(p for p, _ in cf["norm_pats"])
            if not self._add_pattern_matches(pat_tuple, vf_set):
                vf_set.update(range(n))
            eligible.update(vf_set)

        # 5. Resolve-trigger branch
        if trig_res:
            t_pats = tuple(tr.pattern for tr in trig_res)
            if not self._add_pattern_matches(t_pats, trig_set):
                trig_set.update(range(n))
            eligible.update(trig_set)

        if len(eligible) >= n:
            return list(range(n)), vf_set, couple_set, trig_set
        return sorted(eligible), vf_set, couple_set, trig_set

    def candidate_indices(self, cf: dict, thresh: float) -> list[int]:
        """Return a sorted sound superset of span indices that can exceed ``thresh``."""
        idxs, _, _, _ = self.candidate_flags(cf, thresh)
        return idxs
