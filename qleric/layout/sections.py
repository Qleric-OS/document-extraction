"""Section discovery: heading + contiguous body, member reassembly. No packs import."""
from __future__ import annotations

from bisect import bisect_right
import functools
import re

from .sentences import _sentences
from .types import SECTION_DEFAULTS


_CLAUSE_SPLIT_RE = re.compile(r";|\(|\)|, the |, and |(?<!\d)\. ")


@functools.lru_cache(maxsize=256)
def _compile_icase(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def prepare_section_index(text: str) -> dict:
    """Pre-split lines and long-clause starts once across section fields."""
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
    return {"lines": lines, "starts": starts}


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
                 stop_fields: list[dict] | None = None, scorer=None,
                 *, scan_index: dict | None = None) -> str | None:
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
    excl_re = _compile_icase(exclude) if exclude else None
    head_re = _compile_icase(heading) if heading else None
    mem_re = _compile_icase(member) if member else None
    qual_re = None if (not qualify or callable(qualify)) else _compile_icase(qualify)
    reassemble = field.get("reassemble", True)
    if stop_anchors is None:
        if stop_fields is None:
            raise ValueError("sections need stop_fields or stop_anchors (no pack default)")
        stop_anchors = [a for f in stop_fields if f.get("section")
                        for a in f.get("anchors", [])]

    if scan_index is not None:
        lines = scan_index["lines"]
        starts = scan_index["starts"]
    else:
        scan_index = prepare_section_index(text)
        lines = scan_index["lines"]
        starts = scan_index["starts"]

    fast_score_lowered = None
    anchors_low: tuple[str, ...] = ()
    stop_anchors_low: tuple[str, ...] = ()
    max_a_len = 0
    max_stop_len = 0
    starts_lbl: list[str] | None = None
    lines_lbl: list[str] | None = None
    if getattr(scorer, "__name__", "") == "score" and getattr(scorer, "__module__", "") == "qleric.span.scoring":
        from qleric.span.scoring import _label, score_lowered as _score_lowered

        fast_score_lowered = _score_lowered
        anchors_low = tuple(a.lower() for a in anchors)
        stop_anchors_low = tuple(a.lower() for a in stop_anchors)
        max_a_len = max((len(a) for a in anchors_low), default=0)
        max_stop_len = max((len(a) for a in stop_anchors_low), default=0)
        starts_lbl = scan_index.get("starts_label_low")
        if starts_lbl is None:
            starts_lbl = [_label(ln).lower() for _, ln in starts]
            scan_index["starts_label_low"] = starts_lbl
            starts_lens = [len(lb) for lb in starts_lbl]
            by_len = sorted(range(len(starts_lens)), key=starts_lens.__getitem__)
            scan_index["starts_by_len"] = by_len
            scan_index["starts_sorted_lens"] = [starts_lens[idx] for idx in by_len]

    cands: list[tuple[tuple[int, float], int, str]] = []
    if fast_score_lowered is not None and starts_lbl is not None and max_a_len > 0 and threshold > 0.0:
        from qleric.span.scoring import fuzz as _fuzz
        if _fuzz is not None:
            max_lbl_len = int(max_a_len * (200.0 - threshold + 1e-6) / max(threshold - 1e-6, 1e-9))
            cut = bisect_right(scan_index["starts_sorted_lens"], max_lbl_len)
            cand_positions = scan_index["starts_by_len"][:cut]
        else:
            cand_positions = range(len(starts))
    else:
        cand_positions = range(len(starts))
    for pos in cand_positions:
        origin, ln = starts[pos]
        if excl_re and excl_re.search(ln):
            continue  # false friend: never a section start
        if head_re and not head_re.search(ln):
            continue  # unheaded span: not a section start (body handled by member)
        if fast_score_lowered is not None and starts_lbl is not None:
            s = fast_score_lowered(
                ln, anchors_low, label_low=starts_lbl[pos],
                min_cutoff=threshold, max_anchor_len=max_a_len,
            )
        else:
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
        if fast_score_lowered is not None:
            lines_lbl = scan_index.get("lines_label_low")
            if lines_lbl is None:
                if starts_lbl is not None:
                    lines_lbl = starts_lbl[:len(lines)]
                else:
                    from qleric.span.scoring import _label as _lbl_fn
                    lines_lbl = [_lbl_fn(ln).lower() for ln in lines]
                scan_index["lines_label_low"] = lines_lbl
    elif fast_score_lowered is not None and cands:
        lines_lbl = scan_index.get("lines_label_low")
        if lines_lbl is None:
            if starts_lbl is not None:
                lines_lbl = starts_lbl[:len(lines)]
            else:
                from qleric.span.scoring import _label as _lbl_fn
                lines_lbl = [_lbl_fn(ln).lower() for ln in lines]
            scan_index["lines_label_low"] = lines_lbl

    stop_break_lines: set[int] | None = None
    if fast_score_lowered is not None and lines_lbl is not None and cands:
        from qleric.span.scoring import fuzz as _fuzz_stop
        stop_cache_key = (stop_anchors_low, stop_thresh)
        stop_hits_cache = scan_index.setdefault("_stop_hits_cache", {})
        stop_scores = stop_hits_cache.get(stop_cache_key)
        if stop_scores is None:
            stop_scores = {}
            max_stop_len_chk = max_stop_len
            if _fuzz_stop is not None and max_stop_len_chk > 0 and stop_thresh > 0.0:
                stop_max_lbl = int(max_stop_len_chk * (200.0 - stop_thresh + 1e-6) / max(stop_thresh - 1e-6, 1e-9))
                for li, lbl in enumerate(lines_lbl):
                    if len(lbl) <= stop_max_lbl:
                        ss = fast_score_lowered(
                            lines[li], stop_anchors_low, label_low=lbl,
                            min_cutoff=stop_thresh, max_anchor_len=max_stop_len_chk,
                        )
                        if ss > stop_thresh:
                            stop_scores[li] = ss
            else:
                for li, lbl in enumerate(lines_lbl):
                    ss = fast_score_lowered(
                        lines[li], stop_anchors_low, label_low=lbl,
                        min_cutoff=stop_thresh, max_anchor_len=max_stop_len_chk,
                    )
                    if ss > stop_thresh:
                        stop_scores[li] = ss
            stop_hits_cache[stop_cache_key] = stop_scores
        stop_break_lines = {
            li for li, stop_s in stop_scores.items()
            if fast_score_lowered(lines[li], anchors_low, label_low=lines_lbl[li], max_anchor_len=max_a_len) <= stop_s
        }

    for _, origin, span in cands:
        body = []
        best_pos = next((p for p, (o, t) in enumerate(starts) if o == origin and t == span), -1)
        for o2, t2 in starts[best_pos + 1:]:
            if o2 != origin:
                break
            body.append(t2)
        if stop_break_lines is not None:
            stop_pos = next((li for li in range(origin + 1, len(lines)) if li in stop_break_lines), len(lines))
            body.extend(lines[origin + 1:stop_pos])
        else:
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
