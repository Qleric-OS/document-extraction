"""Bitemporal deal-room state machine and grounded semantic impact diff.

Stdlib + internal ingest/layout/corpus modules only. Zero model calls,
zero mandatory ML deps, zero packs/primitives imports. Every returned
value, window bound, numeric delta, and polarity flip cites a verbatim
span verified against source pages (``$0``, ``0.00`` false grounds).

Two time axes per rule:

* **valid time** (``valid_from``/``valid_to``, ISO ``YYYY-MM-DD``): when a
  clause holds force. A temporary waiver holds during ``[t1, t2]`` and the
  room automatically snaps back to the underlying rule after ``t2``.
* **filed time** (``filed_at``): when the instrument entered the room.
  Optional ``filed_as_of`` replays the room with only what was filed by
  that date (late-filed backdated instruments stay invisible).

Validity bounds come from explicit dated language (``as of``/``dated``/
``from``/``through``/``until`` cues plus month-name and ISO dates) with
``CorpusDoc.date_iso`` fallback. Operative ranking is latest
``(valid_from, filed_at, order_index)`` wins among rules active on the
``as_of`` date, so waiver snap-back falls out with no special cases.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import datetime as _dt
import re
from typing import Any, Sequence

from . import grounding
from .corpus.types import CorpusGraph
from .ingest.types import Document
from .layout.graph import _canon_nid, build_graph
from .layout.tree import build_tree, find_node_for_span, iter_nodes
from .resolve.patches import _canon_sec_id, _extract_section_patches

TEMPORAL_VERSION = "1.0"

__all__ = [
    "TEMPORAL_VERSION",
    "TemporalRule",
    "normalize_as_of",
    "extract_validity",
    "build_temporal_index",
    "resolve_as_of",
    "diff_corpus_versions",
]

# ---------------------------------------------------------------------------
# Date scanning (month names + ISO + numeric). No packs-owned tokens here.
# ---------------------------------------------------------------------------

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_ALT = (
    r"jan(?:uary)?\.?|feb(?:ruary)?\.?|mar(?:ch)?\.?|apr(?:il)?\.?|may\.?|"
    r"jun(?:e)?\.?|jul(?:y)?\.?|aug(?:ust)?\.?|sep(?:t(?:ember)?)?\.?|"
    r"oct(?:ober)?\.?|nov(?:ember)?\.?|dec(?:ember)?\.?"
)
_ISO_DATE = r"(\d{4})-(\d{1,2})-(\d{1,2})"
_MDY_TXT_DATE = rf"({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})"
_DMY_TXT_DATE = rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+|of\s+)?({_MONTH_ALT})\s*,?\s*(\d{{4}})"
_MDY_NUM_DATE = r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b"

_ISO_RE = re.compile(_ISO_DATE)
_MDY_TXT_RE = re.compile(_MDY_TXT_DATE, re.I)
_DMY_TXT_RE = re.compile(_DMY_TXT_DATE, re.I)
_MDY_NUM_RE = re.compile(_MDY_NUM_DATE)
_DATE_ANY_RE = re.compile(
    rf"{_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE}", re.I
)

_FROM_DATED = r"dated?|date\s*:?"
_FROM_REST = (
    r"as\s+of|from|beginning|starting|commenc\w*|"
    r"entered\s+into\s+(?:on|as\s+of)?|"
    r"takes?\s+effect\s+on|in\s+effect\s+from|comes?\s+into\s+force\s+"
    r"(?:on|as\s+of|from)?"
)
_TO_CUES = (
    r"through|until|up\s+to(?:\s+and\s+including)?|"
    r"valid\s+(?:through|until|to)|"
    r"remain\w*\s+[^.\n]{0,40}?(?:through|until)|"
    r"(?:ceas|laps|end)\w*\s+(?:on|as\s+of)?"
)
_FILED_EXPLICIT = r"filed|recorded|lodged|submitted"

_FROM_DATED_RE = re.compile(rf"(?i)\b(?:{_FROM_DATED})\b")
_FROM_REST_RE = re.compile(rf"(?i)\b(?:{_FROM_REST})\b")
_TO_CUE_RE = re.compile(rf"(?i)\b(?:{_TO_CUES})\b")
_FILED_EXPLICIT_RE = re.compile(rf"(?i)\b(?:{_FILED_EXPLICIT})\b\s*(?:on|as\s+of)?")
_FILED_DATED_RE = re.compile(r"(?i)\bdated?\b\s*(?:on|as\s+of)?")
_CUE_CACHE: dict[str, re.Pattern] = {}


def _compile_cues(patterns: Sequence[str]) -> tuple[re.Pattern, ...]:
    """Compile caller-supplied cue patterns (case-insensitive, cached)."""
    out: list[re.Pattern] = []
    for pat in patterns or ():
        if not pat:
            continue
        try:
            key = f"i:{pat}"
            compiled = _CUE_CACHE.get(key)
            if compiled is None:
                compiled = re.compile(pat, re.I)
                if len(_CUE_CACHE) < 64:
                    _CUE_CACHE[key] = compiled
            out.append(compiled)
        except re.error:
            continue
    return tuple(out)


_FROM_TO_PAIR_RE = re.compile(
    rf"(?i)\bfrom\b\s*(?:{_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE})"
    rf"\s*(?:to|through|until)\s*"
    rf"({_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE})"
)
_TEMP_CUE_RE = re.compile(
    r"(?i)\b(?:waiv|suspend|temporar|forbear|moratorium|relief\s+period)\w*\b"
)
_SEC_ID_TOK = r"(?:[IVXLC]+|\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?(?:\([a-z0-9]+\))*|[A-Z](?:\.\d+)+)"
_SEC_KIND = r"(?:Section|Sec\.|Clause|Article|Art\.|Item|Part|Paragraph|Para\.|Rule|§+)"
# Affirmative operative suspension syntax only: bare "waiver" mentions and
# negated boilerplate ("Nothing ... shall be deemed a waiver") must never
# suspend a live clause.
_SUSPEND_SHAPE_A_RE = re.compile(
    rf"(?i)\b{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})\s+"
    r"(?:is|are|shall\s+be|will\s+be)\s+(?:hereby\s+)?(?:suspended|waived|forborne)\b"
)
_SUSPEND_SHAPE_B_RE = re.compile(
    r"(?i)\b(?:suspend(?:s|ed|ing)?|waiv(?:es?|ed|ing)|forbear(?:s|d|ing)?|forbore)\s+"
    r"(?:the\s+)?(?:(?:operation|application|requirements?|provisions?|terms|compliance)\s+(?:of|with)\s+)?"
    rf"{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})"
)
_SUSPEND_SHAPE_C_RE = re.compile(
    r"(?i)\b(?:suspension|waiver|forbearance)\s+of\s+"
    rf"{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})"
)
_SUSPEND_NEG_RE = re.compile(
    r"(?i)(?:\bno\b(?!\.)|\bnot\b|\bnothing\b|\bnor\b|\bnever\b|\bwithout\b|\bcannot\b|\bcan\'t\b)"
    r"[^.\n;]{0,40}\b(?:waiv|suspend|temporar|forbear)"
    r"|\bdeem\w*\b[^.\n;]{0,20}\b(?:waiv|suspend)"
    r"|\bnon-?\s*waiver\b"
)

_MONEY_RE = re.compile(
    r"(?:\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b)\s*[\d,]+(?:\.\d+)?\s*(?:million|billion|thousand|m\b|k\b)?"
    r"|[\d,]+(?:\.\d+)?\s*(?:USD|EUR|GBP)\b", re.I
)
_CUR_RE = re.compile(r"\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b", re.I)
_CUR_CODE = {"$": "USD", "€": "EUR", "£": "GBP", "USD": "USD", "EUR": "EUR", "GBP": "GBP"}
_PCT_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*%", re.I)
_COUNT_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:days?|months?|years?|dollars?|units?|shares?)\b", re.I
)
_SCALE_WORD = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
    "billion": 1e9, "trillion": 1e12,
}
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")

_NEG_DEONTIC_RE = re.compile(
    r"(?i)\b(?:shall\s+not|must\s+not|may\s+not|will\s+not|cannot|can\s+not|"
    r"shall\s+never|must\s+never|is\s+prohibited|are\s+prohibited|"
    r"no\s+party\s+shall|not\s+be\s+permitted)\b"
)
_POS_DEONTIC_RE = re.compile(
    r"(?i)\b(?:shall|must|will|may|is\s+required\s+to|are\s+required\s+to|"
    r"is\s+permitted\s+to)\b"
)

_MIN_ISO = "0000-00-00"
_MAX_ISO = "9999-99-99"


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def _month_num(raw: str) -> int | None:
    return _MONTH_MAP.get((raw or "").strip().lower().rstrip("."))


def _iso_or_none(year: int, month: int, day: int) -> str | None:
    if not (1900 <= year <= 2100):
        return None
    try:
        _dt.date(year, month, day)
    except ValueError:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _match_to_iso(m: re.Match) -> str | None:
    txt = m.group(0)
    mi = _ISO_RE.search(txt)
    if mi:
        return _iso_or_none(int(mi.group(1)), int(mi.group(2)), int(mi.group(3)))
    mi = _MDY_TXT_RE.search(txt)
    if mi:
        mo = _month_num(mi.group(1))
        if mo:
            return _iso_or_none(int(mi.group(3)), mo, int(mi.group(2)))
        return None
    mi = _DMY_TXT_RE.search(txt)
    if mi:
        mo = _month_num(mi.group(2))
        if mo:
            return _iso_or_none(int(mi.group(3)), mo, int(mi.group(1)))
        return None
    mi = _MDY_NUM_RE.search(txt)
    if mi:
        yr = int(mi.group(3))
        if yr < 100:
            yr += 2000 if yr < 70 else 1900
        return _iso_or_none(yr, int(mi.group(1)), int(mi.group(2)))
    return None


def _scan_dates(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for m in _DATE_ANY_RE.finditer(text or ""):
        iso = _match_to_iso(m)
        if iso:
            out.append((iso, m.start(), m.end()))
    return out


def normalize_as_of(raw: str) -> str:
    """Normalize an ``as_of`` stamp (ISO or month-name/numeric) to ISO."""
    s = (raw or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        y, mo, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        iso = _iso_or_none(y, mo, d)
        if iso:
            return iso
        raise ValueError(f"unparseable as_of date: {raw!r}")
    for m in _DATE_ANY_RE.finditer(s):
        if m.group(0).strip(" ,.;:") and len(m.group(0)) >= len(s.strip()) - 2:
            iso = _match_to_iso(m)
            if iso:
                return iso
    hits = _scan_dates(s)
    if hits:
        return hits[0][0]
    raise ValueError(f"unparseable as_of date: {raw!r}")


# ---------------------------------------------------------------------------
# Validity windows
# ---------------------------------------------------------------------------


def _is_recital_cue(text: str, cue_start: int) -> bool:
    """True when a cue dates a cited instrument rather than this one."""
    seg_start = max(
        text.rfind(".", 0, cue_start), text.rfind(";", 0, cue_start),
        text.rfind("\n", 0, cue_start),
    ) + 1
    left = text[seg_start:cue_start]
    if re.search(r"(?i)\bthat\s+certain\b", left):
        return True
    if re.search(r"\bwith\s+an?\s+[A-Z][A-Za-z]*\s*$", left):
        return True
    if "this" in left.lower().split():
        return False
    return bool(re.search(
        r"(?i)\b[A-Za-z]+\s+(?:Agreement|Amendment|Schedule|Exhibit|Addendum)\s*,?\s*$", left
    ))


def _cue_date(
    text: str,
    cue_res: Sequence[re.Pattern],
    *,
    max_gap: int = 40,
    recital_guard: bool = False,
) -> tuple[str | None, str | None]:
    """First ISO date closely following any cue pattern, plus citing window."""
    if not text:
        return None, None
    dates = _scan_dates(text)
    if not dates:
        return None, None
    for cue_re in cue_res:
        for cm in cue_re.finditer(text):
            if recital_guard and _is_recital_cue(text, cm.start()):
                continue
            for iso, ds, de in dates:
                if ds < cm.end():
                    continue
                gap = text[cm.end():ds]
                if len(gap) > max_gap or "\n\n" in gap:
                    break
                window = text[max(0, cm.start() - 20):min(len(text), de + 4)].strip()
                return iso, " ".join(window.split())
    return None, None


def _header_text(doc: Document, limit: int = 1400) -> str:
    if not doc.pages:
        return ""
    return (doc.pages[0].text or "")[:limit]


def _context_around(text: str, needle: str, radius: int = 700) -> str:
    if not text or not needle:
        return (text or "")[:radius]
    low, low_n = text.lower(), needle.lower().strip()
    idx = low.find(low_n[:60]) if len(low_n) > 60 else low.find(low_n)
    if idx < 0:
        words = low_n.split()
        for w in words:
            if len(w) > 5:
                idx = low.find(w)
                if idx >= 0:
                    break
    if idx < 0:
        return text[:radius]
    return text[max(0, idx - radius):idx + len(needle) + radius]


@dataclass(frozen=True)
class TemporalRule:
    """One dated operative rule: value + valid window + filed stamp."""

    doc_id: str
    section_id: str
    value: str | None
    verbatim: str
    page_number: int
    valid_from: str | None
    valid_to: str | None
    filed_at: str | None
    supersedes: tuple[str, ...] = ()
    kind: str = "amend"
    order_index: int = 0
    window_verbatim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "section_id": self.section_id,
            "value": self.value,
            "verbatim": self.verbatim,
            "page_number": self.page_number,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "filed_at": self.filed_at,
            "supersedes": list(self.supersedes),
            "kind": self.kind,
            "order_index": self.order_index,
            "window_verbatim": self.window_verbatim,
        }


def extract_validity(
    doc: Document,
    doc_id: str,
    *,
    section_text: str = "",
    filed_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract ``(valid_from, valid_to, filed_at, is_temp)`` for one instrument.

    Section-local dated language wins over header language; header wins over
    the corpus ``date_iso`` fallback. All bounds cite a grounded window.
    Only domain-neutral cues live in this module; packs/callers pass extra
    deal-room vocabulary (e.g. ``qleric.packs.temporal_cues``) via
    ``from_cues``/``to_cues``/``filed_cues`` (regex strings, tried first).
    """
    header = _header_text(doc)
    full_head = "\n".join([(p.text or "")[:900] for p in doc.pages[:2]])
    section = section_text or ""

    from_res = (*_compile_cues(from_cues), _FROM_DATED_RE, _FROM_REST_RE)
    to_res = (*_compile_cues(to_cues), _TO_CUE_RE)
    filed_res = (*_compile_cues(filed_cues), _FILED_EXPLICIT_RE)

    sec_from, sec_from_win = _cue_date(section, from_res, recital_guard=True)
    sec_to, sec_to_win = _cue_date(section, to_res)
    head_from, head_from_win = _cue_date(header, from_res, recital_guard=True)
    head_to, head_to_win = _cue_date(header, to_res)
    full_from, full_from_win = _cue_date(full_head, from_res, recital_guard=True)
    full_to, full_to_win = _cue_date(full_head, to_res)

    # Explicit from..to pairs pin both bounds at once.
    pair_from: str | None = None
    pair_to: str | None = None
    pair_win = ""
    for blob in (section, header):
        pm = _FROM_TO_PAIR_RE.search(blob)
        if pm:
            d_all = _scan_dates(pm.group(0))
            if len(d_all) >= 2:
                pair_from, pair_to = d_all[0][0], d_all[-1][0]
                pair_win = " ".join(pm.group(0).split())
                break

    valid_from = sec_from or pair_from or head_from or full_from
    from_win = (
        sec_from_win if sec_from else (pair_win if pair_from else (head_from_win or full_from_win or ""))
    )
    valid_to = sec_to or pair_to or head_to or full_to
    to_win = (
        sec_to_win if sec_to else (pair_win if pair_to else (head_to_win or full_to_win or ""))
    )

    filed_at, filed_win = _cue_date(header, filed_res, recital_guard=True)
    if filed_at is None:
        filed_at, filed_win = _cue_date(full_head, filed_res, recital_guard=True)
    if filed_at is None:
        # No explicit filing stamp: a bare Dated line doubles as filed_at.
        filed_at, filed_win = _cue_date(header, (_FILED_DATED_RE,), recital_guard=True)
    if filed_at is None:
        filed_at, filed_win = _cue_date(full_head, (_FILED_DATED_RE,), recital_guard=True)
    if filed_at is None:
        filed_at = filed_fallback
        filed_win = ""
    if valid_from is None:
        valid_from = filed_at
        from_win = filed_win
    if filed_at is None:
        filed_at = valid_from

    # Guard against inverted windows (stray header dates): drop the bound.
    if valid_from and valid_to and valid_to < valid_from:
        valid_to, to_win = None, ""

    # Temporary intent needs affirmative (non-negated) phrasing paired with a
    # bounded window, a title cue, or an operative suspension shape — a bare
    # "waiver" mention in a permanent instrument is not a waiver.
    sec_temp, sec_op = _affirm_temp_flags(section)
    head_temp, head_op = _affirm_temp_flags(header)
    title_line = next((ln.strip() for ln in header.splitlines() if ln.strip()), "")
    title_temp, _ = _affirm_temp_flags(title_line[:160]) if len(title_line) <= 160 else (False, False)
    is_temp = (sec_temp or head_temp) and (
        valid_to is not None or title_temp or sec_op or head_op
    )

    return {
        "valid_from": valid_from,
        "valid_to": valid_to,
        "filed_at": filed_at,
        "is_temp": is_temp,
        "from_verbatim": from_win or "",
        "to_verbatim": to_win or "",
        "filed_verbatim": filed_win or "",
    }


def _coerce_corpus(
    corpus: Any,
) -> CorpusGraph:
    if isinstance(corpus, CorpusGraph):
        return corpus
    from .corpus import build_corpus_graph

    if isinstance(corpus, dict):
        return build_corpus_graph(corpus)
    if isinstance(corpus, (list, tuple)):
        return build_corpus_graph(list(corpus))
    raise TypeError(f"expected CorpusGraph/dict/sequence, got {type(corpus).__name__}")


def _grounded_hit(doc: Document, field: dict) -> dict[str, Any] | None:
    from .core import query

    res = query(doc, [field], None, deep=False)
    ent = (res.get("fields") or {}).get(field.get("name") or "") or {}
    if ent.get("value") is None or not ent.get("grounded"):
        return None
    verb = ent.get("verbatim") or ""
    loc = grounding.locate(verb, doc.pages, exact=True) if verb else None
    if not loc:
        return None
    return {"value": ent.get("value"), "verbatim": verb, "page_number": int(loc["page_number"])}


def _rule_section_id(doc: Document, verbatim: str) -> str:
    try:
        nodes = find_node_for_span(build_tree(doc), verbatim)
    except Exception:
        return ""
    return nodes[0].id if nodes else ""


def _affirm_temp_flags(text: str) -> tuple[bool, bool]:
    """Non-negated temp phrasing / operative suspension shape per clause."""
    has_temp = has_op = False
    for clause in _sentences(text or ""):
        if _SUSPEND_NEG_RE.search(clause):
            continue
        if _TEMP_CUE_RE.search(clause):
            has_temp = True
        if (_SUSPEND_SHAPE_A_RE.search(clause) or _SUSPEND_SHAPE_B_RE.search(clause)
                or _SUSPEND_SHAPE_C_RE.search(clause)):
            has_op = True
            has_temp = True
    return has_temp, has_op


def _suspension_targets(doc: Document) -> list[dict[str, Any]]:
    """Section ids this instrument suspends/waives without restating a value."""
    text = "\n".join(p.text or "" for p in doc.pages)
    targets: list[dict[str, Any]] = []
    for p in _extract_section_patches(text):
        if p.get("op") == "delete":
            targets.append({"canon_id": p.get("canon_id") or "", "verbatim": p.get("verbatim") or ""})
    shapes = (_SUSPEND_SHAPE_A_RE, _SUSPEND_SHAPE_B_RE, _SUSPEND_SHAPE_C_RE)
    for clause in _sentences(text):
        if _SUSPEND_NEG_RE.search(clause):
            continue
        for shape in shapes:
            for sm in shape.finditer(clause):
                verb = " ".join(clause.strip().split())
                if verb and grounding.locate(verb[:300], doc.pages, exact=True):
                    targets.append({"canon_id": _canon_sec_id(sm.group(1)), "verbatim": verb[:300]})
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for t in targets:
        if t["canon_id"] and t["canon_id"] not in seen:
            seen.add(t["canon_id"])
            uniq.append(t)
    return uniq

def _patch_fallback(
    doc: Document,
    full_text: str,
    live_sections: set[str],
    field: dict,
    order_pos: int,
) -> dict[str, Any] | None:
    """Section-patch value for docs whose operative line sits in patch prose."""
    from .resolve.patches import _apply_section_patch

    hit = _apply_section_patch(doc, full_text, live_sections, "", [field], field, i=order_pos)
    if hit is None:
        return None
    verb = (hit.get("verbatim") or "").strip()
    loc = grounding.locate(verb, doc.pages, exact=True) if verb else None
    if not loc:
        return None
    return {
        "value": hit.get("value"),
        "verbatim": verb,
        "page_number": int(loc["page_number"]),
        "target": hit.get("target", ""),
    }


def build_temporal_index(
    corpus: Any,
    field: dict,
    *,
    include_suspensions: bool = True,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> list[TemporalRule]:
    """Index every dated operative rule for ``field`` across the room.

    The index is ordered by ``(valid_from, filed_at, order_index)``. Docs
    with no grounded hit contribute suspension rules only when they name a
    live section alongside suspend/waive language; otherwise they are
    skipped (no value, no claim). Packs/callers may extend the neutral cue
    set via ``from_cues``/``to_cues``/``filed_cues``.
    """
    cg = _coerce_corpus(corpus)
    rules: list[TemporalRule] = []
    live_sections: set[str] = set()

    for order_pos, doc_id in enumerate(cg.ordered_doc_ids):
        cdoc = cg.docs[doc_id]
        doc = cdoc.doc
        full_text = "\n".join(p.text or "" for p in doc.pages)
        hit = _grounded_hit(doc, field)
        if hit is not None:
            sec_id = _rule_section_id(doc, hit["verbatim"])
            if sec_id:
                live_sections.add(_canon_nid(sec_id))
                live_sections.add(_canon_sec_id(sec_id))
            section_ctx = _context_around(full_text, hit["verbatim"])
            vw = extract_validity(doc, doc_id, section_text=section_ctx, filed_fallback=cdoc.date_iso,
                                  from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
            sup = tuple(
                sorted({(p.get("canon_id") or "") for p in _extract_section_patches(full_text) if p.get("canon_id")})
            )
            kind = "waiver" if vw["is_temp"] else ("base" if cdoc.role == "base" and order_pos == 0 else "amend")
            if vw["valid_to"] is not None and vw["is_temp"]:
                kind = "waiver"
            rules.append(TemporalRule(
                doc_id=doc_id,
                section_id=sec_id,
                value=str(hit["value"]),
                verbatim=hit["verbatim"],
                page_number=hit["page_number"],
                valid_from=vw["valid_from"],
                valid_to=vw["valid_to"],
                filed_at=vw["filed_at"],
                supersedes=sup,
                kind=kind,
                order_index=order_pos,
                window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
            ))
            continue
        # No direct hit: section-addressed replace/delete patches targeting
        # live sections still move the operative rule (mirrors resolve()).
        if live_sections:
            patch_hit = _patch_fallback(doc, full_text, live_sections, field, order_pos)
            if patch_hit is not None:
                sec_id = _rule_section_id(doc, patch_hit["verbatim"]) or patch_hit.get("target", "")
                vw = extract_validity(
                    doc, doc_id,
                    section_text=_context_around(full_text, patch_hit["verbatim"]),
                    filed_fallback=cdoc.date_iso,
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                kind = "waiver" if vw["is_temp"] else "amend"
                if patch_hit["value"] is None:
                    kind = "suspension"
                rules.append(TemporalRule(
                    doc_id=doc_id,
                    section_id=sec_id,
                    value=str(patch_hit["value"]) if patch_hit["value"] is not None else None,
                    verbatim=patch_hit["verbatim"],
                    page_number=patch_hit.get("page_number") or 1,
                    valid_from=vw["valid_from"],
                    valid_to=vw["valid_to"],
                    filed_at=vw["filed_at"],
                    supersedes=(patch_hit.get("target", ""),) if patch_hit.get("target") else (),
                    kind=kind,
                    order_index=order_pos,
                    window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
                ))
                continue
        if not include_suspensions:
            continue
        for tgt in _suspension_targets(doc):
            if tgt["canon_id"] not in live_sections:
                continue
            vw = extract_validity(doc, doc_id, section_text=tgt["verbatim"], filed_fallback=cdoc.date_iso,
                                  from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
            loc = grounding.locate(tgt["verbatim"][:200], doc.pages, exact=True)
            rules.append(TemporalRule(
                doc_id=doc_id,
                section_id=tgt["canon_id"],
                value=None,
                verbatim=tgt["verbatim"][:200],
                page_number=int(loc["page_number"]) if loc else 1,
                valid_from=vw["valid_from"],
                valid_to=vw["valid_to"],
                filed_at=vw["filed_at"],
                supersedes=(tgt["canon_id"],),
                kind="suspension",
                order_index=order_pos,
                window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
            ))
            break

    # Forward-fill: undated instruments inherit the nearest earlier dated
    # bound, so mixed dated/undated rooms keep corpus order instead of
    # collapsing dateless later instruments to the start of time.
    raw_from = [r.valid_from or r.filed_at for r in rules]
    last_seen: str | None = None
    shaped: list[TemporalRule] = []
    for pos, r in enumerate(rules):
        vf, fa, vt = r.valid_from, r.filed_at, r.valid_to
        if vf is None and fa is None:
            vf = last_seen
            if r.kind == "suspension" and vt is None:
                # Dateless suspensions are interim: hold only until the next
                # dated instrument speaks (clean handoff on shared bound).
                nxt = next((d for d in raw_from[pos + 1:] if d is not None), None)
                vt = nxt
        if vf is None:
            vf = fa
        if fa is None:
            fa = vf
        if vf is not None:
            last_seen = vf
        shaped.append(replace(r, valid_from=vf, valid_to=vt, filed_at=fa))
    shaped.sort(key=lambda r: (r.valid_from or _MIN_ISO, r.filed_at or _MIN_ISO, r.order_index))
    return shaped


def _active_on(rule: TemporalRule, as_of: str, filed_as_of: str | None) -> bool:
    if (rule.valid_from or _MIN_ISO) > as_of:
        return False
    if rule.valid_to is not None and rule.valid_to < as_of:
        return False
    if filed_as_of is not None and (rule.filed_at or _MAX_ISO) > filed_as_of:
        return False
    return True


def resolve_as_of(
    corpus: Any,
    field: dict,
    as_of: str,
    *,
    filed_as_of: str | None = None,
    include_suspensions: bool = True,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the operative rule for ``field`` on historical date ``as_of``.

    ``corpus`` is a :class:`CorpusGraph`, a ``{doc_id: Document}`` map, or a
    sequence of ``(doc_id, Document[, role])`` tuples. Temporary waivers
    hold only inside ``[valid_from, valid_to]``; after ``valid_to`` the
    room snaps back to the underlying rule automatically. ``$0`` keyless.
    Packs/callers may extend the neutral cue set via ``from_cues``/
    ``to_cues``/``filed_cues`` (see ``qleric.packs.temporal_cues``).
    """
    as_iso = normalize_as_of(as_of)
    filed_iso = normalize_as_of(filed_as_of) if filed_as_of is not None else None
    rules = build_temporal_index(corpus, field, include_suspensions=include_suspensions,
                                 from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
    cg = _coerce_corpus(corpus)

    active = [r for r in rules if _active_on(r, as_iso, filed_iso)]
    chain = [
        {**r.to_dict(), "active": _active_on(r, as_iso, filed_iso)}
        for r in rules
    ]
    # filed_as_of replays historical knowledge: outcome fields must not leak
    # instruments filed after the replay date.
    visible = [r for r in rules if filed_iso is None or (r.filed_at or _MAX_ISO) <= filed_iso]
    if not active:
        return {
            "value": None,
            "grounded": False,
            "verbatim": None,
            "doc_id": None,
            "section_id": None,
            "valid_from": None,
            "valid_to": None,
            "filed_at": None,
            "kind": None,
            "as_of": as_iso,
            "filed_as_of": filed_iso,
            "chain": chain,
            "superseded": [r.value for r in visible if r.value is not None],
            "snapped_back": False,
            "suspended": False,
            "note": "no operative rule on as_of date",
            "mechanisms": ["bitemporal-no-operative"],
            "cost_usd": 0.0,
        }

    winner = active[-1]
    snapped_back = any(
        (r.valid_from or _MIN_ISO, r.filed_at or _MIN_ISO, r.order_index)
        > (winner.valid_from or _MIN_ISO, winner.filed_at or _MIN_ISO, winner.order_index)
        and r.valid_to is not None
        and r.valid_to < as_iso
        for r in visible
    )

    wdoc = cg.docs[winner.doc_id].doc if winner.doc_id in cg.docs else None
    loc_ok = bool(
        wdoc is not None
        and winner.verbatim
        and grounding.locate(winner.verbatim, wdoc.pages, exact=True)
    )
    if winner.value is None or winner.kind == "suspension":
        return {
            "value": None,
            "grounded": False,
            "suspended": True,
            "verbatim": winner.verbatim,
            "doc_id": winner.doc_id,
            "section_id": winner.section_id,
            "valid_from": winner.valid_from,
            "valid_to": winner.valid_to,
            "filed_at": winner.filed_at,
            "kind": winner.kind,
            "as_of": as_iso,
            "filed_as_of": filed_iso,
            "chain": chain,
            "superseded": [r.value for r in visible if r is not winner and r.value is not None],
            "snapped_back": snapped_back,
            "note": "live suspension covers as_of date",
            "mechanisms": ["bitemporal-suspended"],
            "cost_usd": 0.0,
        }

    return {
        "value": winner.value,
        "grounded": loc_ok,
        "verbatim": winner.verbatim,
        "doc_id": winner.doc_id,
        "section_id": winner.section_id,
        "valid_from": winner.valid_from,
        "valid_to": winner.valid_to,
        "filed_at": winner.filed_at,
        "kind": winner.kind,
        "as_of": as_iso,
        "filed_as_of": filed_iso,
        "chain": chain,
        "superseded": [r.value for r in visible if r is not winner and r.value is not None],
        "snapped_back": snapped_back,
        "suspended": False,
        "note": "operative rule on as_of date",
        "mechanisms": ["bitemporal-point-in-time"],
        "cost_usd": 0.0,
    }


# ---------------------------------------------------------------------------
# Grounded semantic impact diff
# ---------------------------------------------------------------------------


def _norm_text(s: str) -> str:
    return grounding.normalize_text_for_matching(s or "")


def _sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s.strip()]
    if not parts and (text or "").strip():
        return [(text or "").strip()]
    return parts


def _head_verbatim(doc: Document, node: Any) -> tuple[str, int]:
    body = ((node.title or "") + "\n" + (node.full_body() or "")).strip()
    for sent in _sentences(body):
        if len(sent) < 8:
            continue
        loc = grounding.locate(sent, doc.pages, exact=True)
        if loc:
            return sent, int(loc["page_number"])
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if len(ln) < 8:
            continue
        loc = grounding.locate(ln, doc.pages, exact=True)
        if loc:
            return ln, int(loc["page_number"])
    return "", 1


def _section_map(doc: Document) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    try:
        root = build_tree(doc)
    except Exception:
        return out
    for node in iter_nodes(root):
        if getattr(node, "level", 0) == 0:
            continue
        cn = _canon_nid(node.id or "")
        if not cn or cn in out:
            continue
        text = f"{node.title or ''}\n{node.full_body() or ''}".strip()
        if len(_norm_text(text)) < 4:
            continue
        verb, pno = _head_verbatim(doc, node)
        out[cn] = {
            "section_id": node.id,
            "text": text,
            "norm": _norm_text(text),
            "verbatim": verb,
            "page_number": pno,
        }
    return out


def _num_norm(raw: str, kind: str) -> tuple[float | None, str, str | None]:
    s = raw.replace(",", "").strip()
    m = re.search(r"[\d]+(?:\.\d+)?", s)
    if not m:
        return None, kind, None
    val = float(m.group(0))
    low = s.lower()
    for word, scale in _SCALE_WORD.items():
        if re.search(rf"\b{re.escape(word)}\b\.?", low):
            val *= scale
            break
    cur = None
    if kind == "money":
        unit = "money"
        cm = _CUR_RE.search(s)
        if cm:
            tok = cm.group(0)
            cur = _CUR_CODE.get(tok, _CUR_CODE.get(tok.upper(), None))
    elif kind == "percent":
        unit = "percent"
    else:
        um = re.search(r"(days?|months?|years?|dollars?|units?|shares?)", low)
        unit = f"count:{um.group(1).rstrip('s')}" if um else "count"
    return val, unit, cur


def _extract_numerics(text: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for kind, rx in (("money", _MONEY_RE), ("percent", _PCT_RE), ("count", _COUNT_RE)):
        for m in rx.finditer(text or ""):
            val, unit, cur = _num_norm(m.group(0), kind)
            if val is None:
                continue
            found.append({
                "raw": m.group(0).strip(),
                "value": val,
                "unit": unit,
                "currency": cur,
                "start": m.start(),
                "end": m.end(),
            })
    # Drop count hits overlapping any money/percent span (same figure, two grammars).
    keep: list[dict[str, Any]] = []
    spans = [(f["start"], f["end"]) for f in found if f["unit"] in ("money", "percent")]
    for f in found:
        if f["unit"] not in ("money", "percent") and any(
            f["start"] < b and a < f["end"] for a, b in spans
        ):
            continue
        keep.append(f)
    keep.sort(key=lambda f: f["start"])
    return keep


def _sentence_for_span(text: str, start: int, end: int) -> str:
    for sent in _sentences(text or ""):
        idx = (text or "").find(sent)
        if idx <= start < idx + len(sent):
            return sent
    return (text or "")[max(0, start - 60):end + 60].strip()


def polarity(text: str) -> str:
    """Deontic polarity of a clause: ``negative``/``positive``/``neutral``."""
    if _NEG_DEONTIC_RE.search(text or ""):
        return "negative"
    if _POS_DEONTIC_RE.search(text or ""):
        return "positive"
    return "neutral"


def _coerce_doc_map(docs: Any) -> dict[str, Document]:
    if isinstance(docs, CorpusGraph):
        return {did: cdoc.doc for did, cdoc in docs.docs.items()}
    if isinstance(docs, dict):
        return dict(docs)
    out: dict[str, Document] = {}
    for entry in docs:
        if len(entry) < 2:
            raise ValueError(f"expected (doc_id, Document[, ...]) tuple, got len={len(entry)}")
        out[str(entry[0])] = entry[1]
    return out


def _operative_latest(
    doc_map: dict[str, Document],
    field: dict,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Latest operative rule per version (open-ended rules outlive lapsed windows)."""
    rules = build_temporal_index(doc_map, field, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
    if not rules:
        return None
    open_rules = [r for r in rules if r.valid_to is None]
    if open_rules:
        w = open_rules[-1]
    else:
        w = max(rules, key=lambda r: (r.valid_to or _MIN_ISO, r.valid_from or _MIN_ISO, r.order_index))
    return {"value": w.value, "verbatim": w.verbatim, "doc_id": w.doc_id}


def diff_corpus_versions(
    v1_docs: Any,
    v2_docs: Any,
    fields: Sequence[dict] = (),
    *,
    max_impacted: int = 100,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministic section-level diff between two room revisions at ``$0``.

    Emits added/deleted/modified sections, numeric threshold deltas,
    deontic polarity flips (``shall`` <-> ``shall not`` ...), downstream
    DAG-impacted sections, and per-field value transitions. Every entry
    cites page-verified verbatims; unverifiable candidates are dropped
    (``false_grounds`` stays ``0.00``). ``from_cues``/``to_cues`` extend
    the neutral cue set for per-field operative transitions.
    """
    m1 = _coerce_doc_map(v1_docs)
    m2 = _coerce_doc_map(v2_docs)

    sec1: dict[str, dict[str, dict[str, Any]]] = {did: _section_map(m1[did]) for did in m1}
    sec2: dict[str, dict[str, dict[str, Any]]] = {did: _section_map(m2[did]) for did in m2}

    added: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    dropped_ug = 0

    def _verified(doc: Document, verb: str) -> bool:
        return bool(verb) and grounding.locate(verb, doc.pages, exact=True) is not None

    for did in sorted(set(m1) | set(m2)):
        s1 = sec1.get(did, {})
        s2 = sec2.get(did, {})
        for cn in sorted(set(s1) - set(s2)):
            e = s1[cn]
            if did in m1 and _verified(m1[did], e["verbatim"]):
                deleted.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
            else:
                dropped_ug += 1
        for cn in sorted(set(s2) - set(s1)):
            e = s2[cn]
            if did in m2 and _verified(m2[did], e["verbatim"]):
                added.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
            else:
                dropped_ug += 1
        for cn in sorted(set(s1) & set(s2)):
            a, b = s1[cn], s2[cn]
            if a["norm"] == b["norm"]:
                continue
            if not (_verified(m1[did], a["verbatim"]) and _verified(m2[did], b["verbatim"])):
                dropped_ug += 1
                continue
            modified.append({
                "doc_id": did, "section_id": b["section_id"],
                "old_page_number": a["page_number"], "new_page_number": b["page_number"],
                "old_verbatim": a["verbatim"], "new_verbatim": b["verbatim"],
                "old_polarity": polarity(a["text"]), "new_polarity": polarity(b["text"]),
            })

    # Cross-instrument patch mapping: v2-only instruments amending v1 sections.
    patch_modified, patch_deleted = _patch_mapped_diffs(m1, m2, sec1)
    for pm in patch_modified:
        if not any(
            m["doc_id"] == pm["doc_id"] and _canon_nid(m["section_id"]) == _canon_nid(pm["section_id"])
            for m in modified
        ):
            modified.append(pm)
    for pd in patch_deleted:
        if not any(
            d["doc_id"] == pd["doc_id"] and _canon_nid(d["section_id"]) == _canon_nid(pd["section_id"])
            for d in deleted
        ):
            deleted.append(pd)

    numeric_changes: list[dict[str, Any]] = []
    polarity_flips: list[dict[str, Any]] = []
    for m in modified:
        did = m["doc_id"]
        old_text = (sec1.get(did, {}).get(_canon_nid(m["section_id"]), {}) or {}).get("text", "")
        new_text = (sec2.get(did, {}).get(_canon_nid(m["section_id"]), {}) or {}).get("text", "")
        if m.get("via_doc_id") and m.get("new_text"):
            new_text = m["new_text"]
        if not old_text and m.get("old_verbatim"):
            old_text = m["old_verbatim"]
        if not new_text and m.get("new_verbatim"):
            new_text = m["new_verbatim"]
        numeric_changes.extend(_numeric_diff(
            did, m["section_id"], old_text, new_text,
            m1.get(did), m2.get(did),
            patch_doc=m2.get(m.get("via_doc_id", "")) if m.get("via_doc_id") else None,
        ))
        sent_flips = _sentence_flips(
            did, m["section_id"], old_text, new_text,
            m1.get(did), m2.get(did),
            m2.get(m.get("via_doc_id", "")) if m.get("via_doc_id") else None,
        )
        polarity_flips.extend(sent_flips)
        if not sent_flips:
            old_pol = m.get("old_polarity") or polarity(old_text)
            new_pol = m.get("new_polarity") or polarity(new_text)
            if old_pol != new_pol and (old_pol != "neutral" or new_pol != "neutral"):
                polarity_flips.append({
                    "doc_id": did, "section_id": m["section_id"],
                    "old_polarity": old_pol, "new_polarity": new_pol,
                    "old_verbatim": m.get("old_verbatim") or "",
                    "new_verbatim": m.get("new_verbatim") or "",
                })

    impacted = _downstream_impacted(m2, sec2, modified, max_impacted=max_impacted)

    field_changes: list[dict[str, Any]] = []
    for f in fields or ():
        h1 = _operative_latest(m1, f, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
        h2 = _operative_latest(m2, f, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
        v1 = h1["value"] if h1 else None
        v2 = h2["value"] if h2 else None
        if v1 == v2:
            continue
        field_changes.append({
            "field": f.get("name"),
            "old_value": v1, "new_value": v2,
            "old_doc_id": h1["doc_id"] if h1 else None,
            "new_doc_id": h2["doc_id"] if h2 else None,
            "old_verbatim": h1["verbatim"] if h1 else "",
            "new_verbatim": h2["verbatim"] if h2 else "",
        })

    return {
        "added": added,
        "deleted": deleted,
        "modified": modified,
        "numeric_changes": numeric_changes,
        "polarity_flips": polarity_flips,
        "impacted": impacted,
        "field_changes": field_changes,
        "docs_added": sorted(set(m2) - set(m1)),
        "docs_removed": sorted(set(m1) - set(m2)),
        "grounded": True,
        "false_grounds": 0,
        "ungrounded_dropped": dropped_ug,
        "cost_usd": 0.0,
        "counts": {
            "added": len(added), "deleted": len(deleted), "modified": len(modified),
            "numeric_changes": len(numeric_changes), "polarity_flips": len(polarity_flips),
            "impacted": len(impacted), "field_changes": len(field_changes),
        },
    }


def _patch_mapped_diffs(
    m1: dict[str, Document],
    m2: dict[str, Document],
    sec1: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map v2-only patch instruments onto v1 sections; deletes route to deleted."""
    out: list[dict[str, Any]] = []
    gone: list[dict[str, Any]] = []
    new_docs = [did for did in m2 if did not in m1]
    if not new_docs:
        return out, gone
    for did in sorted(new_docs):
        doc = m2[did]
        full = "\n".join(p.text or "" for p in doc.pages)
        patches = _extract_section_patches(full)
        if not patches:
            continue
        for p in patches:
            canon = p.get("canon_id") or ""
            if not canon:
                continue
            for tgt_did in sorted(m1):
                for cn, entry in sec1.get(tgt_did, {}).items():
                    if _canon_sec_id(entry["section_id"]) != canon and cn != canon:
                        continue
                    loc_old = grounding.locate(entry["verbatim"], m1[tgt_did].pages, exact=True)
                    if not loc_old:
                        continue
                    if p.get("op") == "delete":
                        del_verb = (p.get("verbatim") or "").strip()
                        loc_del = grounding.locate(del_verb, doc.pages, exact=True) if del_verb else None
                        if not loc_del:
                            continue
                        gone.append({
                            "doc_id": tgt_did, "section_id": entry["section_id"],
                            "page_number": entry["page_number"],
                            "verbatim": entry["verbatim"],
                            "via_doc_id": did, "via_op": "delete",
                            "deletion_verbatim": del_verb,
                            "deletion_page_number": int(loc_del["page_number"]),
                        })
                        continue
                    new_verb = (p.get("body") or p.get("verbatim") or "").strip()
                    if len(new_verb) > 400:
                        new_verb = new_verb[:400].rsplit(" ", 1)[0]
                    loc_new = grounding.locate(new_verb, doc.pages, exact=True) if new_verb else None
                    if not loc_new:
                        continue
                    new_text = p.get("body") or p.get("verbatim") or ""
                    old_entry_text = entry["text"]
                    if _norm_text(new_text) == _norm_text(old_entry_text):
                        continue
                    out.append({
                        "doc_id": tgt_did, "section_id": entry["section_id"],
                        "old_page_number": entry["page_number"],
                        "new_page_number": int(loc_new["page_number"]),
                        "old_verbatim": entry["verbatim"], "new_verbatim": new_verb,
                        "old_polarity": polarity(old_entry_text),
                        "new_polarity": polarity(new_text),
                        "new_text": new_text,
                        "via_doc_id": did,
                        "via_op": p.get("op"),
                    })
    # Dedupe: one row per (doc, section).
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for e in out:
        dedup.setdefault((e["doc_id"], _canon_nid(e["section_id"])), e)
    dedup_gone: dict[tuple[str, str], dict[str, Any]] = {}
    for e in gone:
        dedup_gone.setdefault((e["doc_id"], _canon_nid(e["section_id"])), e)
    return list(dedup.values()), list(dedup_gone.values())


_WORD3_RE = re.compile(r"[a-z0-9]{3,}")


def _tok_set(s: str) -> set[str]:
    return {t for t in _WORD3_RE.findall((s or "").lower()) if not t.isdigit()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _num_close(o: dict[str, Any], n: dict[str, Any]) -> bool:
    if abs(o["value"] - n["value"]) > max(1e-9, 1e-6 * max(abs(o["value"]), abs(n["value"]))):
        return False
    co, cn = o.get("currency"), n.get("currency")
    return co == cn or co is None or cn is None


def _num_context(text: str, start: int, end: int, radius: int = 40) -> set[str]:
    window = (text or "")[max(0, start - radius):end + radius]
    return _tok_set(window)


def _align_sentence_pairs(old_text: str, new_text: str) -> list[tuple[str, str]]:
    """Greedy token-Jaccard sentence alignment across a changed section."""
    olds = [s for s in _sentences(old_text) if len(s) >= 8]
    news = [s for s in _sentences(new_text) if len(s) >= 8]
    # Exact matches carry no flip; cancel them first (multiset, in order).
    rem_o = list(olds)
    avail_n = list(news)
    for o in olds:
        if o in avail_n:
            rem_o.remove(o)
            avail_n.remove(o)
    pairs: list[tuple[str, str]] = []
    still_n = list(avail_n)
    for o in rem_o:
        o_tok = _tok_set(o)
        best: str | None = None
        best_sim = 0.3
        for n in still_n:
            sim = _jaccard(o_tok, _tok_set(n))
            if sim > best_sim:
                best, best_sim = n, sim
        if best is not None:
            pairs.append((o, best))
            still_n.remove(best)
    return pairs


def _sentence_flips(
    doc_id: str,
    section_id: str,
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    patch_doc: Document | None,
) -> list[dict[str, Any]]:
    """Deontic flips per aligned sentence pair (both sides page-verified)."""
    out: list[dict[str, Any]] = []
    for o_sent, n_sent in _align_sentence_pairs(old_text, new_text):
        old_pol, new_pol = polarity(o_sent), polarity(n_sent)
        if old_pol == new_pol or (old_pol == "neutral" and new_pol == "neutral"):
            continue
        if old_doc is None or not grounding.locate(o_sent, old_doc.pages, exact=True):
            continue
        located_new = (
            (new_doc is not None and grounding.locate(n_sent, new_doc.pages, exact=True))
            or (patch_doc is not None and grounding.locate(n_sent, patch_doc.pages, exact=True))
        )
        if not located_new:
            continue
        out.append({
            "doc_id": doc_id, "section_id": section_id,
            "old_polarity": old_pol, "new_polarity": new_pol,
            "old_verbatim": o_sent, "new_verbatim": n_sent,
        })
    return out


def _numeric_diff(
    doc_id: str,
    section_id: str,
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    patch_doc: Document | None = None,
) -> list[dict[str, Any]]:
    old_nums = _extract_numerics(old_text)
    new_nums = _extract_numerics(new_text)
    out: list[dict[str, Any]] = []

    def _cite(doc: Document | None, text: str, start: int, end: int) -> str:
        sent = _sentence_for_span(text, start, end)
        if doc is not None and sent and grounding.locate(sent, doc.pages, exact=True):
            return sent
        return ""

    # Align per unit class: cancel value-exact figures first (insertion-safe),
    # then pair leftovers by surrounding-context similarity.
    by_unit_old: dict[str, list[dict[str, Any]]] = {}
    by_unit_new: dict[str, list[dict[str, Any]]] = {}
    for n in old_nums:
        by_unit_old.setdefault(n["unit"], []).append(n)
    for n in new_nums:
        by_unit_new.setdefault(n["unit"], []).append(n)

    def _cite_new(n: dict[str, Any]) -> str:
        return _cite(new_doc, new_text, n["start"], n["end"]) or (
            _cite(patch_doc, new_text, n["start"], n["end"]) if patch_doc is not None else ""
        )

    for unit in sorted(set(by_unit_old) | set(by_unit_new)):
        olds = list(by_unit_old.get(unit, []))
        news = list(by_unit_new.get(unit, []))
        # Pass 1: cancel exact (value + currency) figures in order.
        rem_o: list[dict[str, Any]] = []
        avail_n: list[dict[str, Any]] = list(news)
        for o in olds:
            hit = next((n for n in avail_n if _num_close(o, n)), None)
            if hit is None:
                rem_o.append(o)
            else:
                avail_n.remove(hit)
        # Pass 2: pair leftovers by context similarity (greedy, deterministic).
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(old_text, o["start"], o["end"])
            best: dict[str, Any] | None = None
            best_sim = 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(new_text, n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            o_cite = _cite(old_doc, old_text, o["start"], o["end"])
            n_cite = _cite_new(n)
            if not o_cite or not n_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "modified",
                "old_raw": o["raw"], "new_raw": n["raw"],
                "old_value": o["value"], "new_value": n["value"],
                "old_verbatim": o_cite, "new_verbatim": n_cite,
            })
        for o in rem_o:
            if id(o) in paired_o:
                continue
            o_cite = _cite(old_doc, old_text, o["start"], o["end"])
            if not o_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "removed",
                "old_raw": o["raw"], "new_raw": None,
                "old_value": o["value"], "new_value": None,
                "old_verbatim": o_cite, "new_verbatim": "",
            })
        for n in still_n:
            n_cite = _cite_new(n)
            if not n_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "added",
                "old_raw": None, "new_raw": n["raw"],
                "old_value": None, "new_value": n["value"],
                "old_verbatim": "", "new_verbatim": n_cite,
            })
    return out


def _downstream_impacted(
    m2: dict[str, Document],
    sec2: dict[str, dict[str, dict[str, Any]]],
    modified: list[dict[str, Any]],
    *,
    max_impacted: int,
) -> list[dict[str, Any]]:
    """Sections in v2 citing or overridden by changed sections (DAG follow)."""
    if not modified or max_impacted <= 0:
        return []
    by_doc: dict[str, set[str]] = {}
    for m in modified:
        by_doc.setdefault(m["doc_id"], set()).add(_canon_nid(m["section_id"]))
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _emit(peer_did: str, label: str, page: int, verb: str, via: str) -> None:
        peer = m2.get(peer_did)
        if peer is None or len(out) >= max_impacted:
            return
        key = (peer_did, _canon_nid(label))
        if key in seen or not verb or not grounding.locate(verb, peer.pages, exact=True):
            return
        seen.add(key)
        out.append({
            "doc_id": peer_did, "section_id": label,
            "page_number": page, "verbatim": verb, "via": [via],
        })
    for did in sorted(by_doc):
        doc = m2.get(did)
        if doc is None:
            continue
        try:
            graph = build_graph(doc)
        except Exception:
            continue
        changed = by_doc[did]
        neighbor_canons: set[str] = set()
        for cn in changed:
            for edge in graph.outgoing.get(cn, ()):
                neighbor_canons.add(_canon_nid(edge.target_id))
            for edge in graph.incoming_overrides.get(cn, ()):
                neighbor_canons.add(_canon_nid(edge.source_id))
            # Reverse xref scan: sections pointing at a changed section.
            for src_c, edges in graph.outgoing.items():
                for edge in edges:
                    if _canon_nid(edge.target_id) == cn:
                        neighbor_canons.add(src_c)
        neighbor_canons -= changed
        for cn in sorted(neighbor_canons):
            node = graph.nodes_by_canon.get(cn)
            entry = sec2.get(did, {}).get(cn)
            label = node.id if node is not None else (entry["section_id"] if entry else cn)
            key = (did, _canon_nid(label))
            if key in seen or len(out) >= max_impacted:
                continue
            verb = entry["verbatim"] if entry else ""
            if not verb and node is not None:
                verb, _ = _head_verbatim(doc, node)
            if not verb or not grounding.locate(verb, doc.pages, exact=True):
                continue
            seen.add(key)
            out.append({
                "doc_id": did, "section_id": label,
                "page_number": entry["page_number"] if entry else 1,
                "verbatim": verb,
                "via": sorted(changed),
            })
    # Cross-file pass: overrides and attachment references propagate across files.
    try:
        from .corpus import build_corpus_graph
        from .corpus.closure import _node_key_variants
    except Exception:
        return out
    try:
        cg = build_corpus_graph(m2)
    except Exception:
        return out
    variant_by_doc = {
        did: {v for cn in changed for v in _node_key_variants(cn)}
        for did, changed in by_doc.items()
    }
    for ov in cg.cross_doc_overrides:
        if ov.target_doc_id not in variant_by_doc or ov.source_doc_id == ov.target_doc_id:
            continue
        tv = _node_key_variants(ov.target_section_id or "")
        if not (tv & variant_by_doc[ov.target_doc_id]):
            continue
        src_doc = m2.get(ov.source_doc_id)
        if src_doc is None:
            continue
        try:
            nodes = find_node_for_span(build_tree(src_doc), ov.source_verbatim)
        except Exception:
            nodes = []
        label = nodes[0].id if nodes else f"patch:{ov.target_section_id}"
        loc = grounding.locate(ov.source_verbatim, src_doc.pages, exact=True)
        _emit(ov.source_doc_id, label, int(loc["page_number"]) if loc else 1,
              ov.source_verbatim, f"{ov.target_doc_id}#{ov.target_section_id}")
    for e in cg.resolved_gaps:
        # Outward: a changed section cites a peer attachment section.
        if (e.citing_doc_id in by_doc
                and _canon_nid(e.source_node_id) in by_doc[e.citing_doc_id]
                and e.target_doc_id != e.citing_doc_id):
            tgt = m2.get(e.target_doc_id)
            loc = grounding.locate(e.target_verbatim, tgt.pages, exact=True) if tgt else None
            _emit(e.target_doc_id, e.target_node_id,
                  int(loc["page_number"]) if loc else e.target_page,
                  e.target_verbatim, f"{e.citing_doc_id}#{e.source_node_id}")
        # Inward: a peer section cites into a changed section.
        if (e.target_doc_id in by_doc
                and _canon_nid(e.target_node_id) in by_doc[e.target_doc_id]
                and e.citing_doc_id != e.target_doc_id):
            _emit(e.citing_doc_id, e.source_node_id, e.citing_page,
                  e.citing_verbatim, f"{e.target_doc_id}#{e.target_node_id}")
    return out
