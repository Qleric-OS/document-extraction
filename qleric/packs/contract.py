"""Contract pack: CUAD-aligned. Local anchors for dates/law, LLM for clauses.

Column mapping from CUAD master_clauses.csv: Agreement Date, Effective Date,
Expiration Date, Governing Law -> local spans. Termination For Convenience,
Renewal Term, Non-Compete, Exclusivity, Most Favored Nation -> llm with
escalate (small model first, MODEL_BIG on miss/ungrounded).

Governing-law jurisdiction grammar is truth-mined (see
evals/law_grammar_coverage.md): 409/433 CUAD answers exact, 0 real misses.
"""
from __future__ import annotations

import functools
import re as _re
from qleric.layout.sentences import _sentences
from qleric.primitives import date as _D
from qleric.primitives import period as _P
from qleric.primitives.entity import _ed1, is_proper_noun_phrase
from qleric.primitives.period import clean_renewal, clean_notice
from qleric.primitives.obligation import (
    DISQUALIFY as P5_DISQUALIFY,
    STRONG as P5_STRONG,
    WEAK as P5_WEAK,
    CATEGORIES as P5_CATEGORIES,
    find_unheaded as P5_find_unheaded,
    clean_termination,
    verdict_for,
)

_FILING_SRC = _re.compile(r"(?i)^\s*source\s*:.*\b(10-K|10-Q|8-K|S-1|20-F|485BPOS)\b.*$")
_EDGAR_STAMP = _re.compile(r"\d{1,2}/\d{1,2}/\d{2,4},\s+\d{1,2}:\d{2}\s+[AP]M\s+Document\s+\S+")


def clean_filing_lines(t: str) -> str:
    """Strip SEC/CUAD filing metadata source lines."""
    return "\n".join(ln for ln in t.splitlines() if not _FILING_SRC.match(ln))


def clean_edgar_stamp(t: str) -> str:
    """Strip print-to-PDF running EDGAR header stamps."""
    return _EDGAR_STAMP.sub("", t)


def clean_sec_context(t: str) -> str:
    """Strip both SEC filing source lines and EDGAR running stamps."""
    return clean_filing_lines(clean_edgar_stamp(t))


def _has_termination_grant(val: str) -> bool:
    """A granting sentence names termination + a convenience marker, no disqualifier."""
    for s in _sentences(val):
        if not _re.search(r"terminat\w*", s, _re.IGNORECASE):
            continue
        marked = _re.search(P5_STRONG, s, _re.IGNORECASE) or _re.search(P5_WEAK, s, _re.IGNORECASE)
        if not marked:
            continue
        if _re.search(P5_DISQUALIFY, s, _re.IGNORECASE):
            continue
        return True
    return False

# Multi-word jurisdictions from CUAD truth (not guessed). Used by
# clean_jurisdiction() to keep "England and Wales" whole and cut
# "Ontario and ..." trailing noise.
MULTI_JURISDICTIONS = frozenset({
    "New York", "New Jersey", "New Mexico", "New Hampshire",
    "North Carolina", "South Carolina", "North Dakota", "South Dakota",
    "Hong Kong", "Costa Rica", "Sri Lanka", "Dominican Republic",
    "South Africa", "South Korea", "New Zealand", "Papua New Guinea",
    "Saudi Arabia", "United States", "United Kingdom", "England and Wales",
    "District of Columbia", "British Columbia", "People's Republic of China",
    "Nova Scotia", "Rhode Island", "West Virginia", "Czech Republic",
    "Federal Republic of Germany", "Republic of Kazakhstan",
    "Republic of South Africa", "El Salvador", "Burkina Faso", "Sierra Leone",
})

_JUR_STOP = frozenset({
    "and", "the", "of", "federal", "as", "applicable", "without", "internal",
    "exclusive", "substantive", "laws", "law", "state", "province",
    "commonwealth", "district", "republic",
})

_STATE_WORDS = ("state", "province", "commonwealth", "district", "republic", "federal")


def clean_jurisdiction(raw: str | None) -> str | None:
    """Trim a captured jurisdiction: cut suffixes, keep multi-word wholes."""
    if not raw:
        return None
    aliases = {"prc": "People's Republic of China", "usa": "United States",
               "uk": "United Kingdom", "u.s.": "United States", "u.k.": "United Kingdom"}
    demonyms = {"italian": "Italy", "english": "England", "french": "France",
                "german": "Germany", "spanish": "Spain", "dutch": "Netherlands",
                "chinese": "China", "japanese": "Japan", "canadian": "Canada",
                "australian": "Australia", "indian": "India", "brazilian": "Brazil",
                 "mexican": "Mexico", "russian": "Russia", "israeli": "Israel",
                 "colombian": "Colombia"}
    g = _re.sub(r"\s*[,;].*$", "", raw).strip()
    if g.lower().strip(" .") in aliases:
        return aliases[g.lower().strip(" .")]
    if g.lower().strip(" .") in demonyms:
        return demonyms[g.lower().strip(" .")]
    parts = g.split()
    while parts and parts[0].lower() in ("and", "construed", "governed"):
        parts.pop(0)
    if not parts:
        return None
    low = {j.lower(): j for j in MULTI_JURISDICTIONS}
    joined = " ".join(parts)
    if joined.lower() in low:
        return low[joined.lower()]
    for length in (4, 3, 2):
        if len(parts) >= length:
            cand = " ".join(parts[:length])
            if cand.lower() in low:
                return low[cand.lower()]
    # "State of X" the patterns didn't consume (typo: "Sate of Colorado"):
    # drop the state-word, keep the jurisdiction.
    if (len(parts) >= 3 and parts[1].lower() == "of"
             and (parts[0].lower() in _STATE_WORDS
                  or (len(parts[0]) >= 3 and any(_ed1(parts[0].lower(), s) for s in _STATE_WORDS)))):
         parts = parts[2:]
         if not parts:
             return None
    out = []
    for piece in parts:
        if piece.lower().strip(".,") in _JUR_STOP:
            break
        out.append(piece)
    val = " ".join(out)
    if not val:
        return None
    # proper-noun shape: every word capitalized or a small connector;
    # kills "ECOPETROL found in", lone "that"/"any", stray verbs
    if not is_proper_noun_phrase(val):
        return None
    return val.title() if val.isupper() else val

_NOTICE_NUM = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
               r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
               r"thirty|forty|fifty|sixty|eighty|ninety|\d+)")
# Duration core. Intra-duration whitespace is spaces/tabs only: a number and its
# unit split across lines ("successive one\\ndays...") must not fuse into "1 day".
_NOTICE_DUR = (_NOTICE_NUM + r"(?:[ \t]*\(\d+\))?[ \t]*-?[ \t]*"
               r"(?:days?|months?|weeks?|years?)(?:'s?)?")
_NOTICE_NW = r"(?:notic\w*|notif\w*)"
_NOTICE_TAIL = (r"(?:prior\s+|before\s+|preceding\s+|previous\s+|advance\s+|following\s+"
                r"|of\s+the\s+(?:conclusion|end)\b|to\s+the\s+end)")
_NOTICE_VETO = r"(?![^.]*?(?:breach|cure|cured|curing|default\w*|failure\s+to))"
_NOTICE_ATAR = r"(?![^.]*?\bat\s+any\s+time\b)"
_NOTICE_REN = (r"(?:renew\w*|non-?renewal|expir\w*|extension|extend\w*|evergreen|"
               r"terms?\b)")
_NOTICE_AUTOREN = (r"(?:automat\w*\s+renew\w*|renew\w*\s+automat\w*|auto-?renew\w*|"
                   r"evergreen)")
_NOTICE_NONREN = r"(?:non-?renew\w*|not\s+to\s+renew)"
_NOTICE_SH1 = ("(" + _NOTICE_DUR + r")\s*" + _NOTICE_TAIL + r"?(?:written\s+)?"
               + _NOTICE_NW)
_NOTICE_SH2 = (_NOTICE_NW + r"[^.]{0,120}?(?:at\s+least\s+|not\s+less\s+than\s+|"
               r"no\s+fewer\s+than\s+)?(" + _NOTICE_DUR + r")\s*" + _NOTICE_TAIL)
_NOTICE_SH2B = (_NOTICE_NW + r"[^.]{0,120}?(?:of\s+not\s+less\s+than\s+|of\s+at\s+least\s+)"
                r"(" + _NOTICE_DUR + r")\b")
# Tier 0: the canonical non-renewal clause lives in the auto-renewal sentence.
# Tier 1: renewal/term-scoped notice, excluding at-any-time (TFC) grants.
# Tier 2: any termination notice (general-termination truths like Euromedia).
_NOTICE_T0 = (r"(?<![^.])" + _NOTICE_ATAR + _NOTICE_VETO + r"(?=[^.]*?" + _NOTICE_AUTOREN + r")"
              r"(?=[^.]*?" + _NOTICE_NONREN + r")"
              r"[^.]*?(" + _NOTICE_DUR + r")\s*" + _NOTICE_TAIL)
_NOTICE_MAIN = (r"(?<![^.])" + _NOTICE_ATAR + _NOTICE_VETO + r"(?=[^.]*?" + _NOTICE_REN + r")"
                r"[^.]*?(?:" + _NOTICE_SH1 + r"|" + _NOTICE_SH2 + r"|"
                + _NOTICE_SH2B + r")")
_NOTICE_ALT = (r"(?<![^.])" + _NOTICE_VETO + r"[^.]*?(?:" + _NOTICE_SH1 + r"|" + _NOTICE_SH2 + r"|"
               + _NOTICE_SH2B + r")")
_RENEW_VETO = r"(?![^.]*?(?:breach|cure|cured|curing|default\w*|failure\s+to))"
_RENEW_PRE = r"(?:(?!(?:for|of|and|the|to|in|on|a|an|per|each|or|nor|successive)\s)\w+\s+)?"
_RENEW_SPECIAL = r"(?:annual(?:ly)?\s+(?:periods?|terms?)|month\s*(?:-\s*)?to\s*(?:-\s*)?month)"
_RENEW_DUR = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
              r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
              r"thirty|forty|fifty|sixty|eighty|ninety|\d+)(?:[ \t]*\(\d+\))?[ \t]*-?"
              r"[ \t]*(?:days?|months?|weeks?|years?)(?:'s?)?")
# Renewal needs a license-area anchor nearby for open-ended grants
# ("in perpetuity", "unlimited terms") to count as renewal periods.
_RENEW_CTX = r"(?=[^.]*?(?:renew\w*|extend\w*|successive|evergreen|auto\w*))"
_RENEW_MAIN = (_RENEW_VETO
               + r"((?:unlimited\s+(?:number\s+of\s+)?(?:successive\s+)?(?:terms?|renewals?|periods?))"
               + r"|(?:" + _RENEW_PRE
               + r"successive\s+(?:[A-Za-z0-9'\u2019\-]+\s+){0,3}?" + _RENEW_DUR + r")"
               + r"|(?:" + _RENEW_CTX + r"(perpetu\w*)))")
_RENEW_ALT = [(_RENEW_VETO + r"(" + _RENEW_PRE
               + r"(?:automat\w*\s+renew\w*|renew\w*\s+automat\w*|auto-?renew\w*|renew\w*|successive|extend\w*|renewal)"
               + r"(?:(?!\binitial\s+term\b)[\s\S]){0,120}?" + _RENEW_DUR + r")"),
              r"(" + _RENEW_SPECIAL + r")",
              r"\b(perpetu\w*)"]
_CAP_DELTA = _re.compile(
    r"(?i)\b(?:increased|decreased|adjusted|raised|lowered)\b"
    r".{0,60}?\bfrom\b.{0,100}?\bto\b.{0,100}?\$")
_cap_verdict = verdict_for("cap_on_liability")


def _clean_cap(raw: str | None) -> str | None:
    """Cap verdict: an in-clause change statement naming its new value counts.

    Direction-neutral (increase or decrease); requires the post-"to" amount,
    so bare deltas ("increased by $5M" — no new total stated) still fall
    through to P5, which rejects them. Never touches shared P5 machinery.
    """
    if raw and _CAP_DELTA.search(raw):
        return raw
    return _cap_verdict(raw)


_CAP_SUBJECT = _re.compile(r"(?i)\b(?:liab\w*|cap)\b")


def _cap_fallback(text: str) -> str | None:
    """Unheaded fallback: standard P5 unheaded first, else explicit cap-delta sentences."""
    hit = P5_find_unheaded(text, category="cap_on_liability")
    if hit:
        return hit
    for sent in _sentences(text):
        if _CAP_SUBJECT.search(sent) and _CAP_DELTA.search(sent):
            return sent
    return None


_MONTH_RE = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_D_BOUND = r"(?<![\d/\-][0-9])"
_D_BOUND_DOT = r"(?<![\d/\-.][0-9])"
_AGREE_DATE = (
    r"("
    r"[0-9](?:"
    + _D_BOUND + r"(?:(?<=0)[1-9]|(?<=1)[0-2]|(?<=[1-9]))[/\-.][0-9]{1,2}[/\-.](?:\d{2}|(?:19|20)\d{2})(?![\d/\-])"
    r"|[0-9]?(?:st|nd|rd|th)?\s+" + _MONTH_RE + r"\.?\s*,?\s*(?:19|20)[0-9]{2}"
    r"|[0-9]?(?:st|nd|rd|th) day of " + _MONTH_RE + r"\.?\,?\s*(?:19|20)[0-9]{2}"
    r"|" + _D_BOUND + r"(?:(?<=1)9|(?<=2)0)\d{2}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])(?![\d/\-])"
    r"|" + _D_BOUND_DOT + r"(?:(?<=1)[3-9]|(?<=2)[0-9]|(?<=3)[01])[/\-.](?:0?[1-9]|1[0-2])[/\-.](?:\d{2}|(?:19|20)\d{2})(?![\d/\-])"
    r")"
    r"|" + _MONTH_RE + r"\.? [0-9]{1,2}(?:st|nd|rd|th)?\s*,?\s*(?:19|20)[0-9]{2}"
    r")"
)
# Recital-mining windows for single-field expiration queries (core carries no
# pack import: the patterns travel on the field via start_mine, tried in
# order, most precise first).
_START_MINE = [{"window": r"(?i)(?:entered into|dated|effective)\s+as\s+of\b.{0,80}",
               "pattern": _AGREE_DATE},
              {"window": r".{0,80}\(\s*(?:the\s+)?\"Effective Date\"\s*\)",
               "pattern": _AGREE_DATE},
              {"window": r"(?i)effective\s+date\s*:?\s*.{0,60}",
               "pattern": _AGREE_DATE},
              {"window": r".{0,100}\bby\s+and\s+between\b",
               "pattern": _AGREE_DATE},
              {"window": r"(?i)made\s+between\b.{0,80}",
               "pattern": _AGREE_DATE}]

_PERPETUAL_VETO = _re.compile(
    r"(?i)(?:perpetu\w*\s+(?:[\w,\-]+\s+){0,3}licen[cs]e\b|licen[cs]e\s+(?:grant|rights)\s+(?:are|is|shall\s+be)\s+perpetu\w*|intellectual\s+property|\bpatent\b|\bcopyright\b|trade\s+secret)"
)
_DATED = _re.compile(r"(?im)^\s*dated\s+.+")
_META_HEAD = _re.compile(r"(?i)\b(?:dated|date)\b[^.]{0,30}\d")
_OPERATIVE_NOUN = _re.compile(r"(?i)expir|effective|terminat|matur|end\s+date")


def _clean_expiration(raw: str | None) -> str | None:
    if raw and _re.fullmatch(r"(?i)\s*perpetu(?:al(?:ly)?|ity)\s*", raw):
        return "perpetual"
    return raw


def _parse_date_safe(value: str | None):
    try:
        return _D.parse_date(value) if value else None
    except Exception:
        return None


def _is_stated_end(value: str | None, verbatim: str | None, field: dict,
                   mechanisms, *refs: str | None, is_anchored) -> bool:
    if not is_anchored(verbatim, field, mechanisms):
        return False
    v = _parse_date_safe(value)
    if v is None:
        return False
    parsed = [p for r in refs if r for p in (_parse_date_safe(r),) if p is not None]
    if not parsed:
        return True
    return v > max(parsed)


class _TermEndCompute:
    """Contract-owned single-doc and cross-doc term/expiration compute hook."""

    def sibling_fields(self) -> list[dict]:
        return [f for f in FIELDS if f["name"] in ("effective_date", "agreement_date")]

    def is_metadata_span(self, verbatim: str) -> bool:
        return bool(_META_HEAD.search(verbatim) and not _OPERATIVE_NOUN.search(verbatim))

    def is_echo(self, value: str | None, starts: list[str | None]) -> bool:
        v = _parse_date_safe(value)
        return v is not None and any(v == _parse_date_safe(s) for s in starts if s)

    def find_conflict(self, texts: list[str], roles: list[str | None]) -> list[dict] | None:
        by_count: dict[int, list[tuple[int, str]]] = {}
        for i, text in enumerate(texts):
            if i == 0 or not (roles[i] or "").startswith("amend") or _DATED.search(text):
                continue
            for k, sent in _P.find_counts(text):
                by_count.setdefault(k, []).append((i, sent))
        if len(by_count) >= 2:
            return [{"doc": di, "verbatim": s} for k in sorted(by_count)
                    for di, s in by_count[k][:1]]
        return None

    def compute_cross_doc(self, texts: list[str], starts: list[str | None],
                          roles: list[str | None]) -> tuple[str, list[dict]] | None:
        return _P.renewal_end(texts, starts, roles)

    def compute_single(self, text: str, results: dict, field: dict,
                       *, is_anchored) -> tuple[str, str, str] | None:
        cur_hit = results.get(field["name"]) or {}
        cur = cur_hit.get("value")
        if cur is not None and _re.match(r"(?i)^\s*perpetu\w*\s*$", cur):
            if not _PERPETUAL_VETO.search(cur_hit.get("verbatim") or ""):
                return None  # literal perpetuity beats arithmetic (outside license/IP context)
        start_hit = results.get("effective_date") or {}
        agree_hit = results.get("agreement_date") or {}
        start = start_hit.get("value")
        agree = agree_hit.get("value")
        start_conf = start_hit.get("confidence") or "high"
        agree_conf = agree_hit.get("confidence") or "high"
        if not start and not agree:
            from qleric.core import query as _query
            from qleric.documents import Document as _Doc, Page as _Page
            sib_res = _query(_Doc(format="TXT", pages=[_Page(number=1, text=text)]),
                             self.sibling_fields(), None, deep=False)["fields"]
            sib_eff = sib_res.get("effective_date") or {}
            sib_agr = sib_res.get("agreement_date") or {}
            start = sib_eff.get("value")
            agree = sib_agr.get("value")
            start_conf = sib_eff.get("confidence") or "high"
            agree_conf = sib_agr.get("confidence") or "high"
        if not start and not agree:
            for spec in _START_MINE:
                for rm in _re.finditer(spec["window"], text):
                    dm = _re.search(spec["pattern"], rm.group(0), _re.IGNORECASE)
                    if dm:
                        agree = dm.group(0)
                        agree_conf = "low"
                        break
                if agree:
                    break
        if cur is not None and _is_stated_end(
            cur, cur_hit.get("verbatim"), field, cur_hit.get("_mechanisms"),
            start, agree, is_anchored=is_anchored,
        ):
            if cur_hit.get("confidence") == "low":
                st = _P.stated_end(text, start, agree, return_tier=True)
                if st and st[2] == "high" and _parse_date_safe(st[0]) == _parse_date_safe(cur):
                    return (cur, cur_hit.get("verbatim") or st[1], "high")
            return None
        got3 = _P.stated_end(text, start, agree, return_tier=True)
        if got3:
            return got3
        if start or agree:
            got3 = _P.term_end(text, start, agree, return_tier=True,
                               start_conf=start_conf, agree_conf=agree_conf)
            if got3:
                return got3
        got = _P.indefinite_term(text, start, agree)
        if got:
            return (got[0], got[1], "high")
        return None


_TERM_END_COMPUTE = _TermEndCompute()
FIELDS = [
    {"name": "agreement_date", "strategy": "local", "hint": "date the agreement was signed",
     "anchors": ["agreement date", "dated as of", "dated", "date of agreement",
                 "entered into", "effective date"],
     "retrieve": ["agreement date", "dated as of", "entered into", "date of agreement", "effective date"],
     "clean_context": clean_sec_context,
     "normalize": _AGREE_DATE,
     "reject": r"^\d{1,2}\.\d{1,2}\.\d{2}$",
     "reject_span": r"(?i)^\s*source:",
     "value_first": True,
     "share_value": True},
    {"name": "effective_date", "strategy": "local", "hint": "when the agreement takes effect",
     "anchors": ["effective date", "commence", "term shall begin", "in effect"],
     "retrieve": ["effective date", "commence", "term shall begin", "in effect", "entered into as of"],
     "clean_context": clean_sec_context,
     "normalize": _AGREE_DATE,
     "reject": r"^\d{1,2}\.\d{1,2}\.\d{2}$",
     "reject_span": r"(?i)^\s*source:",
     "value_first": True,
     "share_value": True},
    {"name": "expiration_date", "strategy": "local",
     "hint": "when the agreement ends: return ONLY the exact initial-term expiration date (computed as start/effective date + initial term duration if given as a length), or 'perpetual' ONLY if the agreement itself has no fixed initial term (never for perpetual IP/license grants or fixed initial terms with auto-renewal). Never return the signing or effective date. Return null if no expiration date or term duration is stated.",
     "anchors": ["expiration date", "terminate on", "expires", "end of the term", "remain in effect until",
                 "perpetual", "extended", "extension", "expiry"],
     "retrieve": ["expiration date", "terminate on", "expires", "end of the term", "remain in effect until",
                  "perpetual", "initial term", "term of this agreement", "commence", "effective date",
                  "anniversary", "duration of", "until terminated",
                  "shall continue until", "shall terminate", "terminated by",
                  "contract period", "support period", "concluding", "force or effect", "expiration of the"],
     "clean_context": clean_sec_context,
     "normalize": r"(\bperpetu(?:al(?:ly)?|ity)\b|" + _AGREE_DATE[1:],
     "clean": _clean_expiration,
     "reject": r"^\d{1,2}\.\d{1,2}\.\d{2}$",
     "reject_span": r"(?i)^\s*source:",
     "value_first": True,
     "share_value": True,
     "compute": _TERM_END_COMPUTE,
     # Anchor affinity breaks value_first ties: a span carrying a real
     # anchor ("expires", "extended", "remain ...") outranks bare stray dates.
     "tie_break": "anchor",
     # "effective" saturates recital spans ("Effective Date"); without this
     # stop stem they would prefix-match "effect" ("remain in effect until")
     # and count as expiration-anchored. Genuine "remain ..." spans still
     # anchor via "remain".
     "anchor_exclude": ["effective"]},
    {"name": "governing_law", "strategy": "local", "hint": "governing law jurisdiction",
     "anchors": ["governing law", "governed by", "laws of the",
                 "construed in accordance with"],
     "normalize": r"(?:laws?\s+of)\s+(?:the\s+)?((?:Federal\s+)?Republic\s+of\s+[A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2})",
     "normalize_alt": [
         r"governed\s+by\s+(?:the\s+)?(?!(?i:the|substantive|applicable|internal|exclusive|federal|such)\b)((?-i:[A-Z])[A-Za-z'\u2019\-]*(?:\s+(?:of\s+)?[A-Z][A-Za-z'\u2019\-]*){0,2})\s+laws?\b",
         r"laws?\s+of\s+(?:the\s+)?United\s+States(?:\s+of\s+America)?\s+and\s+of\s+the\s+(?:State|Commonwealth)\s+of\s+([A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,1})",
         r"laws?\s+of\s+the\s+(?:State|Commonwealth)\s+of\s+([A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,1})\s+and\s+of\s+(?:the\s+)?United\s+States",
         r"(?:laws?\s+of)\s+(?:(?:the|internal|exclusive|substantive)\s+)?(?:(?:State|Province|Commonwealth)\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+(?:of|and|the|[A-Z][A-Za-z'\u2019\-]*)){0,3})",
         r"governed\s+by\s+(?:and\s+)?construed\s+[^\n,;]{0,60}?laws?\s+of\s+(?:(?:the|internal|exclusive|substantive)\s+)?(?:(?:State|Province|Commonwealth)\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+(?:of|and|the|[A-Z][A-Za-z'\u2019\-]*)){0,3})",
         r"construed\s+[^\n,;]{0,60}?laws?\s+of\s+(?:(?:the|internal|exclusive|substantive)\s+)?(?:(?:State|Province|Commonwealth)\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+(?:of|and|the|[A-Z][A-Za-z'\u2019\-]*)){0,3})",
        r"subject\s+to\s+(?:the\s+)?(?:application\s+of\s+)?(?:the\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+(?:of\s+)?[A-Z][A-Za-z'\u2019\-]*){0,2})\s+[Ll]aw\b",
         r"(?:regulations|rules)\s+of\s+([A-Z][A-Za-z'\u2019\-]*)\s+private\s+law\b",
         r"courts?\s+(?:located\s+)?in\s+[A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2}\s*,\s*(?:the\s+)?(?:state\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2})",
         r"jurisdiction\s+and\s+venue\s+(?:shall\s+be\s+)?in\s+[A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2}\s*,\s*(?:the\s+)?(?:state\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2})",
         r"(?:arbitrat\w+|disput\w+).{0,100}?\bin\s+[A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2}\s*,\s*(?:the\s+)?(?:state\s+of\s+)?([A-Z][A-Za-z'\u2019\-]*(?:\s+[A-Z][A-Za-z'\u2019\-]*){0,2})",
     ],
    "reject": r"(respective jurisdiction|any\s+(country|governmental authority)|any\s+other|this\s+or\s+any|such\s+jurisdiction|^any$)",
     "clean": clean_jurisdiction,
     "strip": ["and", "the", "of", "federal", "as"],
     "value_first": True,
     "headings": ["governing law"],
    "couple": [r"governed\s+by.{0,80}?laws?\s+of", r"laws?\s+of\s+(?:the\s+)?(?:State|Province|Commonwealth|District|Republic)\s+of"],
     "demote": [r"incorporat\w*", r"\borganiz\w+", r"formed\s+under", r"principal\s+place", r"\baddress\b", r"notice\s+(address|to)", r"for\s+all\s+purposes", r"export\s+(control|laws|compliance)", r"import\s+laws"],
    "resolve": {"triggers": [r"thereof", r"thereunder", r"therein"],
                "patterns": [r"(?:in|of)\s+the\s+State\s+of\s+([A-Z][a-z]+(?: [A-Z][a-z]+){0,2})"]}},
    {"name": "termination_for_convenience", "strategy": "local", "section": True,
     "hint": "termination section: numbered/article/lettered heading + notice body",
     "anchors": ["termination", "term and termination", "termination rights",
                 "effect of termination", "cancellation"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": r"(?i)this termination agreement|termination agreement (represents|shall|may)",
     "reassemble": False,
     "member": r"(?i)\bterminat\w*\b.*\b(notice|days|written|convenience|without cause|sole discretion|at any time)\b",
     # Discovery (find_section) uses qualify callable below; verdict uses clean_termination (P5).
     # Keep both: qualify guides WHICH span wins, P5 decides whether it grants.
     "qualify": _has_termination_grant,
     "normalize": None,
     "clean": clean_termination,
     "retrieve": ["terminat", "convenience", "without cause", "30 days", "written notice"]},
    {"name": "renewal_term", "strategy": "local", "section": True,
     "hint": "renewal section: auto-renewal and successive periods",
     "anchors": ["renewal", "renewal term", "successive", "auto-renew", "initial term",
                 "term", "initial term", "effective date and term"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(renew\w*|extension|extend\w*|successive|auto-?renew\w*|perpetu\w*)\b.*\b(successive|automatic|period|years?|months?|days?|extend|initial term|perpetual)\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|eighty|ninety|\d+)\b.{0,60}?\b(?:periods?|terms?|successive|renew\w*)\b|\b(?:periods?|terms?|successive|renew\w*)\b.{0,60}?\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|eighty|ninety|\d+)\b",
     "qualify": r"(?i)(successive|automatic|perpetual|unlimited|initial term|\d+\s*(year|month|day)|renewal term)",
     "normalize": _RENEW_MAIN,
     "normalize_alt": _RENEW_ALT,
     "clean": clean_renewal,
     "retrieve": ["renew", "successive", "auto-renew", "initial term", "extend"]},
    {"name": "notice_period_to_terminate_renewal", "strategy": "local", "section": True,
     "hint": "notice period to stop auto-renewal, e.g. 30 days prior written notice",
     "anchors": ["non-renewal", "nonrenewal", "notice", "automatic renewal", "evergreen",
                 "renewal", "expiration", "written notice", "termination",
                 "term and termination", "term", "notify", "notification"],
     "heading": None,
     "exclude": None,
     "reassemble": True,
     "member": r"(?i)\b(renew\w*|non-?renewal|expir\w*|terminat\w*|cancel\w*|extension|extend\w*|evergreen|automat\w*|end\s+of\s+the)\b.{0,200}?\b(notic\w*|notif\w*)\b|\b(notic\w*|notif\w*)\b.{0,200}?\b(renew\w*|non-?renewal|expir\w*|terminat\w*|cancel\w*|extension|extend\w*)\b",
     "normalize": _NOTICE_T0,
     "normalize_alt": [_NOTICE_MAIN, _NOTICE_ALT],
     "clean": clean_notice,
     "retrieve": ["prior written notice", "days notice", "non-renewal", "not renew", "expire", "evergreen"]},
    {"name": "non_compete", "strategy": "local", "section": True,
     "hint": "non-compete restrictions, quote the clause or null",
     "anchors": P5_CATEGORIES["non_compete"]["anchors"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": None,
     "reassemble": False,
     "normalize": None,
     "clean": verdict_for("non_compete"),
     "fallback": functools.partial(P5_find_unheaded, category="non_compete"),
     "retrieve": ["compete", "competitive", "restrictive covenant", "solicit", "covenant not to"]},
    {"name": "no_solicit_employees", "strategy": "local", "section": True,
     "hint": "employee non-solicitation restrictions, quote the clause or null",
     "anchors": P5_CATEGORIES["no_solicit_employees"]["anchors"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": None,
     "reassemble": False,
     "normalize": None,
     "clean": verdict_for("no_solicit_employees"),
     "fallback": functools.partial(P5_find_unheaded, category="no_solicit_employees"),
     "retrieve": ["solicit", "recruit", "poach", "hire away", "personnel", "hire", "recruit"]},
    {"name": "no_solicit_customers", "strategy": "llm", "escalate": True,
     "hint": "customer non-solicitation restrictions, quote the clause or null",
     "retrieve": ["solicit customers", "solicit clients", "non-solicitation", "poach", "divert clients", "circumvent",
                  "clientele", "win their business", "court buyers"]},
    {"name": "license_grant", "strategy": "local", "section": True,
     "hint": "license grant clause, quote the clause or null",
     "anchors": P5_CATEGORIES["license_grant"]["anchors"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": None,
     "reassemble": False,
     "normalize": None,
     "clean": verdict_for("license_grant"),
     "fallback": functools.partial(P5_find_unheaded, category="license_grant"),
     "retrieve": ["license", "grant of rights", "authorized use", "hereby grants"]},
    {"name": "exclusivity", "strategy": "local", "section": True,
     "hint": "exclusivity obligations, quote the clause or null",
     "anchors": P5_CATEGORIES["exclusivity"]["anchors"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": None,
     "reassemble": False,
     "normalize": None,
     "clean": verdict_for("exclusivity"),
     "fallback": functools.partial(P5_find_unheaded, category="exclusivity"),
     "retrieve": ["exclusiv", "sole", "only", "solely"]},
    {"name": "most_favored_nation", "strategy": "local", "section": True,
     "hint": "most favored nation / parity pricing clause, quote the clause or null",
     "anchors": P5_CATEGORIES["most_favored_nation"]["anchors"],
     "heading": None,
     "exclude": None,
     "reassemble": True,
     "member": r"(?i)\b(most\s+favou?r\w*|no\s+less\s+favou?r\w*|at\s+least\s+as\s+favou?r\w*|more\s+favou?r\w*|equal\s+to\s+or\s+more\s+favou?r|favou?red\s+nation|lowest\s+price|MFN)\b",
     "normalize": None,
     "clean": verdict_for("most_favored_nation"),
     "fallback": functools.partial(P5_find_unheaded, category="most_favored_nation"),
     "retrieve": ["favored nation", "MFN", "most favorable", "no less favorable", "lowest price", "most favored"]},
    {"name": "anti_assignment", "strategy": "local", "section": True,
     "hint": "anti-assignment restriction: consent required to assign, quote the clause or null",
     "anchors": P5_CATEGORIES["anti_assignment"]["anchors"],
     "heading": r"(?i)^\s*(\d+[\.\)]|article\s+\d+|section\s+\d+|[a-z]\.)\s*",
     "exclude": r"(?i)\bdefinitions?\b|capitalized\s+terms",
     "reassemble": True,
     "member": r"(?i)\b(?:assign\w*|delegat\w*)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|consent|without|neither|nor|no|approval)\b|\b(?:shall|will|may|must|agre\w*|consent|without|neither|nor|no|approval)\b.{0,120}?\b(?:assign\w*|delegat\w*)\b",
     "normalize": None,
     "clean": verdict_for("anti_assignment"),
     "fallback": functools.partial(P5_find_unheaded, category="anti_assignment"),
     "retrieve": ["assign", "consent to assign", "successors and assigns", "delegate", "without consent", "assignable"]},
    {"name": "covenant_not_to_sue", "strategy": "local", "section": True,
     "hint": "covenant not to sue / challenge IP validity, quote the clause or null",
     "anchors": P5_CATEGORIES["covenant_not_to_sue"]["anchors"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(?:covenant\s+not\s+to\s+sue|sue\b|sued|suing|lawsuit|contest\w*|challeng\w*|attack\w*|institut\w*\s+(?:any\s+)?(?:suit|action|proceeding)|assert\w*\s+(?:any\s+)?claims?)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no)\b|\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no)\b.{0,120}?\b(?:covenant\s+not\s+to\s+sue|sue\b|sued|suing|lawsuit|contest\w*|challeng\w*|attack\w*|institut\w*\s+(?:any\s+)?(?:suit|action|proceeding)|assert\w*\s+(?:any\s+)?claims?)\b",
     "normalize": None,
     "clean": verdict_for("covenant_not_to_sue"),
     "fallback": functools.partial(P5_find_unheaded, category="covenant_not_to_sue"),
     "retrieve": ["covenant not to sue", "shall not sue", "not contest", "not challenge", "no contests", "infringement"]},
    {"name": "non_disparagement", "strategy": "local", "section": True,
     "hint": "non-disparagement restriction, quote the clause or null",
     "anchors": P5_CATEGORIES["non_disparagement"]["anchors"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(?:disparag\w*|defam\w*|libel|slander|derogatory)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no)\b|\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no)\b.{0,120}?\b(?:disparag\w*|defam\w*|libel|slander|derogatory)\b",
     "normalize": None,
     "clean": verdict_for("non_disparagement"),
     "fallback": functools.partial(P5_find_unheaded, category="non_disparagement"),
     "retrieve": ["disparage", "defame", "derogatory", "mutual non-disparagement", "reputation"]},
    {"name": "cap_on_liability", "strategy": "local", "section": True,
     "hint": "cap or exclusion of liability, quote the clause or null",
     "anchors": P5_CATEGORIES["cap_on_liability"]["anchors"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(?:liab\w*|indemnif\w*)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no|exceed|cap|limited|maximum|uncapped|unlimited|consent)\b|\b(?:shall|will|may|must|agre\w*|covenant|never|not|without|neither|nor|no|exceed|cap|limited|maximum|uncapped|unlimited|consent)\b.{0,120}?\b(?:liab\w*|indemnif\w*)\b|\b(?:liab\w*|cap)\b.{0,120}?\b(?:increased|decreased|adjusted|raised|lowered)\b",
     "normalize": None,
     "clean": _clean_cap,
     "fallback": _cap_fallback,
     "retrieve": ["limitation of liability", "cap on liability", "shall not exceed", "consequential damages", "in no event", "uncapped"]},
    {"name": "liquidated_damages", "strategy": "local", "section": True,
     "hint": "liquidated damages clause with fixed amount, quote the clause or null",
     "anchors": P5_CATEGORIES["liquidated_damages"]["anchors"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(?:liquidated\s+damages|as\s+liquidated|liquidated\s+amount|termination\s+payments?|termination\s+fees?|cancellation\s+fees?|payable\s+upon\s+terminat)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|pay|consent|without|neither|nor|no|equal|amount)\b|\b(?:shall|will|may|must|agre\w*|pay|consent|without|neither|nor|no|equal|amount)\b.{0,120}?\b(?:liquidated\s+damages|as\s+liquidated|liquidated\s+amount|termination\s+payments?|termination\s+fees?|cancellation\s+fees?|payable\s+upon\s+terminat)\b",
     "normalize": None,
     "clean": verdict_for("liquidated_damages"),
     "fallback": functools.partial(P5_find_unheaded, category="liquidated_damages"),
     "retrieve": ["liquidated damages", "as liquidated", "specific performance", "amount equal to", "pay as"]},
    {"name": "insurance", "strategy": "local", "section": True,
     "hint": "obligation to obtain or maintain insurance, quote the clause or null",
     "anchors": P5_CATEGORIES["insurance"]["anchors"],
     "heading": None,
     "exclude": r"(?i)\bdefinitions?\b",
     "reassemble": True,
     "member": r"(?i)\b(?:insurance\b|insured\b|insurer\b)\b.{0,120}?\b(?:shall|will|may|must|agre\w*|obtain|maintain|carry|procure|never|not|without|neither|nor|no)\b|\b(?:shall|will|may|must|agre\w*|obtain|maintain|carry|procure|never|not|without|neither|nor|no)\b.{0,120}?\b(?:insurance\b|insured\b|insurer\b)\b",
     "normalize": None,
     "clean": verdict_for("insurance"),
     "fallback": functools.partial(P5_find_unheaded, category="insurance"),
     "retrieve": ["maintain insurance", "obtain insurance", "insurance coverage", "named insured", "insurance policy"]},
]

for _f in FIELDS:
    if _f.get("strategy", "llm") == "llm" or "retrieve" in _f:
        _f.setdefault("clean_context", clean_sec_context)
