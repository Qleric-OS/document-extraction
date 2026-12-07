"""Period primitive: renewal/notice/cure durations to canonical form.

Relocated from qleric.packs.contract, unchanged. Truth sets favor digits
("12 months"); the tidy step canonicalizes number-words and unit number.
"""
from __future__ import annotations

import re as _re


_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
              "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
              "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
              "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
              "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
              "fifty": "50", "sixty": "60", "eighty": "80", "ninety": "90"}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "eighty": 80, "ninety": 90}

# Shared duration-matching vocabulary (term_end + renewal_end must agree).
_NUMS = "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r"|\d+"
_NUM = r"\b((?:" + _NUMS + r"))(?:\s*\(\s*(?:\d+|I)\s*\))?\s*-?\s*(years?|months?|weeks?|days?)\b"
_ORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
         "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_GAP_VETO = (r"notic|non-renewal|(?<!earlier\s)(?<!sooner\s)(?<!previously\s)terminat|cure|breach|prior\s+the\s+end|renew|extend|prolong|"
             r"additional|further|successor|paid|payable|payment|invoice|at\s+least|"
             r"not\s+less\s+than|no\s+less\s+than|no\s+fewer\s+than")
_SENT_VETO = (r"notic|non-renewal|paid|payable|payment|invoice|thereafter[^.?!]{0,30}(?:automatically\s+extend|renew|automat|successive)|"
              r"warranty|audit|grace|trial|bill|subscri|rental|revenue|royalt|"
              r"surviv|press\s+release|publicity|announc|effective\s+time|"
              r"(?:after|following)\s+the\s+expir|"
              r"calendar\s+quarter|fiscal\s+quarter|insurance|indemnif|confidential|"
              r"non-?compet|non-?solicit|non-?disclos|"
              r"upon\s+(?:the\s+)?(?:termination|expiration)\s+of\s+(?:the\s+)?term|"
              r"at\s+the\s+end\s+of\s+(?:the\s+)?term")
_TERMHEAD = (r"(?<!renewal\s)(?<!extended\s)(?<!successor\s)(?:initial\s+term\b|"
             r"term\s+of\s+(?:this|the)\s+agreement\b[^.?!]{0,60}?(?:shall\s+(?:be|have)|\bis\b|means)\b|"
             r"term\b[^.?!]{0,60}?\bshall\s+(?:be\b|have|begin|commence|continue|end|expire|remain|start)\b|"
             r"term\b[^.?!]{0,60}?\b(?:will\s+be\b|\bis\b)|term\s*:\s*|"
             r"period\b[^.?!]{0,40}?\bof\b|"
             r"remain\s+in\s+effect\b|in\s+effect\b[^.?!]{0,40}?\bfor\b|"
             r"continue\s+(?:in\s+(?:full\s+force\s+and\s+)?effect\s+)?(?:thereafter\s+)?for\s+(?:(?:a|an)\s+(?:initial\s+)?(?:term|period)\s+of\s+)?|"
             r"(?:remain|be)\s+valid\s+for\b|have\s+a\s+duration\s+of\b|"
             r"term\s+shall\s+be\b|term\s+is\b|"
             r"remain\s+in\s+full\s+force\s+and\s+effect\b|continue\s+in\s+full\s+force\s+and\s+effect\b)")
_RENEW_CTX_WORDS = r"renew|successive|evergreen"
_GAP_VETO_RE = _re.compile(_GAP_VETO, _re.I)
_SENT_VETO_RE = _re.compile(_SENT_VETO, _re.I)
_RENEW_CTX_RE = _re.compile(_RENEW_CTX_WORDS, _re.I)
_START_TAIL_RE = _re.compile(
    r"effective\s+date|commencement\s+date|date\s+hereof|agreement\s+date|date\s+of\s+(?:this|the)\s+agreement|execution",
    _re.I,
)
_AGREE_TAIL_RE = _re.compile(r"date\s+hereof|agreement\s+date|execution", _re.I)
_ORDS_PAT = "|".join(sorted(_ORDS, key=len, reverse=True))
_ANNIV_NUM_RE = _re.compile(_NUM + r"\s+anniversary\s+of\s+(.{0,60}?)(\.|;|$)", _re.I)
_ANNIV_ORD_RE = _re.compile(
    r"\b(" + _ORDS_PAT + r"|(?:\d{1,2})(?:st|nd|rd|th))(?:\s*\(\s*\d{1,2}(?:st|nd|rd|th)\s*\))?\s+anniversary\s+of\s+(.{0,60}?)(\.|;|$)",
    _re.I,
)
_ANNIV_HY_RE = _re.compile(r"\b(" + _NUMS + r")-year\s+anniversary\s+of\s+(.{0,60}?)(\.|;|$)", _re.I)
_TERMHEAD_NUM_RE = _re.compile(_TERMHEAD + r"[^.?!]{0,150}?" + _NUM, _re.I)
_AFTER_EFF_RE = _re.compile(
    _NUM + r"\s+(?:after|following|from)\s+(?:the\s+)?(effective|commencement|date\s+of\s+execution|date\s+hereof)\b",
    _re.I,
)
_DEF_MEANS_RE = _re.compile(r'^\s*["“]?([A-Z][^"”\n]{1,40})["”]?\s+means\b')
_DEF_KEEP_RE = _re.compile(r"(?i)\b(?:term|period|expir|duration)\b")
_PERIOD_START_RE = _re.compile(r"(?i)^period\b")
_WITHIN_END_RE = _re.compile(r"(?i)within\s*$")
_AFTER_EFF_AGR_RE = _re.compile(r"(?i)\b(?:agreement|term)\b")


def _is_def_skip(sent: str) -> bool:
    m = _DEF_MEANS_RE.match(sent)
    return bool(m and not _DEF_KEEP_RE.search(m.group(1)))

def _tidy_period(v: str | None) -> str | None:

    """Canonicalize a captured renewal region; truths favor digits ("12 months")."""
    if not v:
        return None
    v = _re.sub(r"(?i)\bannual(?:ly)?\s+(periods?|terms?)\b", "1 year", v)
    v = _re.sub(r"(?i)\bmonth\s*(?:-\s*)?to\s*(?:-\s*)?month\b", "1 month", v)
    v = _re.sub(r"(?i)\b(twenty|thirty|forty|fifty|sixty|eighty|ninety)\s*[-\s]\s*(one|two|three|four|five|six|seven|eight|nine)\b",
                lambda m: str(_TENS[m.group(1).lower()] + int(_NUM_WORDS[m.group(2).lower()])), v)
    v = _re.sub(r"\s+(terms?|periods?)\s*$", "", v, flags=_re.I).strip()
    if _re.fullmatch(r"(?i)\s*perpetu\w*\s*", v):
        return "perpetual"
    m = _re.search(r"(?i)\b((successive)\s+(?:\w+\s+){0,3}?)?(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|eighty|ninety|\d+)(?:\s*\(\d+\))?\s*-?\s*(years?|months?|weeks?|days?)\b", v)
    if not m:
        return None
    succ, num, unit = m.group(2), m.group(3), m.group(4)
    pre = _re.search(r"(?i)\b(\w+)\s+successive\b", v)
    cnt = None
    if pre and (pre.group(1).lower() in _NUM_WORDS or pre.group(1).isdigit()):
        cnt = _NUM_WORDS.get(pre.group(1).lower(), pre.group(1))
    num = _NUM_WORDS.get(num.lower(), num)
    paren = _re.search(r"\((\d+)\)", v)
    if paren:
        num = paren.group(1)
    base = "year" if unit.lower().startswith("year") else ("month" if unit.lower().startswith("month") else ("week" if unit.lower().startswith("week") else "day"))
    unit = base if num == "1" else base + "s"
    parts = ([cnt] if cnt else []) + ([succ.strip()] if succ else []) + [f"{num} {unit}"]
    return " ".join(parts).strip() or None


def clean_renewal(raw: str | None) -> str | None:
    """Extract a renewal period from a capture, or None (initial-term-only sections null out)."""
    if not raw:
        return None
    if _re.fullmatch(r"(?i)\s*perpetu\w*\s*", raw):
        return "perpetual"
    if _re.search(r"(?i)unlimited\s+(number\s+of\s+)?(successive\s+)?(terms?|renewals?|periods?)", raw):
        return "perpetual"
    return _tidy_period(raw)


def clean_notice(raw: str | None) -> str | None:
    """Extract a termination-notice period from a captured sentence.

    Breach/cure/default sentences veto: their notice periods answer a
    different question (cure windows, not termination notice). _tidy_period
    then canonicalizes the first duration ("thirty (30) days" -> "30 days").
    """
    if not raw:
        return None
    if _re.search(r"breach|cure|cured|curing|default\w*|failure\s+to", raw, _re.I):
        return None
    return _tidy_period(raw)

def term_end(text: str, start_value: str | None, agree_value: str | None = None,
             *, return_tier: bool = False,
             start_conf: str = "high", agree_conf: str = "high") -> tuple[str, str] | tuple[str, str, str] | None:
    """Compute an end date from a term duration + start value.

    Returns (value, term span) or None. Shapes: "initial term of N units"
    (start defaults to the effective value), generic term/period/effect
    heads ("term ... is N", "period of N", "remain in effect (for ...)"),
    "N units after/following/from the Effective [Date]" (effective start),
    and "N unit anniversary of [the Effective Date | date hereof]" (start
    follows the named anchor: effective or agreement value). Only
    initial-term durations; renewals do not move the expiration truth.
    Vetoes keep notice/cure/payment/warranty/audit windows out of the term.
    Callers must flag output computed.
    """
    from qleric.primitives import date as _D
    # (class, kind, start, start_conf, span, n, unit): class 0 = term-specific heads
    # (anniversary, initial/term/effect, N-after-effective); class 1 = bare
    # "period of" (generic: storage windows, allegation periods, records).
    # Class 0 tries first in text order, then class 1.
    cands: list[tuple[int, str, str, str, str, str, str]] = []
    wins = _merged_windows(text, _TERM_TRIGGER_RE, 360, 180)
    if not wins:
        return None
    for w0, w1 in wins:
        for m in _ANNIV_NUM_RE.finditer(text, w0, w1):
            tail = m.group(3)
            if _GAP_VETO_RE.search(m.group(0)):
                continue
            sent = _sent_span(text, m.start(), m.end())
            if _SENT_VETO_RE.search(sent) or _is_def_skip(sent):
                continue
            if _START_TAIL_RE.search(tail):
                if _AGREE_TAIL_RE.search(tail):
                    sv = agree_value or start_value or ""
                    sc = agree_conf if agree_value else start_conf
                else:
                    sv = start_value or agree_value or ""
                    sc = start_conf if start_value else agree_conf
                cands.append((0, "anniv-eff", sv, sc, sent, m.group(1), m.group(2)))
        for m in _ANNIV_ORD_RE.finditer(text, w0, w1):
            tail = m.group(2)
            if _GAP_VETO_RE.search(m.group(0)):
                continue
            sent = _sent_span(text, m.start(), m.end())
            if _SENT_VETO_RE.search(sent) or _is_def_skip(sent):
                continue
            if _START_TAIL_RE.search(tail):
                tok = m.group(1).lower()
                n_val = str(_ORDS[tok]) if tok in _ORDS else _re.sub(r"(?:st|nd|rd|th)$", "", tok)
                if _AGREE_TAIL_RE.search(tail):
                    sv = agree_value or start_value or ""
                    sc = agree_conf if agree_value else start_conf
                else:
                    sv = start_value or agree_value or ""
                    sc = start_conf if start_value else agree_conf
                cands.append((0, "anniv-ord", sv, sc, sent, n_val, "years"))
        for m in _ANNIV_HY_RE.finditer(text, w0, w1):
            tail = m.group(2)
            if _GAP_VETO_RE.search(m.group(0)):
                continue
            sent = _sent_span(text, m.start(), m.end())
            if _SENT_VETO_RE.search(sent) or _is_def_skip(sent):
                continue
            if _START_TAIL_RE.search(tail):
                if _AGREE_TAIL_RE.search(tail):
                    sv = agree_value or start_value or ""
                    sc = agree_conf if agree_value else start_conf
                else:
                    sv = start_value or agree_value or ""
                    sc = start_conf if start_value else agree_conf
                cands.append((0, "anniv-hy", sv, sc, sent, m.group(1), "years"))
        for m in _TERMHEAD_NUM_RE.finditer(text, w0, w1):
            if _GAP_VETO_RE.search(m.group(0)):
                continue
            s = max(text.rfind(".", 0, m.start()), text.rfind(";", 0, m.start()),
                    text.rfind("\n", 0, m.start())) + 1
            nx = min([x for x in (text.find(".", m.end()), text.find(";", m.end()),
                                  text.find("\n", m.end())) if x >= 0] or [len(text)])
            sent = text[s:nx]
            if _SENT_VETO_RE.search(sent) or _is_def_skip(sent):
                continue
            if _RENEW_CTX_RE.search(text[s:m.start()]):
                continue  # renewal context before the head ("automatically renewed
            # for a period of ..."): a renewal length, not the initial term
            cls = 1 if _PERIOD_START_RE.match(m.group(0)) else 0
            cands.append((cls, "initial-agr", agree_value or "", agree_conf, sent.strip(), m.group(1), m.group(2)))
            cands.append((cls, "initial-eff", start_value or "", start_conf, sent.strip(), m.group(1), m.group(2)))
        for m in _AFTER_EFF_RE.finditer(text, w0, w1):
            before = text[max(0, m.start() - 16):m.start()]
            if _WITHIN_END_RE.search(before):
                continue  # 'within N units from the Effective' is a deadline, not a term
            if _GAP_VETO_RE.search(m.group(0)):
                continue
            sent = _sent_span(text, m.start(), m.end())
            if _SENT_VETO_RE.search(sent) or _is_def_skip(sent):
                continue
            anchor = m.group(3).lower()
            if "execution" in anchor or "hereof" in anchor:
                sv = agree_value or start_value or ""
                sc = agree_conf if agree_value else start_conf
            else:
                sv = start_value or agree_value or ""
                sc = start_conf if start_value else agree_conf
            cands.append((0, "after-eff", sv, sc, sent.strip(), m.group(1), m.group(2)))
    cands.sort(key=lambda c: c[0])  # stable: class 0 first, text order within class
    for _cls, kind, sv, sv_conf, span, n0, unit in cands:
        sent_start = _term_sentence_start(span)
        start = _D.parse_date(sv)
        calc_start = sent_start if sent_start is not None else start
        if not calc_start:
            continue
        is_low = _cls == 1 or (
            kind == "after-eff"
            and not (unit.lower().startswith("year") and _AFTER_EFF_AGR_RE.search(span))
        )
        # A term sentence that also states its end date ("... for one year ...
        # ending on February 19, 2013") beats arithmetic: prefer the stated
        # end over start + N (fixes commencement-vs-effective off-by-days).
        stated = _term_sentence_end(span, calc_start)
        if stated is not None:
            tier = "low" if is_low else "high"
            return (stated, span.strip(), tier) if return_tier else (stated, span.strip())
        tier = "low" if (is_low or (sent_start is None and sv_conf == "low")) else "high"
        n = _NUM_WORDS.get(n0.lower(), n0)
        y, mo, d = _D.add_period(calc_start[0], calc_start[1], calc_start[2], int(n), unit)
        val = f"{mo}/{d}/{y}"
        return (val, span.strip(), tier) if return_tier else (val, span.strip())
    return None


_END_WORD = _re.compile(r"(?i)\bend\w*|expir\w*|until|through|terminat\w*\s+on\b")
_DATE_SHAPE = _re.compile(
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"[0-9]{1,2}(?:st|nd|rd|th)?,\s*(?:19|20)[0-9]{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"[0-9]{1,2}(?:st|nd|rd|th)?\s+(?:19|20)[0-9]{2}|"
    r"\b[0-9]{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*,?\s*(?:19|20)[0-9]{2}\b|"
    r"\b(?:0?[1-9]|1[0-2])[/\-.][0-9]{1,2}[/\-.](?:\d{2}|(?:19|20)\d{2})\b|"
    r"\b(?:19|20)\d{2}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])\b")


def stated_end(text: str, start_value: str | None = None,
               agree_value: str | None = None,
               *, return_tier: bool = False) -> tuple[str, str] | tuple[str, str, str] | None:
    """Explicit stated end date inside a term/expiration sentence, or None."""
    from qleric.primitives import date as _D
    refs = []
    for r in (start_value, agree_value):
        if not r:
            continue
        p = _D.parse_date(r)
        if p is not None:
            refs.append(p)
    min_ref = max(refs) if refs else None
    wins = _merged_windows(text, _STATED_DATE_TRIGGER_RE, 220, 40)
    if not wins:
        return None
    for is_verb, pat in _STATED_END_PATS:
        for w0, w1 in wins:
            for m in pat.finditer(text, w0, w1):
                sent = _sent_span(text, m.start(), m.end())
                if _SENT_VETO_RE.search(sent):
                    continue
                if not m.group(0).lower().startswith("extended") and _STATED_RENEW_RE.search(sent):
                    continue
                p = _D.parse_date(m.group(1))
                if p is None:
                    continue
                if min_ref is not None and p <= min_ref:
                    continue
                val = f"{p[1]}/{p[2]}/{p[0]}"
                if not return_tier:
                    return (val, sent.strip())
                tier = "high" if _STATED_HIGH_RE.search(sent) else "low"
                return (val, sent.strip(), tier)
    return None


_START_WORD = _re.compile(
    r"(?i)(?:commenc(?:e[sd]?|ing)|begin(?:s|ning)?|start(?:s|ing)?|effective(?:\s+as\s+of)?)\s+(?:on\s+)?(" + _DATE_SHAPE.pattern + r")"
)

_TERM_TRIGGER_RE = _re.compile(r"\b(?:years?|months?|weeks?|days?|anniversary)\b", _re.I)
_STATED_DATE_TRIGGER_RE = _re.compile(r"(?:19|20)\d{2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}")
_STATED_END_PATS = (
    (True, _re.compile(
        r"(?i)\b(?:expire[sd]?|terminat(?:e[sd]?|ing)|end(?:s|ing)?|conclud(?:e[sd]?|ing)|extended)"
        r"\s+(?:on\s+|to\s+|through\s+|until\s+|as\s+of\s+|the\s+later\s+of\s+(?:\([i1a]\)\s+)?)?"
        r"(" + _DATE_SHAPE.pattern + r")"
    )),
    (False, _re.compile(
        r"(?i)\b(?:term|valid\s+for|in\s+(?:full\s+force\s+and\s+)?effect)\b"
        r"[^.?!\n]{0,80}?\b(?:through|until|to)\s+(" + _DATE_SHAPE.pattern + r")"
    )),
)
_STATED_RENEW_RE = _re.compile(r"(?i)\b(?:renew\w*|extension\s+term|subsequent\s+term)\b")
_STATED_HIGH_RE = _re.compile(r"(?i)\b(?:agreement|initial\s+term|the\s+term|this\s+term)\b")
_INDEF_TRIGGER_RE = _re.compile(
    r"\b(?:termin\w+|perpetu\w*|indefinite\w*|evergreen|expir\w*|"
    r"no\s+(?:fixed\s+|definite\s+)?end|"
    r"without\s+(?:a\s+fixed\s+|fixed\s+|definite\s+)?(?:end|term\b))",
    _re.I,
)
_INDEF_END_PRE_RE = _re.compile(r"(?i)(?:until|through|ending|expir\w*|terminat\w*\s+on)\s*$")


def _merged_windows(text: str, trigger_re: _re.Pattern, pad_left: int, pad_right: int) -> list[tuple[int, int]]:
    """Coalesce [match - pad_left, match + pad_right] spans to avoid scanning 300k chars redundantly."""
    n = len(text)
    wins: list[list[int]] = []
    for m in trigger_re.finditer(text):
        lo = m.start() - pad_left
        if lo < 0:
            lo = 0
        hi = m.end() + pad_right
        if hi > n:
            hi = n
        if wins and lo <= wins[-1][1]:
            if hi > wins[-1][1]:
                wins[-1][1] = hi
        else:
            wins.append([lo, hi])
    return [(w[0], w[1]) for w in wins]


def _term_sentence_start(span: str) -> tuple[int, int, int] | None:
    """Explicit commencement date inside a term sentence, or None."""
    from qleric.primitives import date as _D
    m = _START_WORD.search(span)
    if not m:
        return None
    try:
        return _D.parse_date(m.group(1))
    except Exception:
        return None


def _term_sentence_end(span: str, start: tuple[int, int, int]) -> str | None:
    """Explicit end date inside a term sentence, or None.

    Only dates after the start in an end-word context ("ending on ...",
    "... until December 31, 2020") count; bare signature/witness dates in
    the same sentence stay arithmetic. Returns M/D/YYYY or None.
    """
    from qleric.primitives import date as _D
    if not _END_WORD.search(span):
        return None
    best = None
    for m in _DATE_SHAPE.finditer(span):
        try:
            p = _D.parse_date(m.group(0))
        except Exception:
            continue
        if p is not None and p > start and (best is None or p > best):
            best = p
    if best is None:
        return None
    return f"{best[1]}/{best[2]}/{best[0]}"


_INDEF = [
    r"(?:remain|continue)[^.?!;]{0,60}?in\s+effect\b[^.?!;]{0,120}?\buntil\s+(?:it\s+is\s+)?terminat",
    r"\b(?:shall|will)\s+continue\b[^.?!;]{0,60}?\buntil\s+(?:it\s+is\s+)?terminat",
    r"\bin\s+perpetuity\b|\bperpetually\b",
    r"\bindefinite\b[^.?!;]{0,40}?\b(?:term|period)\b|\b(?:term|period)\b[^.?!;]{0,40}?\bindefinite\b",
    r"continue\s+indefinitely\b",
    r"\bshall\s+not\s+be\s+terminable\b",
    r"\bno\s+(?:fixed\s+|definite\s+)?(?:expir\w*|end\s+date|termination\s+date)\b",
    r"\bwithout\s+(?:a\s+fixed\s+|fixed\s+|definite\s+)?(?:end|expir\w*|term\b)",
    r"\bevergreen\b",
]
_INDEF_RES = tuple(_re.compile(pat, _re.IGNORECASE) for pat in _INDEF)
_PERP_LIC = _re.compile(
    r"(?i)(?:perpetu\w*\s+(?:[\w,\-]+\s+){0,3}licen[cs]e\b|licen[cs]e\s+(?:grant|rights)\s+(?:are|is|shall\s+be)\s+perpetu\w*)"
)


def indefinite_term(text: str, *start_values: str | None) -> tuple[str, str] | None:
    """An agreement term with no fixed end ("continue in effect until
    terminated", "indefinite term", "evergreen", "in perpetuity") derives `perpetual`.

    Fallback only: callers try numeric `term_end` first. Dates <= max(start_values)
    are start/effective dates and do not veto; future end dates do.
    Returns ("perpetual", span) or None. Callers must flag output computed.
    """
    from qleric.primitives import date as _D
    refs = []
    for s in start_values:
        if not s:
            continue
        p = _D.parse_date(s)
        if p is not None:
            refs.append(p)
    max_ref = max(refs) if refs else None
    wins = _merged_windows(text, _INDEF_TRIGGER_RE, 200, 120)
    if not wins:
        return None
    for pat_re in _INDEF_RES:
        for w0, w1 in wins:
            for m in pat_re.finditer(text, w0, w1):
                span = _sent_span(text, m.start(), m.end())
                if _PERP_LIC.search(span):
                    continue
                has_end_date = False
                for x in _DATE_SHAPE.finditer(span):
                    try:
                        p = _D.parse_date(x.group(0))
                    except Exception:
                        p = None
                    if p is None:
                        continue
                    if max_ref is not None:
                        if p > max_ref:
                            has_end_date = True
                            break
                    else:
                        pre = span[max(0, x.start() - 25):x.start()]
                        if _INDEF_END_PRE_RE.search(pre):
                            has_end_date = True
                            break
                if has_end_date:
                    continue
                return ("perpetual", span.strip())
    return None

def _sent_span(text: str, s: int, e: int) -> str:
    """Expand a match to its enclosing sentence (same bounds as term_end)."""
    a = max(text.rfind(".", 0, s), text.rfind(";", 0, s), text.rfind("\n", 0, s)) + 1
    b = min([x for x in (text.find(".", e), text.find(";", e), text.find("\n", e)) if x >= 0]
            or [len(text)])
    return text[a:b].strip()


def _doc_date(text: str) -> tuple[int, int, int] | None:
    """First dated-header line in a doc, parsed; None when absent/unparseable."""
    from qleric.primitives import date as _D
    m = _re.search(r"(?im)^\s*dated\s+(.+)$", text)
    if not m:
        return None
    try:
        return _D.parse_date(m.group(1).strip().rstrip("."))
    except Exception:
        return None


def find_counts(text: str) -> list[tuple[int, str]]:
    """All ordinal renewal counts in a text, with citing sentences.

    Shared by renewal_end (first match wins) and conflict detection
    (any two distinct counts from undated amends = no computable answer).
    """
    _ords = "|".join(sorted(_ORDS, key=len, reverse=True))
    out = []
    for m in _re.finditer(r"\b((?:" + _ords + r"))\b.{0,40}?\brenew\w*\b", text, _re.IGNORECASE):
        sent = _sent_span(text, m.start(), m.end())
        if _re.search(_SENT_VETO, sent, _re.I):
            continue
        out.append((_ORDS[m.group(1).lower()], sent))
    return out


def renewal_end(texts: list[str], starts: list[str | None],
                roles: list[str | None] | None = None) -> tuple[str, list[dict]] | None:
    """Compute an end date from initial term + renewal count, across documents.

    Shapes: an initial-term duration somewhere, a renewal length, and an
    ordinal renewal count ("in its second renewal term"). The count need not
    live with the length (amendments cite counts; base docs define terms).
    Only base + amendment-role docs participate; exhibits and junk docs are
    skipped. Omitted roles preserve legacy behavior (every doc participates).
    Returns (value, cites) with one cite per derivation link, or None.
    Callers must flag output computed.
    """
    op = [i for i in range(len(texts))
          if roles is None or i == 0 or (roles[i] or "").startswith("amend")]
    from qleric.primitives import date as _D
    # Start: first parseable value, base doc first.
    start = None
    for sv in starts:
        start = _D.parse_date(sv) if sv else None
        if start:
            break
    if not start:
        return None
    # Initial-term duration: first match in doc order.
    init = None
    for di in op:
        text = texts[di]
        for m in _re.finditer(_TERMHEAD + r"[^.?!]{0,150}?" + _NUM, text, _re.IGNORECASE):
            if _re.search(_GAP_VETO, m.group(0), _re.I):
                continue
            sent = _sent_span(text, m.start(), m.end())
            if _re.search(_SENT_VETO, sent, _re.I):
                continue
            m2 = _re.search(_NUM, sent, _re.I)
            if not m2:
                continue
            n0 = _NUM_WORDS.get(m2.group(1).lower(), m2.group(1))
            init = (di, int(n0), m2.group(2), sent)
            break
        if init:
            break
    if not init:
        return None
    # Count: latest-dated operative doc bearing a count governs; undated
    # docs count only when no dated doc does. Stated dates break the ties
    # that abstain otherwise (folder order is arbitrary); ties keep folder
    # order. Single doc with a count behaves exactly as before.
    count = None
    dated_best = None
    undated_first = None
    for di in op:
        text = texts[di]
        found = find_counts(text)
        if not found:
            continue
        k, sent = found[0]
        dd = _doc_date(text)
        if dd is None:
            if undated_first is None:
                undated_first = (di, k, sent)
        elif dated_best is None or dd > dated_best[0]:
            dated_best = (dd, di, k, sent)
    if dated_best is not None:
        _, di, k, sent = dated_best
        count = (di, k, sent)
    elif undated_first is not None:
        count = undated_first
    if not count:
        return None
    # Renewal length: prefer the count's doc, then the initial-term doc.
    _verb = r"(?:renew\w*|extend\w*|extension)"
    _ren_pat = (r"\b" + _verb + r"\b.{0,60}?" + _NUM + r"|"
                + _NUM + r"\s+terms?\b.{0,40}?\b" + _verb + r"\b")
    length = None
    for di in [count[0], init[0]] + [i for i in op if i not in (count[0], init[0])]:
        for m in _re.finditer(_ren_pat, texts[di], _re.IGNORECASE):
            sent = _sent_span(texts[di], m.start(), m.end())
            if _re.search(_SENT_VETO, sent, _re.I):
                continue
            m2 = _re.search(_NUM, sent, _re.I)
            if not m2:
                continue
            n1 = _NUM_WORDS.get(m2.group(1).lower(), m2.group(1))
            length = (di, int(n1), m2.group(2), sent)
            break
        if length:
            break
    if not length:
        return None
    y, mo, d = _D.add_period(start[0], start[1], start[2], init[1], init[2])
    y, mo, d = _D.add_period(y, mo, d, count[1] * length[1], length[2])
    cites = [{"doc": init[0], "verbatim": init[3]},
             {"doc": length[0], "verbatim": length[3]},
             {"doc": count[0], "verbatim": count[2]}]
    return (f"{mo}/{d}/{y}", cites)
