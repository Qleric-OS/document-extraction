"""Canonical scalar/date/money parsing shared by resolve and verify ($0, domain-free)."""
from __future__ import annotations

import re
from typing import Any


# Canonical scalar normalization for contradiction detection (Slice 7.3)
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
_MONEY_SCALAR_RE = re.compile(
    r"^\s*\$\s*([\d,]+(?:\.\d+)?)(?:\s*(thousand|million|billion|[MBK]))?\s*$", re.I
)
_PCT_SCALAR_RE = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s*(?:%|percent)\s*$", re.I)
_DUR_SCALAR_RE = re.compile(
    r"^\s*(?:([a-z]+)\s*\(\s*(\d+)\s*\)|(\d+)|([a-z]+))\s+(day|week|month|year)s?\s*$", re.I
)
_DATE_ISO_RE = re.compile(r"^\s*((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\s*$")
_DATE_MDY_RE = re.compile(r"^\s*(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})\s*$")
_DATE_MON_RE = re.compile(
    r"^\s*(?:(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?([A-Za-z]+)\.?\s*,?\s*(\d{4})|"
    r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4}))\s*$",
    re.I,
)
_NUM_UNIT_RE = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s+([A-Za-z][A-Za-z /\-]{1,40})\s*$")
_STR_STOP = frozenset({"the", "of", "state", "commonwealth", "province", "republic"})

_INLINE_MONEY_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)(?:\s*(thousand|million|billion))?", re.I)
_INLINE_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\b", re.I)
_INLINE_DUR_RE = re.compile(
    r"\b(?:(?:[a-z]+\s*\(\s*(\d+)\s*\)|(\d+)|(" + "|".join(_WORD_NUMS) + r"))\s+(day|week|month|year)s?)\b",
    re.I,
)


_PLAIN_NUM_RE = re.compile(r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*$")


def _canon_scalar(val: str) -> tuple[str, object]:
    """Canonicalize short scalar values (money, date, duration, percent, unit, text) domain-freely."""
    s = " ".join((val or "").strip().split())
    if not s:
        return ("str", "")

    m = _MONEY_SCALAR_RE.match(s)
    if m:
        num = float(m.group(1).replace(",", ""))
        sc = (m.group(2) or "").lower()
        mult = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}.get(sc, 1.0)
        return ("money", round(num * mult, 2))

    m = _PCT_SCALAR_RE.match(s)
    if m:
        return ("pct", round(float(m.group(1).replace(",", "")), 4))

    m = _DUR_SCALAR_RE.match(s.lower())
    if m:
        raw_n = m.group(2) or m.group(3)
        if raw_n:
            n = float(raw_n)
        else:
            wn = (m.group(1) or m.group(4) or "").lower()
            n = float(_WORD_NUMS.get(wn, -1))
        if n >= 0:
            return ("dur", round(n * _UNIT_DAYS[m.group(5).lower()], 2))

    m = _DATE_ISO_RE.match(s)
    if m:
        return ("date", (int(m.group(1)), int(m.group(2)), int(m.group(3))))
    m = _DATE_MDY_RE.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        if a > 12 and b <= 12:
            return ("date", (y, b, a))
        return ("date", (y, a, b))
    m = _DATE_MON_RE.match(s)
    if m:
        if m.group(1):
            d, mon, y = int(m.group(1)), _MONTH_MAP.get(m.group(2).lower()), int(m.group(3))
        else:
            mon, d, y = _MONTH_MAP.get(m.group(4).lower()), int(m.group(5)), int(m.group(6))
        if mon:
            return ("date", (y, mon, d))

    m = _NUM_UNIT_RE.match(s)
    if m:
        return ("num_unit", (round(float(m.group(1).replace(",", "")), 4), m.group(2).lower().strip(".")))

    toks = [w for w in re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split() if w not in _STR_STOP]
    return ("str", " ".join(toks) if toks else s.lower())


def _clause_figures(text: str) -> dict[str, set]:
    money: set[float] = set()
    for m in _INLINE_MONEY_RE.finditer(text or ""):
        num = float(m.group(1).replace(",", ""))
        mult = {"thousand": 1e3, "million": 1e6, "billion": 1e9}.get((m.group(2) or "").lower(), 1.0)
        money.add(round(num * mult, 2))
    pct = {round(float(m.group(1)), 4) for m in _INLINE_PCT_RE.finditer(text or "")}
    dur: set[float] = set()
    for m in _INLINE_DUR_RE.finditer(text or ""):
        if m.group(1) or m.group(2):
            n = float(m.group(1) or m.group(2))
        else:
            n = float(_WORD_NUMS.get((m.group(3) or "").lower(), -1))
        if n >= 0:
            dur.add(round(n * _UNIT_DAYS[m.group(4).lower()], 2))
    return {"money": money, "pct": pct, "dur": dur}


def _parse_comparable(val: Any) -> tuple[str, Any]:
    """Parse scalar into canonical typed comparable pair for deterministic checks."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return ("num", float(val))
    s = str(val or "").strip()
    m = _PLAIN_NUM_RE.match(s)
    if m:
        return ("num", float(m.group(1).replace(",", "")))
    ck = _canon_scalar(s)
    if ck[0] in ("money", "pct", "dur", "date", "num_unit"):
        return ck
    return ("str", ck[1])


def _extract_numeric(val: Any) -> float | None:
    """Extract numeric magnitude from scalar, money, pct, dur, or num_unit."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    ck = _parse_comparable(val)
    if ck[0] in ("num", "money", "pct", "dur"):
        return float(ck[1])
    if ck[0] == "num_unit":
        return float(ck[1][0])
    s = str(val).strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner and not inner.startswith("-"):
            ic = _parse_comparable(inner)
            if ic[0] in ("num", "money"):
                return -abs(float(ic[1]))
    figs = _clause_figures(s)
    if len(figs["money"]) == 1:
        return float(next(iter(figs["money"])))
    if len(figs["pct"]) == 1:
        return float(next(iter(figs["pct"])))
    if len(figs["dur"]) == 1:
        return float(next(iter(figs["dur"])))
    return None
