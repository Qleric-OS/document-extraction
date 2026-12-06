"""Opt-in relative delta arithmetic hook for multi-doc resolution (Slice 7.2)."""
from __future__ import annotations

import re as _re
from typing import Literal

_SCALE = {
    "thousand": 1_000.0,
    "k": 1_000.0,
    "million": 1_000_000.0,
    "m": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "b": 1_000_000_000.0,
}

_BASE_NUM_RE = _re.compile(
    r"(\$?\s*)([\d,]+(?:\.\d+)?)(?:\s*(million|billion|thousand|[MBK]))?(?:\s*(.*))?$",
    _re.I,
)
_DELTA_CLAUSE_RE = _re.compile(
    r"(?i)\b(increased|raised|added|expanded|augmented|supplemented|incremented|"
    r"decreased|reduced|lowered|cut|deducted|diminished|decremented)\s+"
    r"(?:by|an\s+additional)\s+"
    r"(\$?\s*[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|thousand|[MBK]))?(?:\s*(?:%|percent))?)"
)
_ABS_CHANGE_RE = _re.compile(r"(?i)\bfrom\b.{0,80}?\bto\b")
_UP_VERBS = frozenset({"increased", "raised", "added", "expanded", "augmented", "supplemented", "incremented"})


def _parse_scaled_num(raw: str) -> tuple[float, bool, bool, int, str]:
    s = " ".join((raw or "").split())
    m = _BASE_NUM_RE.match(s)
    if not m:
        raise ValueError(f"unparsed numeric value: {raw!r}")
    is_curr = "$" in (m.group(1) or "")
    num_str = m.group(2).replace(",", "")
    dec_places = len(num_str.split(".", 1)[1]) if "." in num_str else 0
    val = float(num_str)
    scale_tok = (m.group(3) or "").lower()
    if scale_tok in _SCALE:
        val *= _SCALE[scale_tok]
        dec_places = 0
    tail = (m.group(4) or "").strip()
    is_pct = False
    if tail.lower().startswith(("%", "percent")):
        is_pct = True
        tail = ""
    return val, is_curr, is_pct, dec_places, tail


class NumericDeltaHook:
    """Opt-in ComputeHook implementing apply_delta(base_value, delta_span) -> str | None."""

    def __init__(
        self,
        *,
        subject_re: str | None = None,
        exclude_re: str | None = None,
        format_mode: Literal["auto", "currency", "number", "unit"] = "auto",
    ) -> None:
        self._subject = _re.compile(subject_re, _re.I) if subject_re else None
        self._exclude = _re.compile(exclude_re, _re.I) if exclude_re else None
        self._format_mode = format_mode

    def apply_delta(self, base_value: str, delta_span: str) -> str | None:
        if not base_value or not delta_span:
            return None
        if self._subject and not self._subject.search(delta_span):
            return None
        if self._exclude and self._exclude.search(delta_span):
            return None
        if _ABS_CHANGE_RE.search(delta_span):
            return None
        m = _DELTA_CLAUSE_RE.search(delta_span)
        if not m:
            # Also scan base_value for leading dollar figure if base_value is a clause span
            return None

        # Extract numeric base from scalar or clause-valued base_value
        base_str = base_value.strip()
        if len(base_str) > 80:
            bm = _re.search(r"\$\s*[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|thousand))?", base_str, _re.I)
            if not bm:
                return None
            base_str = bm.group(0)
        try:
            base_num, base_curr, _, base_dec, base_unit = _parse_scaled_num(base_str)
        except ValueError:
            return None

        verb = m.group(1).lower()
        sign = 1.0 if verb in _UP_VERBS else -1.0
        raw_delta = m.group(2).strip()
        # Check '%' right after match if regex captured digits before trailing '%'
        after = delta_span[m.end():].lstrip()
        is_pct_span = "%" in raw_delta or "percent" in raw_delta.lower() or after.startswith(("%", "percent"))
        try:
            d_num, _, d_pct, d_dec, _ = _parse_scaled_num(raw_delta)
        except ValueError:
            return None
        is_pct = is_pct_span or d_pct

        new_num = base_num * (1.0 + sign * d_num / 100.0) if is_pct else (base_num + sign * d_num)
        if new_num < 0:
            return None

        dec = max(base_dec, 0 if is_pct else d_dec)
        use_curr = self._format_mode == "currency" or (self._format_mode == "auto" and base_curr)
        rounded = round(new_num, 2)
        if dec == 0 and abs(rounded - round(rounded)) < 1e-6:
            formatted = f"{int(round(rounded)):,}"
        else:
            places = max(dec, 2) if use_curr else dec
            formatted = f"{rounded:,.{places}f}" if places > 0 else f"{int(round(rounded)):,}"
        if use_curr:
            formatted = f"${formatted}"
        if base_unit and not use_curr:
            formatted = f"{formatted} {base_unit}"
        return formatted
