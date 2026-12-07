"""Hierarchical document outline tree. Stdlib only, zero domain vocabularies."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

from ..ingest.types import Document, TextBlock, doc_cache_key
from .reading import order_blocks


@dataclass
class SectionNode:
    id: str
    title: str
    level: int
    page_start: int
    page_end: int
    bbox: tuple[float, float, float, float] | None
    children: list[SectionNode] = field(default_factory=list)
    body: str = ""
    parent_id: str | None = None

    def full_body(self) -> str:
        """Return own body plus nested descendant titles and bodies in order."""
        parts = [self.body] if self.body.strip() else []
        for ch in self.children:
            sub = ch.full_body()
            if ch.title and sub:
                parts.append(f"{ch.title}\n{sub}")
            elif ch.title:
                parts.append(ch.title)
            elif sub:
                parts.append(sub)
        return "\n".join(parts)


_PAGE_NUM_RE = re.compile(r"^(?:\d{1,4}|page\s+\d+(?:\s+of\s+\d+)?)$", re.I)
_DECIMAL_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+((?:[A-Z]|\d+(?:st|nd|rd|th)\b)[^\n]*)$")
_LABELED_RE = re.compile(
    r"^((?i:Part|Chapter|Article|Section|Clause|Item|Appendix|Schedule|Exhibit))\s+"
    r"([IVXLC]+|\d+(?:\.\d+)*|[A-Z])\.?\s*(?:[:\-—.]\s*|\s+)?(.*)$"
)
_SECT_SIGN_RE = re.compile(r"^§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?)\.?\s*(.*)$")
_ID_PREFIX_RE = re.compile(
    r"^(?:part|chapter|article|art\.?|section|sec\.?|clause|item|appendix|schedule|exhibit|paragraph|para\.?|rule|§+)\s*(?:no\.?\s*)?"
)
_ROMAN_RE = re.compile(r"^([IVX]{1,5})\.\s+([A-Z][^\n]*)$")
_LETTER_RE = re.compile(r"^([A-Z](?:\.\d+)*)\.?\s+([A-Z][A-Za-z0-9][^\n]*)$")
_SUBITEM_PAREN_RE = re.compile(r"^(\d{1,2})\)\s+([A-Z][^\n]*)$")
_CAPTION_RE = re.compile(
    r"^(?:Table|Figure|Fig\.|Equation|Eq\.|Algorithm|Listing|Box|Chart|"
    r"Lemma|Theorem|Corollary|Proposition|Remark|Proof|Claim|Fact|Conjecture|Observation|Example|Definition)(?:\s+\d+|\s*[:.])"
    r"|^(?:Keywords|Index\s+Terms)\b",
    re.I,
)
_BIB_ENTRY_RE = re.compile(r"^[A-Z]\.\s")
_BIB_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_OUTLINE_PREFIX_RE = re.compile(r"^(?:\d+(?:\.\d+){0,3}\.?|[IVX]{1,5}\.?|[A-Z](?:\.\d+)*\.)$")
_WORD2_RE = re.compile(r"[A-Za-z]{2,}")
_PROSE_VERB_RE = re.compile(r"\b(?:is|was|are|were|has|have|had|discusses|presents|shows|describes|summarizes|contains)\b")
_NOISE_STAMP_RE = re.compile(r"(?i)^(?:arxiv:|https?://|www\.|mailto:|preprint\b|published as\b|proceedings of\b)")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

_TOP_STRUCTURAL = frozenset({
    "abstract", "executive summary", "summary", "overview", "preamble",
    "introduction", "related work", "background", "discussion",
    "conclusion", "conclusions", "acknowledgments", "acknowledgements",
    "references", "bibliography", "appendix", "appendices",
    "ethical considerations", "ethics statement", "limitations",
    "broader impact", "reproducibility statement", "author contributions",
})
_TOP_KEYWORDS = frozenset({"part", "chapter", "article", "appendix", "schedule", "exhibit"})
_BIB_SECTIONS = frozenset({"references", "bibliography"})
_ACK_SECTIONS = frozenset({"acknowledgments", "acknowledgements", "acknowledgement"})

_CITE_AUTHOR_RE = re.compile(r"^[A-Z]\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?,\s+[A-Z]\.")
_CITE_AND_RE = re.compile(r"\b(?:and|&)\s+[A-Z]\.\s*(?:[A-Z]\.\s*)?[A-Z][a-z]+")
_CITE_COMMA_INIT_RE = re.compile(r",\s*[A-Z]\.\s*(?:[A-Z]\.\s*)?[A-Z][a-z]+")
_CITE_JOURNAL_RE = re.compile(r"\b(?:Phys\.|Opt\.|Rev\.|Lett\.|Soc\.|Proc\.|Trans\.)\b.*\d")
_AFFIL_WORD_RE = re.compile(
    r"\b(?:department|university|institute|school|laboratory|college|center|"
    r"observatory|academy|hospital|street|road|avenue|china|usa|germany|france|"
    r"japan|canada|italy|spain|uk)\b",
    re.I,
)
_MONTH_YEAR_RE = re.compile(
    r"^(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}$",
    re.I,
)


def _is_citation_line(t: str) -> bool:
    """True when text matches a bibliography entry or multi-author citation list."""
    return bool(
        _CITE_AUTHOR_RE.match(t)
        or _CITE_AND_RE.search(t)
        or _CITE_COMMA_INIT_RE.search(t)
        or _CITE_JOURNAL_RE.search(t)
    )


def _box_union(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        round(min(a[0], b[0]), 2),
        round(min(a[1], b[1]), 2),
        round(max(a[2], b[2]), 2),
        round(max(a[3], b[3]), 2),
    )


def _body_font_size(items: list[tuple[int, TextBlock]]) -> float:
    """Dominant font size across long narrative blocks."""
    weights: Counter[float] = Counter()
    all_weights: Counter[float] = Counter()
    for _, blk in items:
        fs = round(blk.font_size, 1)
        if fs <= 0:
            continue
        n = len(blk.text)
        all_weights[fs] += n
        if n >= 35 and not blk.bold:
            weights[fs] += n
    src = weights or all_weights
    return src.most_common(1)[0][0] if src else 10.0


def _is_vertical_stamp(blk: TextBlock) -> bool:
    w = max(blk.bbox[2] - blk.bbox[0], 1.0)
    h = max(blk.bbox[3] - blk.bbox[1], 1.0)
    return h > 2.5 * w and len(blk.text) >= 6


def _is_title_like(text: str) -> bool:
    words = [re.sub(r"[^A-Za-z]", "", w) for w in text.split()]
    words = [w for w in words if len(w) >= 3]
    if not words:
        return True
    caps = sum(1 for w in words if w[0].isupper())
    return caps / len(words) >= 0.55


def _looks_heading_seed(blk: TextBlock, body_fs: float) -> bool:
    t = blk.text.strip()
    if not t or len(t) > 100 or t.endswith((",", ";")):
        return False
    if _CAPTION_RE.match(t) or _NOISE_STAMP_RE.match(t):
        return False
    if blk.font_size >= body_fs + 0.5 or blk.bold:
        return True
    if _DECIMAL_RE.match(t) or _LABELED_RE.match(t) or _ROMAN_RE.match(t) or _LETTER_RE.match(t) or _SECT_SIGN_RE.match(t):
        return len(t.split()) <= 10
    return False


def _starts_new_heading(text: str) -> bool:
    t = text.strip()
    return bool(_DECIMAL_RE.match(t) or _LABELED_RE.match(t) or _ROMAN_RE.match(t) or _CAPTION_RE.match(t) or _SECT_SIGN_RE.match(t))


def _merge_horizontal_prefixes(raw_items: list[tuple[int, TextBlock]]) -> list[tuple[int, TextBlock]]:
    """Rejoin separated outline numbers ('1.', 'I.', '4.1') with their adjacent heading text."""
    out = list(raw_items)
    consumed: set[int] = set()
    n = len(out)
    for i in range(n):
        if i in consumed:
            continue
        pg, blk = out[i]
        t = blk.text.strip()
        if not t or len(t) > 12 or not _OUTLINE_PREFIX_RE.match(t):
            continue
        cy = (blk.bbox[1] + blk.bbox[3]) / 2.0
        # Look nearby in reading order for the right-hand heading block on the same baseline
        best_j = -1
        best_score = (999.0, 999.0)
        wide_prefix = blk.bold or blk.font_size >= 10.5 or "." in t
        ytol_mult = 0.65 if wide_prefix else 0.45
        ytol_min = 5.0 if wide_prefix else 4.0
        for j in range(max(0, i - 6), min(n, i + 7)):
            if j == i or j in consumed:
                continue
            npg, nxt = out[j]
            if npg != pg:
                continue
            ncy = (nxt.bbox[1] + nxt.bbox[3]) / 2.0
            dy0 = abs(nxt.bbox[1] - blk.bbox[1])
            ytol = max(ytol_min, ytol_mult * max(blk.font_size, nxt.font_size, 8.0))
            if min(abs(ncy - cy), dy0) > ytol:
                continue
            dx = nxt.bbox[0] - blk.bbox[2]
            if -2.0 <= dx <= 45.0 and nxt.text[:1].isalnum() and _WORD2_RE.search(nxt.text):
                score = (round(dy0 / 2.0), dx)
                if score < best_score:
                    best_score = score
                    best_j = j
        if best_j >= 0:
            _, nxt = out[best_j]
            merged_blk = TextBlock(
                text=f"{t} {nxt.text.strip()}",
                bbox=_box_union(blk.bbox, nxt.bbox),
                font_size=max(blk.font_size, nxt.font_size),
                bold=blk.bold or nxt.bold,
                line_no=min(blk.line_no, nxt.line_no),
            )
            keep_idx = min(i, best_j)
            drop_idx = max(i, best_j)
            out[keep_idx] = (pg, merged_blk)
            consumed.add(drop_idx)
    return [it for idx, it in enumerate(out) if idx not in consumed]


_NON_HEADING_FOLLOW_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|may|will|shall|seeks|denote|distributed|defined|shown|discussed)\b",
    re.I,
)


def _merge_wrapped_headings(
    page_items: list[tuple[int, TextBlock, float]],
    body_fs: float,
) -> list[tuple[int, TextBlock, float]]:
    """Merge multi-line wrapped headings that share identical typography and alignment."""
    out: list[tuple[int, TextBlock, float]] = []
    i = 0
    n = len(page_items)
    while i < n:
        pg, cur, gap_above = page_items[i]
        if _looks_heading_seed(cur, body_fs):
            merged_lines = 1
            while i + 1 < n and merged_lines < 3:
                npg, nxt, _ = page_items[i + 1]
                if npg != pg:
                    break
                if abs(nxt.font_size - cur.font_size) > 0.4 or nxt.bold != cur.bold:
                    break
                dy = nxt.bbox[1] - cur.bbox[3]
                if dy < -2.0 or dy > 1.5 * max(cur.font_size, 8.0):
                    break
                if abs(nxt.bbox[0] - cur.bbox[0]) > 38.0 and (
                    # Centered headings can shift x0 significantly across lines while sharing center x
                    abs(((nxt.bbox[0] + nxt.bbox[2]) / 2.0) - ((cur.bbox[0] + cur.bbox[2]) / 2.0)) > 24.0
                ):
                    break
                nt = nxt.text.strip()
                ct = cur.text.strip()
                if not nt or len(ct) + 1 + len(nt) > 130 or _starts_new_heading(nt):
                    break
                if ct.lower() in _TOP_STRUCTURAL or nt.lower() == ct.lower():
                    break
                if ct.endswith("."):
                    break
                if ct.isupper() and not nt.isupper():
                    break
                if ". " in nt or (len(nt.split()) >= 7 and not _is_title_like(nt)) or (len(nt.split()) >= 6 and _NON_HEADING_FOLLOW_RE.search(nt)):
                    break
                if nt.endswith(".") and len(nt.split()) > 10:
                    break
                cur = TextBlock(
                    text=f"{cur.text} {nt}",
                    bbox=_box_union(cur.bbox, nxt.bbox),
                    font_size=cur.font_size,
                    bold=cur.bold,
                    line_no=cur.line_no,
                )
                i += 1
                merged_lines += 1
        out.append((pg, cur, gap_above))
        i += 1
    return out


def _clean_unnumbered_title(text: str) -> str:
    return text.strip().rstrip(":").strip()


def _detect_page_height(doc: Document) -> dict[int, float]:
    heights: dict[int, float] = {}
    for p in doc.pages:
        if p.blocks:
            heights[p.number] = max(b.bbox[3] for b in p.blocks) + 20.0
    return heights


def _extract_doc_title(
    items: list[tuple[int, TextBlock, float]],
    body_fs: float,
) -> tuple[str, set[tuple[int, int]]]:
    """Identify the document title on page 1 and return (title, consumed_keys)."""
    p1 = [
        (pg, blk) for pg, blk, _ in items
        if pg == 1 and blk.bbox[1] <= 380.0 and len(blk.text.strip()) > 2 and not _starts_new_heading(blk.text)
    ]
    if not p1:
        return "", set()
    max_fs = max(blk.font_size for _, blk in p1)
    if max_fs < body_fs + 1.5:
        return "", set()
    title_blocks = [
        blk for _, blk in p1
        if blk.font_size >= max_fs - 0.5 and len(blk.text) <= 220 and not _NOISE_STAMP_RE.match(blk.text)
    ]
    if not title_blocks:
        return "", set()
    # Keep only a contiguous top group so a large section later on page 1 isn't swallowed
    kept = [title_blocks[0]]
    for blk in title_blocks[1:]:
        if blk.bbox[1] - kept[-1].bbox[3] <= 2.2 * max(kept[-1].font_size, 10.0):
            kept.append(blk)
        else:
            break
    title = " ".join(b.text for b in kept).strip()
    consumed = {(1, b.line_no) for b in kept}
    return title, consumed


def _style_key(blk: TextBlock) -> tuple[float, int]:
    return (round(blk.font_size * 2.0) / 2.0, 1 if blk.bold else 0)


def _classify_heading(
    text: str,
    blk: TextBlock | None,
    body_fs: float,
    gap_above: float,
    seen_letter_root: bool,
    seen_roman_root: bool,
    in_bib: bool,
    style_levels: dict[tuple[float, int], int],
    has_numbered: bool,
    has_std_start: bool,
    seen_main_section: bool,
    page_number: int,
    uniform_font: bool = False,
) -> tuple[str, str, int] | None:
    """Return (node_id, title, level) if block/line is a structural heading, else None."""
    t = " ".join(text.split())
    if not t or len(t) > 220 or (len(t) > 130 and not t.startswith("§")) or t.endswith((",", ";")):
        return None
    if _CAPTION_RE.match(t) or _NOISE_STAMP_RE.match(t) or _PAGE_NUM_RE.match(t) or _is_citation_line(t):
        return None
    prominent = False
    bold_prominent = False
    if blk is not None:
        prominent = blk.font_size >= body_fs + 0.4 or blk.bold
        bold_prominent = blk.bold and blk.font_size >= body_fs - 0.3

    if in_bib:
        # Inside References/Bibliography/Acknowledgments, only allow References/Appendix or prominent non-citation top sections
        low_c = _clean_unnumbered_title(t).lower()
        if low_c in (_BIB_SECTIONS | {"appendix", "appendices"}):
            return "", _clean_unnumbered_title(t), 1
        ml = _LABELED_RE.match(t)
        if ml and ml.group(1).lower() in _TOP_KEYWORDS:
            sid = f"{ml.group(1).title()} {ml.group(2)}"
            title = f"{sid} {ml.group(3)}".strip() if ml.group(3) else sid
            return sid, title, 1
        ma = _LETTER_RE.match(t)
        if ma and blk is not None and prominent and "." not in ma.group(1) and len(t.split()) <= 10:
            if not re.match(r"^[A-Z]\.\s", ma.group(2)) and not _BIB_YEAR_RE.search(ma.group(2)):
                return ma.group(1), t, 1
        md_bib = _DECIMAL_RE.match(t)
        if md_bib and blk is not None and prominent and "." not in md_bib.group(1):
            num_b, rest_b = md_bib.group(1), md_bib.group(2).strip()
            top_b = int(num_b)
            is_cite = bool(_BIB_ENTRY_RE.match(rest_b) or (_BIB_YEAR_RE.search(rest_b) and ("," in rest_b or ";" in rest_b)))
            if 1 <= top_b <= 50 and not is_cite and len(rest_b.split()) <= 10 and not (t.endswith(".") and len(rest_b.split()) > 6):
                return num_b, t, 1
        return None

    # 1. Labeled generic headings: Article I, Section 2.1, Appendix A, Part II, etc.
    ml = _LABELED_RE.match(t)
    if ml:
        kw, ident, rest = ml.group(1), ml.group(2), ml.group(3).strip()
        words_ok = len(t.split()) <= 14
        not_prose = (not rest or not rest[0].islower()) and not (_PROSE_VERB_RE.search(rest) and not prominent)
        # Guard inline body cross-references such as 'Section 3.1. In particular, ...'
        inline_xref = (
            blk is not None
            and not prominent
            and kw.lower() == "section"
            and bool(re.match(rf"(?i)^section\s+{re.escape(ident)}\.\s+\S", t))
            and (len(rest.split()) >= 3 or "," in rest or "=" in rest)
        )
        if not inline_xref and words_ok and not_prose and not (rest.endswith(".") and len(rest.split()) > 8 and not prominent):
            lvl = 1 if kw.lower() in _TOP_KEYWORDS else max(1, ident.count(".") + 1)
            return f"{kw.title()} {ident}", t, lvl

    # 1b. Section-sign headings: § 1.12 Title, § 240.15c3-1 Title
    ms = _SECT_SIGN_RE.match(t)
    if ms:
        ident_s, rest_s = ms.group(1), ms.group(2).strip()
        if len(t.split()) <= 26 and not re.search(r"\b(?:shall|must)\b", rest_s, re.I):
            return f"§ {ident_s}", t, 1

    # 2. Decimal outline numbers: 1 Introduction, 2.1 Methods, 2.1.3 Setup
    md = _DECIMAL_RE.match(t)
    if md:
        num_str, rest = md.group(1), md.group(2).strip()
        top_num = int(num_str.split(".", 1)[0])
        is_bib_cite = bool(_BIB_ENTRY_RE.match(rest) or (_BIB_YEAR_RE.search(rest) and ("," in rest or ";" in rest)))
        if 1 <= top_num <= 50 and not _YEAR_RE.match(num_str) and not is_bib_cite:
            words = rest.split()
            if len(words) <= 15:
                allow = False
                if "." not in num_str and seen_roman_root and not prominent:
                    return None
                # Reject unprominent figure axis/tick/quantity labels ('15 PWLS', '8 V[ms-1]', '1 Ncores')
                if blk is not None and not prominent:
                    if blk.font_size < body_fs - 0.5:
                        return None
                    if re.search(r"[=\[\]<>^~∥]|/[a-z]", rest):
                        return None
                    if "." not in num_str and len(words) == 1 and not t.split()[0].endswith("."):
                        if rest.isupper() or any(c.isdigit() for c in rest) or len(rest) <= 6:
                            return None
                if "." not in num_str and page_number == 1 and not seen_main_section:
                    if _MONTH_YEAR_RE.match(rest):
                        return None
                    if not prominent and _AFFIL_WORD_RE.search(rest):
                        return None
                    if "," in rest and (re.search(r"\b\d{5,6}\b", rest) or _AFFIL_WORD_RE.search(rest)):
                        return None
                if blk is not None:
                    if prominent:
                        allow = not (t.endswith(".") and len(words) > 10)
                    elif "." in num_str and len(words) <= 14 and not t.endswith(".") and gap_above >= 0.15 * body_fs:
                        allow = True
                    elif "." in num_str and gap_above >= 0.35 * body_fs and _is_title_like(rest):
                        allow = True
                    elif "." not in num_str and gap_above >= 0.35 * body_fs and (_is_title_like(rest) or (len(words) <= 6 and not rest.endswith("."))):
                        allow = True
                    elif uniform_font and len(words) <= 6 and _is_title_like(rest) and not _PROSE_VERB_RE.search(rest):
                        allow = True
                else:
                    if _is_title_like(rest) or (len(words) <= 7 and (not rest.endswith(".") or (len(rest) <= 70 and not _PROSE_VERB_RE.search(rest)))):
                        allow = True
                if allow:
                    return num_str, t, min(4, num_str.count(".") + 1)

    # 2b. IEEE level-3 parenthesized numeric sub-subsections: 1) Title
    mp = _SUBITEM_PAREN_RE.match(t)
    if mp and seen_roman_root:
        rest_p = mp.group(2).strip()
        words_p = rest_p.split()
        if len(words_p) <= 10 and not t.endswith(".") and (blk is None or prominent or gap_above >= 0.2 * body_fs):
            return mp.group(1), t, 3

    # 3. Roman numerals: I. INTRODUCTION, II. RELATED WORK (reject author initials 'V. M. Silkin')
    mr = _ROMAN_RE.match(t)
    if mr and len(t.split()) <= 12:
        rest = mr.group(2).strip()
        if re.match(r"^[A-Z]\.\s", rest):
            return None
        if (blk is None or prominent or _is_title_like(rest)) and not (len(rest.split()) > 8 and t.endswith(".")):
            return mr.group(1), t, 1

    # 4. Lettered / Appendix outline: A.1 Dataset, A Proofs, or IEEE A. Subsection
    ma = _LETTER_RE.match(t)
    if ma and len(t.split()) <= 12:
        lit, rest_a = ma.group(1), ma.group(2).strip()
        if re.match(r"^[A-Z]\.\s", rest_a) or _BIB_YEAR_RE.search(rest_a):
            return None
        has_dot = bool(re.match(r"^[A-Z](?:\.\d+)*\.\s+", t))
        if "." in lit and not t.endswith("."):
            if (blk is not None and prominent) or seen_letter_root or seen_main_section or (has_dot and _is_title_like(rest_a)):
                return lit, t, min(4, 1 + lit.count("."))
        elif len(lit) == 1:
            if seen_roman_root:
                if has_dot and not (t.endswith(".") and len(rest_a.split()) > 8) and (blk is None or prominent or gap_above >= 0.15 * body_fs or len(t.split()) <= 12):
                    return lit, t, 2
                return None
            if not t.endswith(".") and lit != "I" and (blk is not None and prominent and (seen_main_section or gap_above >= 0.3 * body_fs)):
                return lit, t, 1

    # 5. Unnumbered prominent headings
    if not (2 <= len(t) <= 100) or "@" in t:
        return None
    if not _WORD2_RE.search(t):
        return None
    words = t.split()
    if len(words) <= 12:
        low_clean = _clean_unnumbered_title(t).lower()
        if blk is not None:
            is_std = low_clean in _TOP_STRUCTURAL
            # Guard page-1 metadata (authors/affiliations) above main sections
            if page_number == 1 and not seen_main_section and (has_numbered or has_std_start) and not is_std:
                return None
            if t.endswith(":") and not is_std:
                return None
            if is_std and (prominent or bold_prominent or gap_above >= 0.25 * body_fs or len(words) <= 3):
                return "", _clean_unnumbered_title(t), 1
            if not is_std:
                if has_numbered and len(words) == 1:
                    return None
                if not t[0].isupper() or re.match(r"^[A-Z]\.\s*[A-Z]?\.", t):
                    return None
                alpha_cnt = sum(1 for c in t if c.isalpha())
                if alpha_cnt < 0.45 * len(t):
                    return None
                if _BIB_YEAR_RE.search(t) or re.search(r"\d{3,}\s*\(", t) or "=" in t:
                    return None
                larger = blk.font_size >= body_fs + 0.85
                bold_head = bold_prominent and gap_above >= 0.3 * body_fs and _is_title_like(t)
                short_bold = (
                    (not has_numbered) and bold_prominent and gap_above >= 0.25 * body_fs
                    and len(words) <= 8 and not t.endswith(".") and not _PROSE_VERB_RE.search(t)
                )
                if (larger or bold_head or short_bold) and not (t.endswith(".") and len(words) > 6):
                    lvl = style_levels.get(_style_key(blk), 2 if (not larger and blk.bold) else 1)
                    return "", _clean_unnumbered_title(t), lvl
        else:
            if low_clean in _TOP_STRUCTURAL or (t.isupper() and 1 <= len(words) <= 8 and any(c.isalpha() for c in t)):
                return "", _clean_unnumbered_title(t), 1

    return None


def _calibrate_styles(
    items: list[tuple[int, TextBlock, float]],
    body_fs: float,
) -> tuple[dict[tuple[float, int], int], bool]:
    """Learn style->level mapping from explicitly numbered headings or unnumbered font hierarchy."""
    style_counts: dict[tuple[float, int], Counter[int]] = {}
    has_numbered = False
    for _, blk, gap_above in items:
        t = " ".join(blk.text.split())
        md = _DECIMAL_RE.match(t)
        if md and 1 <= int(md.group(1).split(".", 1)[0]) <= 50 and not _YEAR_RE.match(md.group(1)):
            if blk.font_size >= body_fs + 0.4 or blk.bold or gap_above >= 0.35 * body_fs:
                lvl = min(4, md.group(1).count(".") + 1)
                style_counts.setdefault(_style_key(blk), Counter())[lvl] += 1
                has_numbered = True
        elif _ROMAN_RE.match(t) and (blk.font_size >= body_fs - 0.1 or blk.bold or t.isupper()):
            style_counts.setdefault(_style_key(blk), Counter())[1] += 1
            has_numbered = True
    if has_numbered:
        levels = {sk: cnt.most_common(1)[0][0] for sk, cnt in style_counts.items()}
        return levels, True

    # Unnumbered fallback: rank prominent non-metadata style tiers descending -> levels 1..4
    unnum_styles: set[tuple[float, int]] = set()
    saw_std = False
    for pg, blk, gap_above in items:
        t = " ".join(blk.text.split())
        if _clean_unnumbered_title(t).lower() in _TOP_STRUCTURAL:
            saw_std = True
        if pg == 1 and not saw_std:
            continue
        words = t.split()
        if not t or len(words) > 10 or t.endswith((",", ";", ":")) or "@" in t or not t[0].isupper():
            continue
        if _CAPTION_RE.match(t) or _NOISE_STAMP_RE.match(t) or _is_citation_line(t):
            continue
        if _clean_unnumbered_title(t).lower() in _TOP_STRUCTURAL:
            unnum_styles.add(_style_key(blk))
            continue
        if _PROSE_VERB_RE.search(t) or _BIB_YEAR_RE.search(t):
            continue
        if blk.font_size >= body_fs + 0.8 or (blk.bold and blk.font_size >= body_fs - 0.3 and gap_above >= 0.25 * body_fs):
            unnum_styles.add(_style_key(blk))

    ordered_styles = sorted(unnum_styles, key=lambda sk: (-sk[0], -sk[1]))
    levels: dict[tuple[float, int], int] = {}
    cur_lvl = 0
    prev_fs = None
    prev_b = None
    for fs, b in ordered_styles:
        if prev_fs is None or abs(prev_fs - fs) >= 0.5 or b != prev_b:
            cur_lvl = min(4, cur_lvl + 1)
            prev_fs, prev_b = fs, b
        levels[(fs, b)] = cur_lvl
    return levels, False


def _append_body(node: SectionNode, text: str) -> None:
    if not text:
        return
    node.body = f"{node.body}\n{text}" if node.body else text


def _order_page_blocks(blks: list[TextBlock], ph: float) -> list[TextBlock]:
    """Reconstruct 2D reading order across spatial page blocks via XY-Cut."""
    return order_blocks(blks, page_height=ph)


def _in_table_boxes(pg: int, blk: TextBlock, table_boxes: dict[int, list[list[float]]]) -> bool:
    boxes = table_boxes.get(pg)
    if not boxes:
        return False
    cx = (blk.bbox[0] + blk.bbox[2]) / 2.0
    cy = (blk.bbox[1] + blk.bbox[3]) / 2.0
    return any(b[0] - 2.0 <= cx <= b[2] + 2.0 and b[1] - 2.0 <= cy <= b[3] + 2.0 for b in boxes)


def _build_from_blocks(doc: Document) -> SectionNode:
    skip = doc.boilerplate_lines
    heights = _detect_page_height(doc)
    table_boxes: dict[int, list[list[float]]] = {}
    for t in doc.tables:
        rects = [c for row in (t.cells or ()) for c in row if len(c) == 4]
        if t.header_cells:
            rects.extend(c for c in t.header_cells if len(c) == 4)
        if rects:
            tx0 = min(r[0] for r in rects)
            ty0 = min(r[1] for r in rects)
            tx1 = max(r[2] for r in rects)
            ty1 = max(r[3] for r in rects)
            table_boxes.setdefault(t.page_number, []).append([tx0, ty0, tx1, ty1])
    raw_items: list[tuple[int, TextBlock]] = []
    already_ordered = bool(doc.meta.get("ingest"))
    for p in doc.pages:
        if p.sparse:
            continue
        ph = heights.get(p.number, 792.0)
        page_blks: list[TextBlock] = []
        for blk in p.blocks:
            s = blk.text.strip()
            if not s or s in skip or _is_vertical_stamp(blk):
                continue
            if _PAGE_NUM_RE.match(s) and (blk.bbox[3] <= 0.08 * ph or blk.bbox[1] >= 0.92 * ph):
                continue
            if blk.bbox[3] <= 0.045 * ph or blk.bbox[1] >= 0.955 * ph:
                if blk.font_size < 9.5 or len(s) <= 45:
                    continue
            page_blks.append(blk)
        ordered_blks = page_blks if already_ordered else _order_page_blocks(page_blks, ph)
        for blk in ordered_blks:
            raw_items.append((p.number, blk))

    raw_items = _merge_horizontal_prefixes(raw_items)
    raw_items = [(pg, b) for pg, b in raw_items if not _PAGE_NUM_RE.match(b.text.strip())]
    body_fs = _body_font_size(raw_items)
    with_gaps: list[tuple[int, TextBlock, float]] = []
    prev_pg = -1
    prev_y1 = 0.0
    prev_x0 = 0.0
    for pg, blk in raw_items:
        # Column jump within same page gets a clean heading spacing reset
        if pg != prev_pg or blk.bbox[1] < prev_y1 - 20.0 or abs(blk.bbox[0] - prev_x0) > 150.0:
            gap = body_fs
        else:
            gap = max(0.0, blk.bbox[1] - prev_y1)
        with_gaps.append((pg, blk, gap))
        prev_pg, prev_y1, prev_x0 = pg, blk.bbox[3], blk.bbox[0]

    merged = _merge_wrapped_headings(with_gaps, body_fs)
    doc_title, title_consumed = _extract_doc_title(merged, body_fs)
    filtered = [(pg, b, g) for pg, b, g in merged if (pg, b.line_no) not in title_consumed]
    style_levels, has_numbered = _calibrate_styles(filtered, body_fs)
    has_std_start = any(
        pg <= 2 and (
            _clean_unnumbered_title(b.text).lower() in _TOP_STRUCTURAL
            or _ROMAN_RE.match(" ".join(b.text.split()))
            or _DECIMAL_RE.match(" ".join(b.text.split()))
        )
        for pg, b, _ in filtered
    )

    uniform_font = not any(
        b.bold or abs(b.font_size - body_fs) >= 0.6
        for _, b, _ in filtered
    )

    first_pg = doc.pages[0].number if doc.pages else 1
    root = SectionNode(id="root", title=doc_title, level=0, page_start=first_pg, page_end=first_pg, bbox=None)
    stack: list[SectionNode] = [root]
    auto_idx = 0
    seen_ids: set[str] = {"root"}
    seen_letter_root = False
    seen_roman_root = False
    seen_main_section = False
    in_appendix = False

    for pg, blk, gap in filtered:
        top_low = (stack[1].title or "").lower() if len(stack) > 1 else ""
        in_bib = any(b in top_low for b in (_BIB_SECTIONS | _ACK_SECTIONS))
        if _in_table_boxes(pg, blk, table_boxes):
            cls = None
        else:
            cls = _classify_heading(
                blk.text, blk, body_fs, gap, seen_letter_root, seen_roman_root, in_bib,
                style_levels, has_numbered, has_std_start, seen_main_section, pg,
                uniform_font=uniform_font,
            )
        if cls is not None:
            sid, title, lvl = cls
            if not sid:
                auto_idx += 1
                sid = f"h_{auto_idx}"
            base_sid = sid
            dup = 2
            while sid in seen_ids:
                sid = f"{base_sid}_{dup}"
                dup += 1
            seen_ids.add(sid)
            if base_sid[:1].isalpha() and len(base_sid) == 1:
                seen_letter_root = True
            if _ROMAN_RE.match(title):
                seen_roman_root = True
            if title.lower().startswith("appendix") or (len(base_sid) == 1 and base_sid.isalpha() and lvl == 1):
                in_appendix = True
            elif lvl == 1 and any(b in title.lower() for b in _BIB_SECTIONS):
                in_appendix = False
            if in_appendix and "." not in base_sid and _DECIMAL_RE.match(title):
                lvl = min(4, lvl + 1)
            if _DECIMAL_RE.match(title) or _ROMAN_RE.match(title) or title.lower() in {"abstract", "introduction"}:
                seen_main_section = True
            # Normalize labeled sub-levels when inside Part/Article at level 1
            if lvl == 1 and len(stack) > 1 and stack[-1].level == 1 and _LABELED_RE.match(title):
                kw = _LABELED_RE.match(title).group(1).lower()
                if kw not in _TOP_KEYWORDS and _LABELED_RE.match(stack[-1].title or ""):
                    pkw = _LABELED_RE.match(stack[-1].title).group(1).lower()
                    if pkw in _TOP_KEYWORDS:
                        lvl = 2
            while len(stack) > 1 and stack[-1].level >= lvl:
                stack.pop()
            node = SectionNode(
                id=sid,
                title=title,
                level=lvl,
                page_start=pg,
                page_end=pg,
                bbox=blk.bbox,
                parent_id=stack[-1].id,
            )
            stack[-1].children.append(node)
            stack.append(node)
            for snode in stack:
                if pg > snode.page_end:
                    snode.page_end = pg
        else:
            _append_body(stack[-1], blk.text)
            for snode in stack:
                if pg > snode.page_end:
                    snode.page_end = pg
    return root


def _build_from_text(doc: Document) -> SectionNode:
    skip = doc.boilerplate_lines
    first_pg = doc.pages[0].number if doc.pages else 1
    root = SectionNode(id="root", title="", level=0, page_start=first_pg, page_end=first_pg, bbox=None)
    stack: list[SectionNode] = [root]
    auto_idx = 0
    seen_ids: set[str] = {"root"}
    seen_letter_root = False
    seen_main_section = False

    for p in doc.pages:
        if p.sparse:
            continue
        lines = [ln.strip() for ln in p.text.splitlines()]
        for i, ln in enumerate(lines):
            if not ln or ln in skip or _PAGE_NUM_RE.match(ln):
                continue
            gap = 12.0 if (i == 0 or not lines[i - 1]) else 0.0
            in_bib = len(stack) > 1 and stack[1].title.lower() in _BIB_SECTIONS
            cls = _classify_heading(
                ln, None, 10.0, gap, seen_letter_root, False, in_bib,
                {}, True, True, seen_main_section, p.number,
            )
            if cls is not None:
                sid, title, lvl = cls
                if not sid:
                    auto_idx += 1
                    sid = f"h_{auto_idx}"
                base_sid = sid
                dup = 2
                while sid in seen_ids:
                    sid = f"{base_sid}_{dup}"
                    dup += 1
                seen_ids.add(sid)
                if _DECIMAL_RE.match(title) or _ROMAN_RE.match(title) or title.lower() in {"abstract", "introduction"}:
                    seen_main_section = True
                while len(stack) > 1 and stack[-1].level >= lvl:
                    stack.pop()
                node = SectionNode(
                    id=sid,
                    title=title,
                    level=lvl,
                    page_start=p.number,
                    page_end=p.number,
                    bbox=None,
                    parent_id=stack[-1].id,
                )
                stack[-1].children.append(node)
                stack.append(node)
            else:
                _append_body(stack[-1], ln)
            for snode in stack:
                if p.number > snode.page_end:
                    snode.page_end = p.number
    return root


def build_tree(doc: Document, *, use_cache: bool = True) -> SectionNode:
    """Build a domain-free hierarchical SectionNode tree from spatial blocks or text.

    Warm hits return the memoized instance; the key rebuilds whenever page
    count or total chars change. Shared read-only: no caller mutates the tree.
    """
    is_lazy = bool(doc.__dict__.get("_lazy_pdf_bytes"))
    key = None
    if use_cache and not is_lazy:
        key = doc_cache_key(doc)
        hit = doc.__dict__.get("_sec_tree_cache")
        if hit is not None and hit[0] == key:
            return hit[1]
    if any(p.blocks for p in doc.pages if not p.sparse):
        stree = _build_from_blocks(doc)
    else:
        stree = _build_from_text(doc)
    if key is not None:
        doc.__dict__["_sec_tree_cache"] = (key, stree)
    return stree


def iter_nodes(root: SectionNode):
    """Yield every SectionNode in pre-order traversal."""
    yield root
    for ch in root.children:
        yield from iter_nodes(ch)


def _norm_id(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).rstrip(".").lower()


def find_node_by_id(root: SectionNode, section_id: str) -> SectionNode | None:
    """Locate a SectionNode by normalized id (e.g. '7.2', '§ 1.12', or 'Section 7.2')."""
    want = _norm_id(section_id)
    if not want:
        return None
    bare = _ID_PREFIX_RE.sub("", want)
    for node in iter_nodes(root):
        if node.id == "root":
            continue
        nid = _norm_id(node.id)
        if nid == want or nid == bare:
            return node
        nbare = _ID_PREFIX_RE.sub("", nid)
        if nbare and (nbare == want or nbare == bare):
            return node
    return None


def find_node_for_span(root: SectionNode, verbatim: str) -> list[SectionNode]:
    """Return matching SectionNode path (deepest node first, excluding root) containing verbatim."""
    needle = re.sub(r"\s+", " ", (verbatim or "").strip()).lower()
    if not needle:
        return []
    by_id: dict[str, SectionNode] = {n.id: n for n in iter_nodes(root)}
    matches: list[tuple[int, SectionNode]] = []
    for node in iter_nodes(root):
        if node.id == "root":
            continue
        own = re.sub(r"\s+", " ", f"{node.title}\n{node.body}".strip()).lower()
        if needle in own:
            matches.append((node.level, node))
    if not matches:
        for node in iter_nodes(root):
            if node.id == "root":
                continue
            fb = re.sub(r"\s+", " ", f"{node.title}\n{node.full_body()}".strip()).lower()
            if needle in fb:
                matches.append((node.level, node))
    if not matches:
        return []
    matches.sort(key=lambda it: it[0], reverse=True)
    cur: SectionNode | None = matches[0][1]
    path: list[SectionNode] = []
    while cur is not None and cur.id != "root":
        path.append(cur)
        cur = by_id.get(cur.parent_id) if cur.parent_id else None
    return path
