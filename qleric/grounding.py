"""Text grounding: prove every extracted value exists in the source."""
from __future__ import annotations

from collections import Counter
import math
import re

_LIGATURES = {
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}

_LIG_TRANS = str.maketrans(_LIGATURES)
_DEHYPHEN_RE = re.compile(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])")
_WS_RE = re.compile(r"\s+")

_NUM_TOK = re.compile(r"(?<![a-z])\$?\d[\d,]*(?:\.\d+)?(?![a-z])")
_OCR_SKIP_TOK = re.compile(r"^(?:[$€£]?\d|[a-z]-?\d+$|\d+(?:st|nd|rd|th)$|\d+-[a-z]+$)")
_OCR_HOMO_TRANS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s"})
_NEG_WORDS = frozenset({
    "not", "no", "never", "neither", "nor", "without", "none",
    "cannot", "can't", "won't", "shan't", "don't", "doesn't",
    "didn't", "isn't", "aren't", "wasn't", "weren't",
})


def normalize_text_for_matching(text: str) -> str:
    """Normalize text to handle PDF extraction quirks (ligatures, hyphenation, whitespace)."""
    if not text:
        return ""
    text = text.translate(_LIG_TRANS)
    text = _DEHYPHEN_RE.sub("", text)  # de-hyphenate word breaks
    text = _WS_RE.sub(" ", text)
    return text.strip().lower()


def _norm_page_text(page) -> str:
    """Normalize page text once and cache on immutable Page objects."""
    if hasattr(page, "__dict__") and hasattr(page, "text"):
        cached = page.__dict__.get("_norm_text_cache")
        if cached is None:
            cached = normalize_text_for_matching(page.text)
            page.__dict__["_norm_text_cache"] = cached
        return cached
    text = page.text if hasattr(page, "text") else page.get("text", "")
    return normalize_text_for_matching(text)


def _norm_blocks_text(page) -> str:
    """Normalize native page.blocks text once and cache on Page objects (covers table-excluded regions)."""
    if not hasattr(page, "blocks") or not page.blocks:
        return ""
    cached = page.__dict__.get("_norm_blocks_cache") if hasattr(page, "__dict__") else None
    if cached is None:
        cached = normalize_text_for_matching("\n".join(b.text for b in page.blocks if b.text))
        if hasattr(page, "__dict__"):
            page.__dict__["_norm_blocks_cache"] = cached
    return cached


def _exact_in(norm_needle: str, norm_haystack: str) -> bool:
    """True if norm_needle occurs in norm_haystack without splitting a numeric token."""
    if not norm_needle or not norm_haystack:
        return False
    check_left = norm_needle[0].isdigit()
    check_right = norm_needle[-1].isdigit()
    nlen = len(norm_needle)
    hlen = len(norm_haystack)
    start = 0
    while True:
        idx = norm_haystack.find(norm_needle, start)
        if idx < 0:
            return False
        ok_left = True
        if check_left and idx > 0:
            prev = norm_haystack[idx - 1]
            if prev.isdigit() or (prev == "," and idx >= 2 and norm_haystack[idx - 2].isdigit()):
                ok_left = False
        ok_right = True
        end = idx + nlen
        if check_right and end < hlen:
            nxt = norm_haystack[end]
            if nxt.isdigit() or (nxt == "," and end + 1 < hlen and norm_haystack[end + 1].isdigit()):
                ok_right = False
        if ok_left and ok_right:
            return True
        start = idx + 1


def _neg_set(words: list[str]) -> set[str]:
    return {w.strip(".,;:!?()[]{}\"'") for w in words} & _NEG_WORDS


def _norm_page_words(page, norm_text: str) -> list[str]:
    """Tokenize normalized page text once and cache on Page objects."""
    if hasattr(page, "__dict__") and hasattr(page, "text"):
        cached = page.__dict__.get("_norm_words_cache")
        if cached is None:
            cached = norm_text.split()
            page.__dict__["_norm_words_cache"] = cached
        return cached
    return norm_text.split()


def _norm_page_word_set(page, h_words: list[str] | None) -> frozenset[str] | None:
    """Cache normalized page token set on Page objects for fast overlap pre-checks."""
    if h_words is None or not (hasattr(page, "__dict__") and hasattr(page, "text")):
        return None
    cached = page.__dict__.get("_norm_word_set_cache")
    if cached is None:
        cached = frozenset(h_words)
        page.__dict__["_norm_word_set_cache"] = cached
    return cached


def _fuzzy_norm_exists(
    norm_needle: str,
    norm_haystack: str,
    threshold: float = 0.85,
    *,
    h_words: list[str] | None = None,
    h_word_set: frozenset[str] | None = None,
) -> bool:
    """Bounded-window word overlap on already-normalized strings."""
    if not norm_needle or not norm_haystack:
        return False
    if _exact_in(norm_needle, norm_haystack):
        return True
    n_words = norm_needle.split()
    if len(n_words) < 3:
        return False
    n_set = set(n_words)
    n_len = len(n_set)
    if h_word_set is not None:
        if sum(1 for w in n_set if w in h_word_set) / n_len < threshold:
            return False
    if h_words is None:
        h_words = norm_haystack.split()
    hit_pos = [i for i, w in enumerate(h_words) if w in n_set]
    if not hit_pos:
        return False
    needle_nums = Counter(_NUM_TOK.findall(norm_needle))
    needle_negs = _neg_set(n_words)
    max_span = math.ceil(len(n_words) * 1.35) + 2
    counts: dict[str, int] = {}
    right = 0
    h_hits = len(hit_pos)
    for left in range(h_hits):
        start_idx = hit_pos[left]
        limit = start_idx + max_span
        while right < h_hits and hit_pos[right] < limit:
            tok = h_words[hit_pos[right]]
            counts[tok] = counts.get(tok, 0) + 1
            right += 1
        if len(counts) / n_len >= threshold:
            end_idx = hit_pos[right - 1]
            tight = h_words[start_idx:end_idx + 1]
            nums_ok = True
            if needle_nums:
                tight_nums = Counter(_NUM_TOK.findall(" ".join(tight)))
                nums_ok = all(tight_nums[num] >= cnt for num, cnt in needle_nums.items())
            if nums_ok and _neg_set(tight) == needle_negs:
                return True
        drop_tok = h_words[start_idx]
        nxt = counts[drop_tok] - 1
        if nxt:
            counts[drop_tok] = nxt
        else:
            del counts[drop_tok]
    return False


def fuzzy_text_exists(needle: str, haystack: str, threshold: float = 0.85) -> bool:
    """True if needle is in haystack: exact normalized match or bounded-window word overlap >= threshold."""
    if not needle or not haystack:
        return False
    return _fuzzy_norm_exists(
        normalize_text_for_matching(needle),
        normalize_text_for_matching(haystack),
        threshold,
    )


def normalize_ocr_homoglyphs(text: str) -> str:
    """Fold confined alphabetic-word OCR homoglyphs (0->o, 1/i/l->l, 5->s).

    Preserves exact string length for slice-aligned checks and never touches
    numbers, currency amounts, ordinals, or short alphanumeric codes.
    """
    if not text:
        return ""
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"\S+", text):
        if m.start() > pos:
            out.append(text[pos:m.start()])
        tok = m.group(0)
        core = tok.strip(".,;:!?()[]{}\"'")
        lead = len(tok) - len(tok.lstrip(".,;:!?()[]{}\"'"))
        trail = len(tok) - len(tok.rstrip(".,;:!?()[]{}\"'"))
        core_low = core.lower()
        letters = sum(1 for c in core_low if "a" <= c <= "z")
        if (
            letters >= 2
            and not any(c in core_low for c in "$€£%/")
            and not _OCR_SKIP_TOK.match(core_low)
        ):
            folded_core = core_low.translate(_OCR_HOMO_TRANS)
            tok_out = tok[:lead] + folded_core + (tok[len(tok) - trail:] if trail else "")
            out.append(tok_out)
        else:
            out.append(tok)
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return "".join(out)


def _ocr_exact_in(raw_norm_needle: str, raw_norm_haystack: str) -> bool:
    """Homoglyph-tolerant exact match enforcing original numeric and negation lock."""
    if not raw_norm_needle or not raw_norm_haystack:
        return False
    folded_n = normalize_ocr_homoglyphs(raw_norm_needle)
    folded_h = normalize_ocr_homoglyphs(raw_norm_haystack)
    if not folded_n or not folded_h or len(folded_n) != len(raw_norm_needle) or len(folded_h) != len(raw_norm_haystack):
        return _exact_in(raw_norm_needle, raw_norm_haystack)
    needle_nums = Counter(_NUM_TOK.findall(raw_norm_needle))
    needle_negs = _neg_set(folded_n.split())
    nlen = len(folded_n)
    hlen = len(folded_h)
    check_left = raw_norm_needle[0].isdigit()
    check_right = raw_norm_needle[-1].isdigit()
    start = 0
    while True:
        idx = folded_h.find(folded_n, start)
        if idx < 0:
            return False
        ok_left = True
        if check_left and idx > 0:
            prev = raw_norm_haystack[idx - 1]
            if prev.isdigit() or (prev == "," and idx >= 2 and raw_norm_haystack[idx - 2].isdigit()):
                ok_left = False
        ok_right = True
        end = idx + nlen
        if check_right and end < hlen:
            nxt = raw_norm_haystack[end]
            if nxt.isdigit() or (nxt == "," and end + 1 < hlen and raw_norm_haystack[end + 1].isdigit()):
                ok_right = False
        if ok_left and ok_right:
            orig_slice = raw_norm_haystack[idx:end]
            folded_slice = folded_h[idx:end]
            nums_ok = True
            if needle_nums:
                nums_ok = Counter(_NUM_TOK.findall(orig_slice)) == needle_nums
                if nums_ok:
                    nums_ok = all(_exact_in(num, orig_slice) for num in needle_nums)
            if nums_ok and _neg_set(folded_slice.split()) == needle_negs:
                return True
        start = idx + 1


def _fuzzy_ocr_exists(raw_norm_needle: str, raw_norm_haystack: str, threshold: float = 0.85) -> bool:
    """Bounded-window OCR-tolerant word overlap with unfolded numeric & folded negation locks."""
    if not raw_norm_needle or not raw_norm_haystack:
        return False
    if _ocr_exact_in(raw_norm_needle, raw_norm_haystack):
        return True
    folded_n = normalize_ocr_homoglyphs(raw_norm_needle)
    folded_h = normalize_ocr_homoglyphs(raw_norm_haystack)
    n_words = folded_n.split()
    if len(n_words) < 3:
        return False
    h_folded_words = folded_h.split()
    h_orig_words = raw_norm_haystack.split()
    if len(h_folded_words) != len(h_orig_words):
        return False
    n_set = set(n_words)
    hit_pos = [i for i, w in enumerate(h_folded_words) if w in n_set]
    if not hit_pos:
        return False
    needle_nums = Counter(_NUM_TOK.findall(raw_norm_needle))
    needle_negs = _neg_set(n_words)
    max_span = math.ceil(len(n_words) * 1.35) + 2
    counts: dict[str, int] = {}
    right = 0
    n_len = len(n_set)
    h_hits = len(hit_pos)
    for left in range(h_hits):
        start_idx = hit_pos[left]
        limit = start_idx + max_span
        while right < h_hits and hit_pos[right] < limit:
            tok = h_folded_words[hit_pos[right]]
            counts[tok] = counts.get(tok, 0) + 1
            right += 1
        if len(counts) / n_len >= threshold:
            end_idx = hit_pos[right - 1]
            tight_folded = h_folded_words[start_idx:end_idx + 1]
            tight_orig = h_orig_words[start_idx:end_idx + 1]
            nums_ok = True
            if needle_nums:
                tight_str = " ".join(tight_orig)
                tight_nums = Counter(_NUM_TOK.findall(tight_str))
                nums_ok = all(
                    tight_nums[num] >= cnt and _exact_in(num, tight_str)
                    for num, cnt in needle_nums.items()
                )
            if nums_ok and _neg_set(tight_folded) == needle_negs:
                return True
        drop_tok = h_folded_words[start_idx]
        nxt = counts[drop_tok] - 1
        if nxt:
            counts[drop_tok] = nxt
        else:
            del counts[drop_tok]
    return False


def _context_score(context: str, norm_text: str, threshold: float, *, exact: bool) -> tuple[int, int, float]:
    """Rank matching pages by full-context match, matching line count, and token overlap."""
    norm_ctx = normalize_text_for_matching(context)
    full_hit = 1 if (
        _exact_in(norm_ctx, norm_text) if exact else _fuzzy_norm_exists(norm_ctx, norm_text, threshold)
    ) else 0
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    line_hits = sum(
        1 for ln in lines
        if (_exact_in(normalize_text_for_matching(ln), norm_text)
            if exact else _fuzzy_norm_exists(normalize_text_for_matching(ln), norm_text, threshold))
    )
    ctx_words = set(norm_ctx.split())
    overlap = len(ctx_words & set(norm_text.split())) / max(len(ctx_words), 1)
    return (full_hit, line_hits, overlap)


def locate(needle: str, pages: list, threshold: float = 0.85, *, exact: bool = False,
           context: str | None = None, ocr_tolerant: bool = False) -> dict | None:
    """Find which page a verbatim quote lives on. Returns {page_number, snippet} or None.

    exact=True requires the normalized quote to appear verbatim (for model
    output: a paraphrase that shares 85% of words must NOT count as cited).
    The default fuzzy overlap stays for keyless spans (PDF/OCR quirks are real).
    When `context` is supplied and multiple pages match `needle`, prefer the
    page whose text best matches `context`.
    ocr_tolerant=True permits confined alphabetic homoglyph folding ONLY on pages
    where `page.ocr == True`; born-digital pages remain strictly locked.
    """
    if not needle:
        return None
    normed = normalize_text_for_matching(needle)
    if not normed:
        return None
    matches: list[tuple[object, str]] = []
    snippet = " ".join(needle.split())
    for page in pages:
        number = page.number if hasattr(page, "number") else page.get("number")
        norm_text = _norm_page_text(page)
        if exact:
            if _exact_in(normed, norm_text):
                if not context:
                    return {"page_number": number, "snippet": snippet}
                matches.append((number, norm_text))
                continue
        else:
            h_words = _norm_page_words(page, norm_text) if (hasattr(page, "__dict__") and hasattr(page, "text")) else None
            h_word_set = _norm_page_word_set(page, h_words)
            if _fuzzy_norm_exists(normed, norm_text, threshold, h_words=h_words, h_word_set=h_word_set):
                if not context:
                    return {"page_number": number, "snippet": snippet}
                matches.append((number, norm_text))
                continue
        blk_text = _norm_blocks_text(page)
        if blk_text and _exact_in(normed, blk_text):
            if not context:
                return {"page_number": number, "snippet": snippet}
            matches.append((number, blk_text))
            continue
        is_ocr_page = bool(page.get("ocr", False) if isinstance(page, dict) else getattr(page, "ocr", False))
        if ocr_tolerant and is_ocr_page:
            ocr_hit = _ocr_exact_in(normed, norm_text) if exact else _fuzzy_ocr_exists(normed, norm_text, threshold)
            if not ocr_hit and blk_text:
                ocr_hit = _ocr_exact_in(normed, blk_text) if exact else _fuzzy_ocr_exists(normed, blk_text, threshold)
            if ocr_hit:
                if not context:
                    return {"page_number": number, "snippet": snippet}
                matches.append((number, norm_text))
    if not matches:
        return None
    best_number = matches[0][0]
    if len(matches) > 1 and context:
        best_score = _context_score(context, matches[0][1], threshold, exact=exact)
        for number, norm_text in matches[1:]:
            sc = _context_score(context, norm_text, threshold, exact=exact)
            if sc > best_score:
                best_score = sc
                best_number = number
    return {"page_number": best_number, "snippet": snippet}
