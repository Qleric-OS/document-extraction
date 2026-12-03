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


def _fuzzy_norm_exists(norm_needle: str, norm_haystack: str, threshold: float = 0.85) -> bool:
    """Bounded-window word overlap on already-normalized strings."""
    if not norm_needle or not norm_haystack:
        return False
    if _exact_in(norm_needle, norm_haystack):
        return True
    n_words = norm_needle.split()
    if len(n_words) < 3:
        return False
    h_words = norm_haystack.split()
    n_set = set(n_words)
    hit_pos = [i for i, w in enumerate(h_words) if w in n_set]
    if not hit_pos:
        return False
    needle_nums = Counter(_NUM_TOK.findall(norm_needle))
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
           context: str | None = None) -> dict | None:
    """Find which page a verbatim quote lives on. Returns {page_number, snippet} or None.

    exact=True requires the normalized quote to appear verbatim (for model
    output: a paraphrase that shares 85% of words must NOT count as cited).
    The default fuzzy overlap stays for keyless spans (PDF/OCR quirks are real).
    When `context` is supplied and multiple pages match `needle`, prefer the
    page whose text best matches `context`.
    """
    if not needle:
        return None
    normed = normalize_text_for_matching(needle)
    if not normed:
        return None
    matches: list[tuple[object, str]] = []
    for page in pages:
        number = page.number if hasattr(page, "number") else page.get("number")
        norm_text = _norm_page_text(page)
        if exact:
            if _exact_in(normed, norm_text):
                matches.append((number, norm_text))
                continue
        elif _fuzzy_norm_exists(normed, norm_text, threshold):
            matches.append((number, norm_text))
            continue
        blk_text = _norm_blocks_text(page)
        if blk_text and _exact_in(normed, blk_text):
            matches.append((number, blk_text))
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
    return {"page_number": best_number, "snippet": " ".join(needle.split())}
