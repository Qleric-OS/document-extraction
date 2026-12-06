"""Deterministic, domain-free structural and lexical schema induction.

Infers value shapes, canonical matchers, retrieval keywords, compact context
budgets, 2D key-value specs, table specs, and anchored local-span specs purely
from grounded seed traces and document layout geometry. Zero domain vocabularies.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
import re
from typing import Any

from .. import local
from ..ingest.types import Document, Page, TextBlock
from ..layout.kv import (
    _COLON_LABEL_RE,
    _GENERIC_SUBLABELS,
    _INLINE_SEP_RE,
    _clean_label,
    find_kv,
)
from ..retrieval.context import _targeted_context
from .traces import SeedTrace

_STOPWORDS = frozenset({
    "a", "all", "among", "an", "and", "any", "are", "as", "at", "be", "been",
    "between", "both", "by", "day", "each", "for", "from", "has", "have", "in",
    "into", "is", "it", "its", "may", "no", "not", "of", "on", "or", "other",
    "page", "per", "shall", "such", "than", "that", "the", "their", "them",
    "there", "these", "this", "those", "to", "under", "upon", "was", "were",
    "will", "with", "within", "without",
})

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty-one": 21, "twenty one": 21, "twenty-two": 22, "twenty two": 22,
    "twenty-three": 23, "twenty three": 23, "twenty-four": 24, "twenty four": 24,
    "twenty-five": 25, "twenty five": 25, "thirty": 30, "thirty-six": 36,
    "thirty six": 36, "forty-eight": 48, "sixty": 60, "ninety": 90,
}

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_NUMERIC_DATE_SPAN = r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
_GENERAL_DATE_RE = (
    rf"(?i)\b({_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTHS}\.?,?\s+\d{{4}}|"
    rf"\d{{4}}-\d{{2}}-\d{{2}}|"
    rf"\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}})\b"
)
_DURATION_NORM_RE = (
    r"(?i)\b((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|fifteen|eighteen|twenty(?:[- ](?:one|two|three|four|five|six))?|"
    r"thirty(?:[- ](?:six))?|forty[- ]eight|sixty|ninety)"
    r"\s*(?:\(\d+\)\s*)?(?:years?|months?|days?|weeks?))\b"
)

_MONEY_VAL_RE = re.compile(r"^\$?\s*[\d,]+\.\d{2}$")
_NUM_DATE_RE = re.compile(_NUMERIC_DATE_SPAN)
_DURATION_VAL_RE = re.compile(
    r"(?i)^(?:\d+|" + "|".join(re.escape(k) for k in sorted(_NUM_WORDS, key=len, reverse=True))
    + r")(?:\s*\(\d+\))?\s+(years?|months?|days?|weeks?)\.?$"
)
_ID_VAL_RE = re.compile(r"^[A-Z0-9][A-Z0-9/_-]{1,28}$")
_ONLY_PUNCT_NUM_RE = re.compile(r"^[\W\d_]+$")
_TITLE_ENTITY_RE = re.compile(r"^[A-Z][A-Za-z.-]+(?:\s+(?:of\s+)?[A-Z][A-Za-z.-]+){0,3}$")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _parse_date_tuple(s: str) -> tuple[int, int, int] | None:
    t = re.sub(r"\s+", " ", (s or "").strip()).rstrip(".")
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$", t)
    if m:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000 if yr < 70 else 1900
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return (yr, mo, dy)
        return None
    t_ord = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", t, flags=re.I)
    t_ord = re.sub(r"(?i)\bday\s+of\s+", "", t_ord)
    t_ord = re.sub(r"(?i)\b([A-Za-z]{3})\.", r"\1", t_ord)
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y", "%d %B %Y", "%d %B, %Y", "%d %b %Y", "%d %b, %Y"):
        try:
            dt = datetime.strptime(t_ord, fmt)
            return (dt.year, dt.month, dt.day)
        except ValueError:
            pass
    return None


def _parse_money(s: str) -> float | None:
    cleaned = re.sub(r"[^0-9.\-]", "", s or "")
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def _parse_duration_tuple(s: str) -> tuple[int, str] | None:
    t = _norm_ws(s).rstrip(".")
    t = re.sub(r"\(\s*\d+\s*\)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    m = re.match(r"^(.+?)\s+(year|month|day|week)s?$", t)
    if not m:
        return None
    qty_raw, unit = m.group(1).strip(), m.group(2)
    if qty_raw.isdigit():
        return (int(qty_raw), unit)
    if qty_raw in _NUM_WORDS:
        return (_NUM_WORDS[qty_raw], unit)
    return None


def infer_shape(
    values: list[str],
    raw_contexts: list[str] | None = None,
    verbatims: list[tuple[str, str]] | None = None,
) -> tuple[str, str | None]:
    """Classify canonical value shape and emit a capture-group normalize regex."""
    vals = [v.strip() for v in values if v and v.strip()]
    if not vals:
        return ("open_text", None)
    n = len(vals)

    if sum(1 for v in vals if _MONEY_VAL_RE.match(v)) / n >= 0.75:
        return ("money", r"(\$?\s*[\d,]+\.\d{2})\b")

    if sum(1 for v in vals if _parse_date_tuple(v) is not None) / n >= 0.75:
        if raw_contexts:
            range_first = range_last = range_tot = 0
            for val, ctx in zip(vals, raw_contexts):
                dates = _NUM_DATE_RE.findall(ctx or "")
                vd = _parse_date_tuple(val)
                if len(dates) >= 2 and vd is not None:
                    range_tot += 1
                    if _parse_date_tuple(dates[0]) == vd:
                        range_first += 1
                    elif _parse_date_tuple(dates[-1]) == vd:
                        range_last += 1
            if range_tot >= 2 and range_first / range_tot >= 0.6:
                return ("date", rf"^\s*({_NUMERIC_DATE_SPAN})")
            if range_tot >= 2 and range_last / range_tot >= 0.6:
                return ("date", rf"(?:-\s*|to\s+)({_NUMERIC_DATE_SPAN})\s*$")
        if sum(1 for v in vals if _NUM_DATE_RE.fullmatch(v)) / n >= 0.75:
            return ("date", rf"\b({_NUMERIC_DATE_SPAN})\b")
        return ("date", _GENERAL_DATE_RE)

    if sum(1 for v in vals if _parse_duration_tuple(v) is not None) / n >= 0.70:
        return ("duration", _DURATION_NORM_RE)

    if sum(1 for v in vals if _ID_VAL_RE.match(v) and any(c.isdigit() for c in v)) / n >= 0.75:
        return ("id_code", r"^\s*([A-Z0-9-]*\d[A-Za-z0-9-]*)")

    # Lexical prefix-framed proper entities inferred strictly from trace contexts
    if verbatims:
        prefix_counts: Counter[str] = Counter()
        entity_hits = 0
        for val, verb in verbatims:
            if not val or not verb or len(val) > 36 or not _TITLE_ENTITY_RE.match(val.strip()):
                continue
            m = re.search(rf"(?i)\b([a-z]+(?:\s+[a-z]+){{0,2}})\s+(?:the\s+)?{re.escape(val.strip())}\b", verb)
            if not m:
                continue
            entity_hits += 1
            words = m.group(1).lower().split()
            if len(words) >= 2:
                pair = words[-2:]
                if not all(w in _STOPWORDS for w in pair):
                    prefix_counts[" ".join(pair)] += 1
        good_prefixes = [p for p, c in prefix_counts.most_common() if c >= 2]
        if not good_prefixes and entity_hits >= 2:
            good_prefixes = [p for p, c in prefix_counts.most_common(2) if c >= 1]
        if good_prefixes and entity_hits >= max(2, int(0.4 * n)):
            pat = "|".join(re.escape(p) for p in sorted(good_prefixes, key=len, reverse=True))
            return (
                "prefix_entity",
                rf"(?i)\b(?:{pat})\s+(?:the\s+)?((?-i:[A-Z][A-Za-z.-]+(?:\s+(?:of\s+)?[A-Z][A-Za-z.-]+){{0,2}}))",
            )

    return ("open_text", None)


def values_match(pred: str | None, gold: str | None, shape: str = "open_text") -> bool:
    """Canonical shape-aware comparison used during leave-one-out pruning."""
    if pred is None or gold is None:
        return False
    p_s, g_s = str(pred).strip(), str(gold).strip()
    if not p_s or not g_s:
        return False
    if _norm_ws(p_s) == _norm_ws(g_s):
        return True
    if shape == "date":
        pd, gd = _parse_date_tuple(p_s), _parse_date_tuple(g_s)
        if pd and gd:
            return pd == gd
    elif shape == "money":
        pm, gm = _parse_money(p_s), _parse_money(g_s)
        if pm is not None and gm is not None:
            return abs(pm - gm) <= 0.01
    elif shape == "duration":
        pt, gt = _parse_duration_tuple(p_s), _parse_duration_tuple(g_s)
        if pt and gt:
            return pt == gt
    elif shape == "id_code":
        pa = re.sub(r"[^a-z0-9]", "", p_s.lower())
        ga = re.sub(r"[^a-z0-9]", "", g_s.lower())
        return bool(pa and pa == ga)
    p_clean = re.sub(r"\s*\(\d+\)\s*$", "", p_s).strip()
    g_clean = re.sub(r"\s*\(\d+\)\s*$", "", g_s).strip()
    if _norm_ws(p_clean) == _norm_ws(g_clean):
        return True
    ptok = [t for t in re.split(r"[^a-z0-9]+", p_clean.lower()) if t]
    gtok = [t for t in re.split(r"[^a-z0-9]+", g_clean.lower()) if t]
    if ptok and gtok:
        if ptok == gtok:
            return True
        pset, gset = set(ptok), set(gtok)
        inter = len(pset & gset)
        union = len(pset | gset)
        if union and inter / union >= 0.75:
            return True
    return False


def _mask_value(text: str, value: str | None) -> str:
    if not text or not value or not value.strip():
        return text
    v = value.strip()
    return re.sub(re.escape(v), " | ", text, flags=re.IGNORECASE)


def _ngram_phrases(text: str, min_n: int = 1, max_n: int = 3) -> set[str]:
    tokens = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'-]{1,}", text or "")]
    out: set[str] = set()
    for n in range(min_n, max_n + 1):
        for i in range(len(tokens) - n + 1):
            gram = tokens[i:i + n]
            if all(w in _STOPWORDS for w in gram):
                continue
            if n == 1 and (len(gram[0]) < 4 or gram[0] in _STOPWORDS):
                continue
            if gram[0] in _STOPWORDS or gram[-1] in _STOPWORDS:
                continue
            out.add(" ".join(gram))
    return out


def _trace_window(doc: Document, trace: SeedTrace, radius: int = 100) -> str:
    body = doc.body_text
    for probe in (trace.verbatim.splitlines()[0].strip(), trace.value):
        if not probe:
            continue
        pos = body.lower().find(probe.lower())
        if pos != -1:
            lo = max(0, pos - radius)
            hi = min(len(body), pos + len(probe) + radius)
            return body[lo:hi]
    return trace.verbatim


def induce_retrieve(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
) -> tuple[list[str], int]:
    """Mine high-lift context retrieval phrases and compact character budget."""
    hint = field_meta.get("hint", "")
    fname = field_meta["name"]
    pos_pairs = [(docs[i], t) for i, t in enumerate(traces) if t is not None]
    hint_words = [
        w.lower() for w in re.findall(r"[A-Za-z]{4,}", hint)
        if w.lower() not in _STOPWORDS
    ]
    if not pos_pairs:
        return (list(dict.fromkeys(hint_words))[:8] or [fname], 3600)

    pos_windows = [_mask_value(_trace_window(d, t, radius=100), t.value) for d, t in pos_pairs]
    pos_df: Counter[str] = Counter()
    for w in pos_windows:
        for ph in _ngram_phrases(w, 1, 3):
            pos_df[ph] += 1

    bg_spans = [s for d in docs for s in local.candidates(d.body_text)]
    total_bg = max(len(bg_spans), 1)
    bg_df: Counter[str] = Counter()
    cands = [ph for ph, c in pos_df.most_common(80) if c >= (2 if len(pos_pairs) >= 3 else 1)]
    if not cands:
        cands = [ph for ph, _ in pos_df.most_common(30)]
    for s in bg_spans:
        low = s.lower()
        for ph in cands:
            if ph in low:
                bg_df[ph] += 1

    scored: list[tuple[float, str]] = []
    for ph in cands:
        df = pos_df[ph]
        idf = math.log((total_bg + 1.0) / (bg_df[ph] + 1.0))
        words = ph.split()
        multi_bonus = 1.15 if len(words) >= 2 else 1.0
        scored.append((df * max(idf, 0.25) * multi_bonus, ph))
    scored.sort(reverse=True)

    keys: list[str] = []
    for _, ph in scored:
        if any(ph in existing and ph != existing for existing in keys):
            continue
        keys.append(ph)
        if len(keys) >= 7:
            break
    for hw in hint_words:
        if len(keys) >= 8:
            break
        if hw not in keys and not any(hw in k for k in keys):
            keys.append(hw)
    if not keys:
        keys = [fname]

    # Pick smallest retrieval budget that retains >= 90% of seed proofs
    chosen_budget = 6000
    for b in (900, 1400, 2000, 2800, 3600, 4800, 6000):
        covered = 0
        for d, t in pos_pairs:
            ctx, _ = _targeted_context(d, [{"name": fname, "retrieve": keys}], budget=b, radius=300)
            ctx_ws = _norm_ws(ctx)
            probe = _norm_ws(t.verbatim.splitlines()[0])
            val_ws = _norm_ws(t.value)
            if (probe and probe in ctx_ws) or (val_ws and val_ws in ctx_ws):
                covered += 1
        if covered >= max(1, math.ceil(0.9 * len(pos_pairs))):
            chosen_budget = b
            break
    return keys, chosen_budget


def _bbox_iou(a: list[float] | tuple[float, ...], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / (area_a + area_b - inter)


_ALPHA_LABEL_STUB_RE = re.compile(r"^[a-z]{2,12}(?:\s+[a-z]{2,12})?$")
_ZIP5_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_STREET_START_RE = re.compile(r"^\d+\s+[A-Za-z]")
_ALNUM_CODE_RE = re.compile(r"^[A-Z0-9-]{6,}$")


def _locate_trace_blocks(doc: Document, trace: SeedTrace) -> list[tuple[Page, int, TextBlock]]:
    pages = []
    if 1 <= trace.page_number <= len(doc.pages):
        pages.append(doc.pages[trace.page_number - 1])
    pages.extend(p for p in doc.pages if p.number != trace.page_number)

    v_line = _norm_ws(trace.verbatim.splitlines()[0])
    v_val = _norm_ws(trace.value.splitlines()[0])
    v_full = _norm_ws(trace.value)
    scored: list[tuple[float, float, float, Page, int, TextBlock]] = []
    for p in pages:
        if not p.blocks:
            continue
        for idx, b in enumerate(p.blocks):
            bt = _norm_ws(b.text)
            if not bt:
                continue
            sc = 0.0
            if trace.bbox:
                iou = max(_bbox_iou(bb, b.bbox) for bb in trace.bbox if len(bb) == 4)
                sc += iou * 100.0
            if v_line and bt == v_line:
                sc += 60.0
            elif v_val and bt == v_val:
                sc += 55.0
            elif v_line and v_line in bt:
                sc += 40.0
            elif v_val and v_val in bt:
                sc += 35.0
            elif v_full and len(bt) >= 4 and bt in v_full:
                sc += 20.0
                if v_full.startswith(bt):
                    sc += 25.0
            if sc > 15.0:
                scored.append((sc, -b.bbox[1], -b.bbox[0], p, idx, b))
    if not scored:
        return []
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best_sc = scored[0][0]
    out = [(p, idx, b) for sc, _, _, p, idx, b in scored[:2] if sc >= best_sc * 0.85]
    return out or [(scored[0][3], scored[0][4], scored[0][5])]


def _locate_trace_block(doc: Document, trace: SeedTrace) -> tuple[Page, int, TextBlock] | None:
    locs = _locate_trace_blocks(doc, trace)
    return locs[0] if locs else None


def _valid_label_text(raw: str, trace: SeedTrace | None = None, *, is_neighbor: bool = False) -> str | None:
    t = re.sub(r"\s+", " ", (raw or "").strip())
    if not t or len(t) > 42:
        return None
    if is_neighbor:
        m_sep = _INLINE_SEP_RE.search(t)
        if m_sep and t[:m_sep.start()].strip() and t[m_sep.end():].strip():
            return None
    if _ZIP5_RE.search(t) or _TIME_RE.search(t) or _STREET_START_RE.match(t):
        return None
    cleaned = _clean_label(t)
    if not cleaned or len(cleaned.split()) > 5:
        return None
    if _ONLY_PUNCT_NUM_RE.match(cleaned):
        return None
    if _parse_date_tuple(cleaned) is not None or _MONEY_VAL_RE.match(cleaned):
        return None
    if _ALNUM_CODE_RE.match(t.rstrip(":=").strip()) and any(c.isdigit() for c in t):
        return None
    if trace is not None and cleaned == _norm_ws(trace.value):
        return None
    label = re.sub(r"\s*[:=]\s*$", "", t).strip()
    return label if len(label) >= 2 else None


def _extract_kv_label_hits(
    doc: Document,
    tr: SeedTrace,
    *,
    hit_cache: dict[tuple[int, SeedTrace], tuple[list[tuple[str, str]], list[str]]] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Collect candidate (label_text, direction) pairs and block texts for one seed trace."""
    cache_key = (id(doc), tr.doc_idx, tr.field_name)
    if hit_cache is not None and cache_key in hit_cache:
        return hit_cache[cache_key]
    locs = _locate_trace_blocks(doc, tr)
    if not locs:
        res_empty: tuple[list[tuple[str, str]], list[str]] = ([], [tr.verbatim])
        if hit_cache is not None:
            hit_cache[cache_key] = res_empty
        return res_empty
    hits: list[tuple[str, str]] = []
    block_texts: list[str] = []
    for page, b_idx, blk in locs:
        block_texts.append(blk.text)
        blocks = page.blocks
        page_w = max(b.bbox[2] for b in blocks)
        page_h = max(b.bbox[3] for b in blocks)
        scale = max(1.0, min(page_w / 612.0, page_h / 792.0) if page_w > 900 else 1.0)

        # 1. Inline label prefix
        m_sep = _INLINE_SEP_RE.search(blk.text.strip())
        if m_sep:
            cand = _valid_label_text(blk.text[:m_sep.start()], tr, is_neighbor=False)
            if cand and _norm_ws(blk.text[m_sep.end():]):
                hits.append((cand, "inline"))

        # 2. Left-of ("right" extraction direction)
        lbl_h = max(blk.bbox[3] - blk.bbox[1], 1.0)
        left_cands: list[tuple[float, int, TextBlock]] = []
        for idx, b in enumerate(blocks):
            if idx == b_idx:
                continue
            dx = blk.bbox[0] - b.bbox[2]
            if dx < -2.0 * scale or dx > 260.0 * scale:
                continue
            b_h = max(b.bbox[3] - b.bbox[1], 1.0)
            v_ov = min(b.bbox[3], blk.bbox[3]) - max(b.bbox[1], blk.bbox[1])
            if abs(b.bbox[1] - blk.bbox[1]) > 8.0 * scale and v_ov < 0.4 * min(lbl_h, b_h):
                continue
            left_cands.append((max(0.0, dx), idx, b))
        left_cands.sort(key=lambda it: it[0])
        for pos_i, (_, _, lb) in enumerate(left_cands[:2]):
            if pos_i == 1 and _clean_label(left_cands[0][2].text) not in _GENERIC_SUBLABELS:
                break
            if pos_i == 0 and _clean_label(lb.text) in _GENERIC_SUBLABELS and len(left_cands) > 1:
                continue
            cand = _valid_label_text(lb.text, tr, is_neighbor=True)
            if cand:
                hits.append((cand, "right"))
                break

        # 3. Directly above ("below" extraction direction)
        above_cands: list[tuple[float, int, TextBlock]] = []
        for idx, b in enumerate(blocks):
            if idx == b_idx:
                continue
            dy = blk.bbox[1] - b.bbox[3]
            if dy < -2.0 * scale or dy > 44.0 * scale:
                continue
            dx = abs(blk.bbox[0] - b.bbox[0])
            h_ov = min(b.bbox[2], blk.bbox[2]) - max(b.bbox[0], blk.bbox[0])
            if dx > 24.0 * scale and h_ov <= 0:
                continue
            above_cands.append((max(0.0, dy) + (0.0 if dx <= 24.0 * scale else 12.0 * scale), idx, b))
        above_cands.sort(key=lambda it: it[0])
        if above_cands:
            _, _, ab = above_cands[0]
            cand = _valid_label_text(ab.text, tr, is_neighbor=True)
            if cand and not _COLON_LABEL_RE.match(blk.text):
                hits.append((cand, "below"))
    res_pair = (hits, block_texts)
    if hit_cache is not None:
        hit_cache[cache_key] = res_pair
    return res_pair


def collect_schema_kv_labels(
    docs: list[Document],
    traces_by_field: dict[str, list[SeedTrace | None]],
    schema: list[dict[str, str]],
    *,
    hit_cache: dict[tuple[int, SeedTrace], tuple[list[tuple[str, str]], list[str]]] | None = None,
) -> set[str]:
    """Collect recurring KV label anchors across sibling fields in a training fold."""
    sibs: set[str] = set()
    for item in schema:
        name = item["name"].strip()
        ftr = traces_by_field.get(name) or []
        counts: Counter[str] = Counter()
        for doc, tr in zip(docs, ftr):
            if tr is None:
                continue
            hits, _ = _extract_kv_label_hits(doc, tr, hit_cache=hit_cache)
            seen_in_doc: set[str] = set()
            for lbl, _ in hits:
                cl = _clean_label(lbl)
                if cl and cl not in seen_in_doc:
                    seen_in_doc.add(cl)
                    counts[cl] += 1
        sibs.update(cl for cl, c in counts.items() if c >= 2)
    return sibs


def induce_kv_candidates(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
    *,
    sibling_anchors: set[str] | None = None,
    hit_cache: dict[tuple[int, SeedTrace], tuple[list[tuple[str, str]], list[str]]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Induce candidate 2D KV specs from grounded seed traces and TextBlocks."""
    if not any(p.blocks for d in docs for p in d.pages):
        return [], "open_text"

    pos_pairs = [(i, docs[i], traces[i]) for i in range(len(traces)) if traces[i] is not None]
    if not pos_pairs:
        return [], "open_text"

    label_counts: Counter[str] = Counter()
    label_orig: dict[str, str] = {}
    dir_counts: Counter[str] = Counter()
    raw_block_texts: list[str] = []
    pos_values: list[str] = []
    verbatims: list[tuple[str, str]] = []
    multiline_hits = 0

    for _, doc, tr in pos_pairs:
        pos_values.append(tr.value)
        verbatims.append((tr.value, tr.verbatim))
        if "\n" in tr.value or "\n" in tr.verbatim:
            multiline_hits += 1
        hits, btexts = _extract_kv_label_hits(doc, tr, hit_cache=hit_cache)
        raw_block_texts.extend(btexts)
        seen_lbls: set[str] = set()
        for cand, d_name in hits:
            k = cand.lower()
            dir_counts[d_name] += 1
            if k not in seen_lbls:
                seen_lbls.add(k)
                label_counts[k] += 1
                label_orig.setdefault(k, cand)

    if not label_counts:
        return [], "open_text"

    shape, norm_re = infer_shape(pos_values, raw_contexts=raw_block_texts, verbatims=verbatims)
    multiline = multiline_hits >= max(2, int(0.4 * len(pos_pairs)))
    ordered_dirs = [d for d, _ in dir_counts.most_common()]
    for d in ("inline", "right", "below"):
        if d not in ordered_dirs:
            ordered_dirs.append(d)

    min_count = 2 if (len(pos_pairs) >= 4 and max(label_counts.values()) >= 2) else 1
    cand_keys = [k for k, c in label_counts.most_common(12) if c >= min_count]
    if not cand_keys:
        cand_keys = [k for k, _ in label_counts.most_common(6)]

    # Prune noisy anchors using per-anchor find_kv precision on the training seeds
    gold_by_doc = {i: traces[i].value if traces[i] is not None else None for i in range(len(docs))}
    min_tp = 2 if len(pos_pairs) >= 4 else 1

    def _eval_kv_probe(probe: dict[str, Any]) -> tuple[int, int, Counter[str]]:
        tp = fp = 0
        fps: Counter[str] = Counter()
        for d_idx, doc in enumerate(docs):
            kv = find_kv(doc, probe, sibling_anchors=sibling_anchors)
            pred = kv.get("value") if kv else None
            if pred is None:
                continue
            g = gold_by_doc[d_idx]
            if g is not None and values_match(str(pred), g, shape):
                tp += 1
            else:
                fp += 1
                low_p = _norm_ws(str(pred))
                if _ALPHA_LABEL_STUB_RE.fullmatch(low_p):
                    fps[low_p] += 1
        return tp, fp, fps

    good_anchors: list[str] = []
    fp_tokens: Counter[str] = Counter()
    for k in cand_keys:
        anchor = label_orig[k]
        probe: dict[str, Any] = {
            "name": field_meta["name"],
            "strategy": "kv",
            "anchors": [anchor],
            "directions": ordered_dirs,
        }
        if norm_re:
            probe["normalize"] = norm_re
        if multiline:
            probe["multiline"] = True
            probe["max_lines"] = 4
        tp, fp, fps = _eval_kv_probe(probe)
        fp_tokens.update(fps)
        if tp >= min_tp and tp / max(tp + fp, 1) >= 0.75:
            good_anchors.append(anchor)
        elif tp >= min_tp and fps:
            # Second pass: filter repeated short noise tokens before dropping anchor
            rej_toks = [re.escape(tok) for tok, _ in fps.most_common(4)]
            probe2 = {**probe, "reject": rf"^(?:{'|'.join(rej_toks)})$"}
            tp2, fp2, _ = _eval_kv_probe(probe2)
            if tp2 >= min_tp and tp2 / max(tp2 + fp2, 1) >= 0.75:
                good_anchors.append(anchor)

    if not good_anchors:
        good_anchors = [label_orig[k] for k in cand_keys[:4]]

    base: dict[str, Any] = {
        "name": field_meta["name"],
        "strategy": "kv",
        "anchors": good_anchors[:8],
        "directions": ordered_dirs,
    }
    if norm_re:
        base["normalize"] = norm_re
    if multiline:
        base["multiline"] = True
        base["max_lines"] = 4

    cands_out: list[dict[str, Any]] = [base]
    _, _, comb_fps = _eval_kv_probe(base)
    fp_tokens.update(comb_fps)
    top_fps = [re.escape(tok) for tok, cnt in fp_tokens.most_common(4) if cnt >= 2]
    if top_fps:
        cands_out.append({**base, "reject": rf"^(?:{'|'.join(top_fps)})$"})
    inline_first = ["inline", "right", "below"]
    if ordered_dirs != inline_first:
        alt = {**base, "directions": inline_first}
        cands_out.append(alt)
        if top_fps:
            cands_out.append({**alt, "reject": rf"^(?:{'|'.join(top_fps)})$"})
    tight_dirs = [d for d, _ in dir_counts.most_common(2)]
    if tight_dirs and len(tight_dirs) < 3:
        cands_out.append({**base, "directions": tight_dirs})
    return cands_out, shape


def induce_table_candidates(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
) -> tuple[list[dict[str, Any]], str]:
    """Induce TableSpec when seed traces consistently align with parsed table columns."""
    if not any(d.tables for d in docs):
        return [], "open_text"
    pos_pairs = [(i, docs[i], traces[i]) for i in range(len(traces)) if traces[i] is not None]
    if len(pos_pairs) < 2:
        return [], "open_text"

    pos_vals = [t.value for _, _, t in pos_pairs]
    shape, _ = infer_shape(pos_vals)
    col_hits: Counter[str] = Counter()
    sib_hits: Counter[str] = Counter()
    matched_docs = 0
    for _, doc, tr in pos_pairs:
        doc_matched = False
        for tbl in doc.tables:
            for r in tbl.rows:
                for c_idx, cell in enumerate(r):
                    if c_idx < len(tbl.headers) and values_match(cell, tr.value, shape):
                        hdr = tbl.headers[c_idx].strip()
                        if hdr:
                            col_hits[hdr.lower()] += 1
                            doc_matched = True
                            for sj, sh in enumerate(tbl.headers):
                                if sj != c_idx and sh.strip():
                                    sib_hits[sh.strip().lower()] += 1
        if doc_matched:
            matched_docs += 1

    if matched_docs < max(2, int(0.6 * len(pos_pairs))) or not col_hits:
        return [], shape
    cols = [h for h, _ in col_hits.most_common(4)]
    sibs = [h for h, _ in sib_hits.most_common(4) if h not in cols]
    if not sibs:
        return [], shape
    spec = {
        "name": field_meta["name"],
        "strategy": "table",
        "columns": {field_meta["name"]: cols, "_anchor": sibs},
    }
    return [spec], shape


def induce_local_candidates(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
) -> tuple[list[dict[str, Any]], str]:
    """Induce anchored LocalSpanSpec candidates when values share a canonical shape."""
    pos_pairs = [(i, docs[i], traces[i]) for i in range(len(traces)) if traces[i] is not None]
    if not pos_pairs:
        return [], "open_text"

    shape, norm_re = infer_shape(
        [t.value for _, _, t in pos_pairs],
        raw_contexts=[t.verbatim for _, _, t in pos_pairs],
        verbatims=[(t.value, t.verbatim) for _, _, t in pos_pairs],
    )
    if norm_re is None or shape == "open_text":
        return [], shape

    pos_spans = [_trace_window(d, t, radius=90) for _, d, t in pos_pairs]
    pos_df: Counter[str] = Counter()
    tight_df: Counter[str] = Counter()
    for (_, _, tr), win in zip(pos_pairs, pos_spans):
        masked_win = _mask_value(win, tr.value)
        for ph in _ngram_phrases(masked_win, 2, 3):
            pos_df[ph] += 1
        # Narrow masked lexical context strictly around value mention
        v_pos = win.lower().find(tr.value.lower())
        local_ctx = win[max(0, v_pos - 55):v_pos + len(tr.value) + 55] if v_pos != -1 else win
        for ph in _ngram_phrases(_mask_value(local_ctx, tr.value), 2, 3):
            tight_df[ph] += 1

    bg_spans = [s for d in docs for s in local.candidates(d.body_text)]
    total_bg = max(len(bg_spans), 1)
    all_cands = list({*pos_df.keys(), *tight_df.keys()})
    bg_df: Counter[str] = Counter()
    for s in bg_spans:
        low = s.lower()
        for ph in all_cands:
            if ph in low:
                bg_df[ph] += 1

    min_df = 2 if len(pos_pairs) >= 3 else 1
    ranked_cues = sorted(
        (
            (pos_df[ph] * math.log((total_bg + 1.0) / (bg_df[ph] + 1.0)), pos_df[ph], ph)
            for ph in pos_df
            if pos_df[ph] >= min_df
        ),
        reverse=True,
    )
    top_cues = [ph for _, _, ph in ranked_cues[:8]]
    if not top_cues:
        top_cues = [ph for ph, _ in pos_df.most_common(6)]

    ranked_tight = sorted(
        (
            (tight_df[ph] * math.log((total_bg + 1.0) / (bg_df[ph] + 1.0)), tight_df[ph], ph)
            for ph in tight_df
            if tight_df[ph] >= min_df
        ),
        reverse=True,
    )
    tight_cues = [ph for _, _, ph in ranked_tight[:6]]
    if not top_cues and not tight_cues:
        return [], shape

    fname = field_meta["name"]
    cands_out: list[dict[str, Any]] = []
    if top_cues:
        cands_out.append({
            "name": fname,
            "strategy": "local",
            "anchors": top_cues,
            "normalize": norm_re,
            "value_first": True,
            "tie_break": "anchor",
        })
        cands_out.append({
            "name": fname,
            "strategy": "local",
            "anchors": top_cues,
            "normalize": norm_re,
            "value_first": True,
            "tie_break": "doc_order",
        })
    if tight_cues:
        cands_out.append({
            "name": fname,
            "strategy": "local",
            "anchors": tight_cues,
            "normalize": norm_re,
            "match_first": True,
        })
    return cands_out, shape
