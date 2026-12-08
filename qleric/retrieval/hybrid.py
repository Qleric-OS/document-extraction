"""Hybrid lexical BM25+ scorer, optional DenseReranker protocol, and RRF fusion.

Stdlib only, domain-agnostic, stateless. No packs/primitives/LLM dependencies.
"""
from __future__ import annotations

from collections import Counter
import math
import re as _re
import time
from typing import Protocol, Sequence, runtime_checkable

_TOK_RE = _re.compile(r"[a-z0-9]{2,}")
_DIGIT_RE = _re.compile(r"\d")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for general retrieval scoring."""
    return _TOK_RE.findall((text or "").lower())


def _stem(tok: str) -> str:
    """Lightweight generic suffix normalization for morphological matching."""
    if len(tok) < 6 or not tok.isalpha():
        return tok
    for suf in ("ation", "ment", "ness", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if len(tok) - len(suf) >= 4 and tok.endswith(suf):
            return tok[: len(tok) - len(suf)]
    return tok


def _stems_of(tokens: Sequence[str]) -> Counter[str]:
    return Counter(_stem(t) for t in tokens)


class BM25PlusIndex:
    """In-memory BM25+ inverted/forward scorer with clamped positive IDF."""

    __slots__ = (
        "n_docs",
        "passages_low",
        "titles_low",
        "tfs",
        "stem_tfs",
        "dls",
        "avgdl",
        "df",
        "stem_df",
        "has_digits",
        "k1",
        "b",
        "delta",
    )

    def __init__(
        self,
        passages: Sequence[str],
        titles: Sequence[str] | None = None,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        n = len(passages)
        self.n_docs = n
        self.passages_low: list[str] = [" ".join((p or "").lower().split()) for p in passages]
        self.titles_low: list[str] = (
            [" ".join((t or "").lower().split()) for t in titles]
            if titles is not None
            else [""] * n
        )
        tfs: list[Counter[str]] = []
        stem_tfs: list[Counter[str]] = []
        dls: list[int] = []
        has_digits: list[bool] = []
        df: Counter[str] = Counter()
        stem_df: Counter[str] = Counter()
        for p in self.passages_low:
            toks = _TOK_RE.findall(p)
            tf = Counter(toks)
            stf = _stems_of(toks)
            tfs.append(tf)
            stem_tfs.append(stf)
            dls.append(len(toks))
            has_digits.append(bool(_DIGIT_RE.search(p)))
            for t in tf:
                df[t] += 1
            for st in stf:
                stem_df[st] += 1
        self.tfs = tfs
        self.stem_tfs = stem_tfs
        self.dls = dls
        self.avgdl = (sum(dls) / n) if n > 0 else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0
        self.df = df
        self.stem_df = stem_df
        self.has_digits = has_digits

    def idf(self, term: str) -> float:
        """Strictly positive clamped BM25+ IDF with ubiquitous-term dampening."""
        n = max(self.n_docs, 1)
        freq = self.df.get(term, 0)
        val = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
        if n >= 8 and freq / n > 0.40:
            val *= 0.35
        return val

    def stem_idf(self, stem: str) -> float:
        """Strictly positive clamped IDF on normalized stems."""
        n = max(self.n_docs, 1)
        freq = self.stem_df.get(stem, 0)
        val = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
        if n >= 8 and freq / n > 0.40:
            val *= 0.35
        return val

    def _prepare_query(self, keys: Sequence[str]):
        """Extract normalized phrases, unique tokens/stems, and per-key metadata."""
        key_phrases: list[str] = []
        key_tok_sets: list[tuple[str, ...]] = []
        term_idf: dict[str, float] = {}
        stem_idf_map: dict[str, float] = {}
        for k in keys:
            kl = " ".join((k or "").lower().split())
            if not kl:
                continue
            ktoks = tuple(dict.fromkeys(_TOK_RE.findall(kl)))
            if ktoks:
                key_tok_sets.append(ktoks)
            if " " in kl:
                key_phrases.append(kl)
            for t in ktoks:
                if t not in term_idf:
                    term_idf[t] = self.idf(t)
                st = _stem(t)
                if st not in stem_idf_map:
                    stem_idf_map[st] = self.stem_idf(st)
        return key_phrases, key_tok_sets, term_idf, stem_idf_map

    def _score_one(
        self,
        text_low: str,
        title_low: str,
        tf: Counter[str],
        stf: Counter[str],
        dl: int,
        has_dig: bool,
        qdata,
        *,
        title_weight: float = 1.6,
    ) -> tuple[float, bool]:
        if not tf:
            return 0.0, False
        key_phrases, key_tok_sets, term_idf, stem_idf_map = qdata
        k1 = self.k1
        b = self.b
        delta = self.delta
        norm = k1 * (1.0 - b + b * (dl / self.avgdl))

        base = 0.0
        matched_exact_terms: set[str] = set()
        for t, w in term_idf.items():
            freq = tf.get(t, 0)
            if freq > 0:
                matched_exact_terms.add(t)
                base += w * (((freq * (k1 + 1.0)) / (freq + norm)) + delta)
            else:
                st = _stem(t)
                sfreq = stf.get(st, 0)
                if sfreq > 0:
                    sw = stem_idf_map.get(st, w)
                    base += 0.55 * sw * (((sfreq * (k1 + 1.0)) / (sfreq + norm)) + delta)

        if base <= 0.0:
            return 0.0, False

        exact_anchor = False
        # Multi-word phrase match boosts precision and marks exact anchor presence.
        for phr in key_phrases:
            if phr in text_low:
                phr_w = sum(term_idf.get(t, 0.5) for t in _TOK_RE.findall(phr))
                base += 2.5 * max(phr_w, 0.5)
                exact_anchor = True

        # Heading/title alignment boost.
        if title_low:
            title_hits = 0.0
            for phr in key_phrases:
                if phr in title_low:
                    phr_w = sum(term_idf.get(t, 0.5) for t in _TOK_RE.findall(phr))
                    title_hits += 2.0 * max(phr_w, 0.5)
                    exact_anchor = True
            for t, w in term_idf.items():
                if t in title_low:
                    title_hits += w
            if title_hits > 0.0:
                base += title_weight * title_hits
                if len(term_idf) <= 2 or title_hits >= 1.5:
                    exact_anchor = True

        # Coverage reward when multiple distinct query keys co-occur.
        distinct_keys = 0
        for ktoks in key_tok_sets:
            if any(t in tf or _stem(t) in stf for t in ktoks):
                distinct_keys += 1
        if distinct_keys > 1:
            base *= 1.0 + 0.35 * min(distinct_keys - 1, 5)

        # Gentle stub dampener: tiny digitless lines shouldn't outrank full clauses.
        if len(text_low) < 80 and not has_dig:
            base *= 0.55

        return base, exact_anchor

    def score_query(
        self,
        keys: Sequence[str],
        *,
        title_weight: float = 1.6,
    ) -> list[tuple[float, bool]]:
        """Score all indexed passages for a list of query keys."""
        if self.n_docs == 0:
            return []
        qdata = self._prepare_query(keys)
        if not qdata[2]:
            return [(0.0, False)] * self.n_docs
        out: list[tuple[float, bool]] = []
        for i in range(self.n_docs):
            out.append(
                self._score_one(
                    self.passages_low[i],
                    self.titles_low[i],
                    self.tfs[i],
                    self.stem_tfs[i],
                    self.dls[i],
                    self.has_digits[i],
                    qdata,
                    title_weight=title_weight,
                )
            )
        return out

    def score_external(
        self,
        text: str,
        keys: Sequence[str],
        *,
        title: str = "",
        title_weight: float = 1.6,
    ) -> tuple[float, bool]:
        """Score an unindexed window on the exact same IDF scale as indexed passages."""
        qdata = self._prepare_query(keys)
        if not qdata[2]:
            return 0.0, False
        text_low = " ".join((text or "").lower().split())
        if not text_low:
            return 0.0, False
        toks = _TOK_RE.findall(text_low)
        return self._score_one(
            text_low,
            " ".join((title or "").lower().split()),
            Counter(toks),
            _stems_of(toks),
            len(toks),
            bool(_DIGIT_RE.search(text_low)),
            qdata,
            title_weight=title_weight,
        )


@runtime_checkable
class DenseReranker(Protocol):
    """Optional semantic reranker protocol (CPU ONNX cross-encoder/bi-encoder plugin)."""

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        """Return relevance scores aligned 1-to-1 with `passages`."""
        ...


class OnnxDenseReranker:
    """Lazy optional CPU ONNX reranker adapter (requires fastembed or onnxruntime)."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        max_chars: int = 512,
        timeout_ms: float = 2500.0,
    ) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "OnnxDenseReranker requires optional 'fastembed' (and 'onnxruntime')."
            ) from exc
        self.model_name = model_name
        self.max_chars = max(64, int(max_chars))
        self.timeout_ms = float(timeout_ms)
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        if not passages:
            return []
        trimmed = [str(p)[: self.max_chars] for p in passages]
        return [float(s) for s in self._model.rerank(query, trimmed)]


def rrf_fuse(
    lexical_scores: Sequence[float],
    dense_scores: Sequence[float] | None,
    *,
    exact_flags: Sequence[bool] | None = None,
    k: int = 60,
    max_rerank: int = 30,
    pin_top1_exact: bool = True,
) -> list[int]:
    """Reciprocal Rank Fusion over lexical + dense scores with Top-1 exact-anchor pinning."""
    n = len(lexical_scores)
    if n == 0:
        return []
    lex_order = sorted(range(n), key=lambda i: (-lexical_scores[i], i))
    if not dense_scores or max_rerank <= 0:
        return lex_order

    m = min(n, max_rerank, len(dense_scores))
    head = lex_order[:m]
    tail = lex_order[m:]

    lex_rank = {idx: r for r, idx in enumerate(head)}
    dense_order = sorted(head, key=lambda i: (-dense_scores[i], lex_rank[i]))
    dense_rank = {idx: r for r, idx in enumerate(dense_order)}

    fused = sorted(
        head,
        key=lambda i: (-(1.0 / (k + lex_rank[i]) + 1.0 / (k + dense_rank[i])), lex_rank[i]),
    )
    if pin_top1_exact and exact_flags and lex_order:
        top1 = lex_order[0]
        if top1 < len(exact_flags) and exact_flags[top1] and top1 in fused:
            fused.remove(top1)
            fused.insert(0, top1)
    return fused + tail


def rerank_candidates(
    query_text: str,
    items: Sequence[tuple[float, str, str, bool]],
    reranker: DenseReranker | None,
    *,
    max_rerank: int = 30,
    timeout_ms: float = 150.0,
) -> list[tuple[float, str, str]]:
    """Optionally rerank top-K `(lex_score, field_name, display_text, exact_flag)` items."""
    if not items:
        return []
    lex_sorted = sorted(items, key=lambda it: -it[0])
    if reranker is None or max_rerank <= 0:
        return [(s, fn, disp) for s, fn, disp, _ in lex_sorted]

    top_m = lex_sorted[:max_rerank]
    passages = [it[2] for it in top_m]
    dense_scores: Sequence[float] | None = None
    t0 = time.perf_counter()
    eff_timeout = float(getattr(reranker, "timeout_ms", timeout_ms))
    try:
        got = reranker.score(query_text, passages)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(got) == len(passages) and elapsed_ms <= max(eff_timeout * 4.0, 600.0):
            dense_scores = [float(x) for x in got]
    except Exception:
        dense_scores = None

    if dense_scores is None:
        return [(s, fn, disp) for s, fn, disp, _ in lex_sorted]

    order = rrf_fuse(
        [it[0] for it in top_m],
        dense_scores,
        exact_flags=[it[3] for it in top_m],
        max_rerank=max_rerank,
        pin_top1_exact=True,
    )
    out: list[tuple[float, str, str]] = []
    max_lex = max((it[0] for it in top_m), default=1.0) or 1.0
    for rank, idx in enumerate(order):
        _, fn, disp, _ = top_m[idx]
        # Monotonic fused rank score scaled above tail lexical candidates.
        fused_score = max_lex + float(len(order) - rank)
        out.append((fused_score, fn, disp))
    for tail_s, fn, disp, _ in lex_sorted[max_rerank:]:
        out.append((tail_s, fn, disp))
    return out
