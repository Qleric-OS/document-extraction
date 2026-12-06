"""Core query: fields -> values, every value grounded to verbatim + bbox.

Each field declares strategy: local (offline span search) or llm (reasoning).
Regex survives only as span normalizer, never as extraction strategy.
"""
from __future__ import annotations

import os
import re as _re
from typing import Literal
from . import grounding, highlight, local
from .documents import Document
from .lm import DEFAULT_BIG_MODEL, LMError, chat, has_key
from .local import TUNE
from .layout.kv import find_kv
from .layout.sections import find_section
from .normalize import normalize
from .retrieval.context import _targeted_context
from .span.scoring import _label as _span_label, score
from .span.selection import _score_span_compiled, compile_field, find_span
from .tables import _table_items
from .types import validate_fields

_WORD5_RE = _re.compile(r"[A-Za-z]{5,}")

SYSTEM = ("You are a precise document reader. Extract the requested fields. "
          "For each field return verbatim (1-3 exact substrings from the text; "
          "a list when the answer spans sentences or pages), then value. "
          "For each field, answer ONLY if DOCUMENT explicitly and completely answers it; "
          "when it does, copy the SHORTEST passage that completely answers it as verbatim. "
          "Short exact quotes ground more reliably than long ones; never pad, "
          "never truncate mid-answer. Copy words and punctuation exactly "
          "(capitalization and spacing may differ). Value is ONLY a short "
          "scalar (date, name, region, dollar figure) when asked; "
          "otherwise OMIT value and it defaults to the quote. Never return "
          "page_number (we locate it). Return null for a field if DOCUMENT "
          "does not directly answer it; never guess from unrelated mentions. "
          "Examples of good quotes (format only): region -> \"North Region\"; "
          "cost split -> \"All fees shall be split equally between the parties\"; "
          "duration -> \"remains valid for two years after launch\".")

_NULL_SENTINELS = frozenset({
    "null", "none", "n/a", "na", "not applicable", "not stated",
    "not mentioned", "not specified", "not provided", "not available",
    "not answerable", "unanswerable", "unknown", "no information",
    "cannot be determined",
})
_NULL_PREFIXES = (
    "not answerable", "not mentioned", "cannot be determined",
    "not stated", "not provided", "not applicable",
)


def _is_null_sentinel(value: str | None) -> bool:
    if not value:
        return False
    low = value.strip().strip(".!\"'").lower()
    return low in _NULL_SENTINELS or any(low.startswith(p) for p in _NULL_PREFIXES)


def _span_confidence(
    verbatim: str,
    field: dict,
    mechs,
    raw_score: float,
    value: str | None = None,
) -> Literal["high", "low"]:
    """Classify a local span hit as high vs low confidence without domain words."""
    mset = set(mechs or ())
    if "value_first" not in mset:
        return "high"
    if {"match_first", "resolve", "headings", "couple"} & mset:
        return "high"
    if raw_score >= 70.0:
        return "high"
    v_low = (verbatim or "").lower()
    if len(v_low) > 320:
        return "low"
    win = v_low
    val_low = (value or "").strip().lower()
    if val_low:
        idx = v_low.find(val_low)
        if idx >= 0:
            win = v_low[max(0, idx - 85):min(len(v_low), idx + len(val_low) + 85)]
    if raw_score >= TUNE["span_threshold"]:
        prefixes = _anchor_prefixes(field.get("anchors")) - _anchor_prefixes(field.get("anchor_exclude"))
        if not prefixes or any(w[:5] in prefixes for w in _WORD5_RE.findall(win)):
            return "high"
    if any(" " in a and a.lower() in win for a in (field.get("anchors") or ())):
        return "high"
    return "low"


def _schema_hint(fields: list[dict]) -> str:
    names = ", ".join(f["name"] for f in fields)
    return ('{"<field>": {"verbatim": string|array|null, "value": string|null}}  '
            f'fields: {names}  '
            '(1-3 exact passages as verbatim string or list; short scalar as '
            'value, or omit value to default to the quote)')


def query(doc: Document, fields: list[dict], pdf_data: bytes | None = None,
          deep: bool | None = None, *,
          min_confidence: Literal["low", "high"] = "low",
          escalate_low: bool = True) -> dict:
    """Run extraction. local/pii spans offline, LLM only for missing or low-confidence fields.

    deep=None (default) is auto: the small tier fills gaps and the big tier
    escalates failures whenever a key is present; without a key the call is
    pure keyless. Pass deep=False to force keyless (no model calls even with
    a key present), deep=True to force it.
    min_confidence="high" abstains on low-confidence local hits instead of
    shipping them. When deep=True and escalate_low=True, low-confidence local
    hits escalate to retrieval + llm-small without overriding high hits.
    """
    if min_confidence not in ("low", "high"):
        raise ValueError(f"invalid min_confidence {min_confidence!r}; expected 'low' or 'high'")
    if deep is None:
        deep = has_key()
    validate_fields(fields)
    results: dict[str, dict] = {}
    _offline_pass(doc, fields, results)
    low_backups: dict[str, dict] = {}
    llm_fields: list[dict] = []
    for f in fields:
        name = f["name"]
        if name not in results:
            if (deep and f.get("escalate_miss", True)) or f.get("strategy", "llm") == "llm":
                llm_fields.append(f)
        elif deep and escalate_low and results[name].get("confidence") == "low":
            low_backups[name] = results.pop(name)
            llm_fields.append(f)
    _llm_pass(doc, llm_fields, results, dry=(deep is False))
    for name, backup in low_backups.items():
        if not results.get(name, {}).get("grounded"):
            if min_confidence == "low":
                results[name] = backup
            else:
                results[name] = {
                    "value": None, "grounded": False,
                    "source": results.get(name, {}).get("source", backup.get("source", "local")),
                    "confidence": "none",
                    "note": "abstained: low-confidence candidate unconfirmed by LLM",
                }
    if min_confidence == "high":
        for f in fields:
            name = f["name"]
            r = results.get(name)
            if isinstance(r, dict) and r.get("confidence") == "low":
                results[name] = {
                    "value": None, "grounded": False,
                    "source": r.get("source", "local"),
                    "confidence": "none",
                    "note": "abstained: confidence 'low' below min_confidence='high'",
                }
    _backfill(fields, results)
    return finalize(doc, results, pdf_data)


def _materialize_lazy_pdf(doc: Document, page_numbers) -> None:
    if doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        from .ingest.pdf import materialize_pages
        materialize_pages(doc, page_numbers)


def _lazy_candidate_pages(doc: Document, fields: list[dict], limit: int = 12) -> set[int]:
    """Select likely candidate page numbers on a lazy PDF before retrieval builds layout trees."""
    keys = []
    for f in fields:
        for k in (*(f.get("retrieve") or ()), *(f.get("anchors") or ()), *(f.get("headings") or ())):
            kl = k.strip().lower()
            if len(kl) >= 3:
                keys.append(kl)
    scored: list[tuple[int, int]] = []
    for p in doc.pages:
        if p.sparse:
            continue
        low = p.text.lower()
        hits = sum(1 for k in keys if k in low)
        if hits:
            scored.append((hits, p.number))
    scored.sort(key=lambda it: (-it[0], it[1]))
    picked = {pno for _, pno in scored[:limit]}
    if doc.pages:
        picked.add(doc.pages[0].number)
    return picked


def _offline_pass(doc: Document, fields: list[dict], results: dict, *, _allow_remat: bool = True) -> None:
    """Keyless strategies: PII sweeps, local sections, tables, 2D KV, span assignment."""
    if any(f.get("strategy") in ("kv", "table") for f in fields):
        _materialize_lazy_pdf(doc, None)
    pending: list[dict] = []
    kv_siblings = {a.lower() for x in fields if x.get("strategy") == "kv" for a in (x.get("anchors") or ())}
    offline_names: list[str] = []
    for f in fields:
        strategy = f.get("strategy", "llm")
        if strategy != "llm" or f.get("escalate_miss", True):
            pass
        if strategy in ("kv", "pii", "local", "table"):
            offline_names.append(f["name"])
        if strategy == "kv":
            kv = find_kv(doc, f, sibling_anchors=kv_siblings)
            if kv:
                tpage = [doc.pages[kv["page_number"] - 1]] if 1 <= kv["page_number"] <= len(doc.pages) else doc.pages
                lines = kv.get("lines") or []
                if len(lines) > 1:
                    hits = [grounding.locate(ln, tpage) for ln in lines]
                    if all(hits):
                        entry = {
                            "value": kv["value"],
                            "verbatim": kv["verbatim"],
                            "page_number": kv["page_number"],
                            "snippet": hits[0].get("snippet", lines[0]),
                            "bbox": kv["bbox"],
                            "grounded": True,
                            "source": "kv",
                            "confidence": kv.get("confidence", "high"),
                            "_spans": lines,
                        }
                        results[f["name"]] = entry
                else:
                    hit = grounding.locate(kv["verbatim"], tpage)
                    if hit:
                        results[f["name"]] = {
                            "value": kv["value"],
                            "verbatim": kv["verbatim"],
                            "page_number": hit["page_number"],
                            "snippet": hit.get("snippet", kv["verbatim"]),
                            "bbox": kv["bbox"],
                            "grounded": True,
                            "source": "kv",
                            "confidence": kv.get("confidence", "high"),
                        }
            continue
        if strategy == "pii" and f.get("pattern"):
            claimed = [m for other in (f.get("exclude_fields") or ())
                       for m in (results.get(other, {}).get("matches") or [])]
            matches = []
            for p in doc.pages:
                for m in _re.finditer(f["pattern"], p.text):
                    cand = " ".join(m.group(0).split())
                    if cand in claimed or any(cand in c for c in claimed):
                        continue
                    matches.append(cand)
            if matches:
                first = grounding.locate(matches[0], doc.pages) or {}
                results[f["name"]] = {"value": f"{len(matches)} found",
                                      "matches": matches,
                                      "verbatim": matches[0], **first,
                                      "grounded": True, "source": "pii",
                                      "confidence": "high"}
            continue
        if strategy == "local" and f.get("section"):
            stops = [x for x in fields if x.get("section")] or None
            span = find_section(doc.body_text, f, stop_fields=stops, scorer=score)
            value = None
            if span:
                value = normalize(f.get("normalize"), span, f.get("strip"),
                                                        alternates=f.get("normalize_alt"), clean=f.get("clean"))
            if value is None and f.get("fallback"):
                span = f["fallback"](doc.body_text)
                if span:
                    value = normalize(f.get("normalize"), span, f.get("strip"),
                                                            alternates=f.get("normalize_alt"), clean=f.get("clean"))
            if span:
                lines = [ln.strip() for ln in span.splitlines() if ln.strip()]
                hit = (grounding.locate(span, doc.pages)
                       or (grounding.locate(lines[0], doc.pages, context=span) if lines else None)
                       or {})
                entry = {"value": value, "verbatim": span.strip(),
                         **hit, "grounded": True, "source": "local",
                         "confidence": "high" if value is not None else "none"}
                if len(lines) > 1:
                    entry["_spans"] = lines
                results[f["name"]] = entry
            continue
        if strategy == "table":
            items = _table_items(doc, f)
            if items:
                first = grounding.locate(items[0]["verbatim"], doc.pages) or {}
                results[f["name"]] = {"value": items, "verbatim": items[0]["verbatim"],
                                      **first, "grounded": True, "source": "table",
                                      "confidence": "high",
                                      "bboxes": [b for it in items for b in it["bboxes"]]}
            continue
        if strategy == "local":
            pending.append(f)

    _assign_spans(doc, pending, results)
    if _allow_remat and doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        hit_pages = {
            r["page_number"]
            for name in offline_names
            for r in (results.get(name),)
            if isinstance(r, dict) and isinstance(r.get("page_number"), int)
        }
        if hit_pages:
            before = {
                pno: doc.pages[pno - 1].text
                for pno in hit_pages
                if 1 <= pno <= len(doc.pages)
            }
            _materialize_lazy_pdf(doc, hit_pages)
            if any(doc.pages[pno - 1].text != old for pno, old in before.items()):
                for name in offline_names:
                    results.pop(name, None)
                _offline_pass(doc, fields, results, _allow_remat=False)


def _anchor_prefixes(anchors: list[str] | None) -> set[str]:
    """Distinctive 5-char word stems from a field's anchor phrases.

    Fuzzy `score()` is a full-string ratio, so genuine target sentences
    score below threshold while sharing an obvious stem with an anchor.
    Stem-prefix overlap detects that actual anchor match; short words
    (<5 chars) are skipped so generic headers stay bare.
    Derived from field config: mechanism owns no domain words.
    """
    return {w[:5] for a in (anchors or []) for w in _WORD5_RE.findall(a.lower())}


def _is_anchored(verbatim: str | None, field: dict, mechanisms) -> bool:
    """True when the winning span carried an actual anchor match.

    Bare `value_first` admission alone (any stray shape match) is not an
    anchor match. Anchored = claimed on anchors alone, a fuzzy anchor score
    at threshold, a headings/couple boost, or a shared anchor stem-prefix.
    """
    mechs = set(mechanisms or [])
    if "headings" in mechs or "couple" in mechs:
        return True
    if "value_first" not in mechs:
        return True  # claimed on anchors alone (match_first path)
    if score(verbatim or "", field.get("anchors", [])) >= TUNE["span_threshold"]:
        return True
    prefixes = _anchor_prefixes(field.get("anchors"))
    # Pack-declared stop stems prevent false stem collisions across sibling fields.
    prefixes -= _anchor_prefixes(field.get("anchor_exclude"))
    words = _WORD5_RE.findall((verbatim or "").lower())
    return any(w[:5] in prefixes for w in words)


def _assign_spans(doc: Document, pending: list[dict], results: dict) -> None:
    """Global best-assignment: highest score claims each span first."""
    if not pending:
        return
    body = doc.body_text
    cands: list[str] | None = None
    cands_label_low: list[str] | None = None
    norm_cache: dict[tuple[str, int], bool] = {}
    compiled = {f["name"]: compile_field(f) for f in pending}
    field_by_name = {f["name"]: f for f in pending}
    scored: list[tuple[float, int, float, str, str, set, float]] = []  # (score, anchor-hits, tie-raw, field, span, mechs, raw)
    for f in pending:
        cf = compiled[f["name"]]
        prefixes = _anchor_prefixes(f.get("anchors")) - _anchor_prefixes(f.get("anchor_exclude"))
        ranked = f.get("tie_break", "doc_order") == "anchor"  # explicit tie-break prior
        if f.get("match_first") and f.get("normalize"):
            best = find_span(body, f.get("anchors", []),
                             f.get("normalize"), reject=f.get("reject"))
            if best:
                v0 = normalize(f.get("normalize"), best, f.get("strip"),
                               alternates=f.get("normalize_alt"), clean=f.get("clean"))
                rej_re = cf["reject_re"]
                if v0 is not None and not (rej_re and rej_re.search(v0)):
                    scored.append((TUNE["match_first_score"], 99 if ranked else 0,
                                   100.0 if ranked else 0.0, f["name"], best, {"match_first"}, 100.0))
            continue
        if cands is None:
            cands = local.candidates(body)
            cands_label_low = [_span_label(sp).lower() for sp in cands]
        rej_span_re = cf["reject_span_re"]
        thresh = TUNE["span_threshold"]
        for span_idx, span in enumerate(cands):
            if rej_span_re and rej_span_re.search(span):
                continue  # known trap span: skip before scoring
            s, mechs, raw = _score_span_compiled(
                span, cf, norm_cache, span_idx,
                label_low=cands_label_low[span_idx],
                min_threshold=thresh,
                need_low_raw=ranked,
            )
            if s > thresh:
                # Tiebreak by anchor-stem hits, then raw affinity when tie_break="anchor".
                hits = 0
                raw_score = 0.0
                if ranked:
                    words = _WORD5_RE.findall(span.lower())
                    hits = sum(1 for w in words if w[:5] in prefixes)
                    raw_score = raw
                scored.append((s, hits, raw_score, f["name"], span, mechs, raw))
    # Stable on (score, anchor hits, raw) only: ties keep candidate (document)
    # order instead of reverse-lexicographic span text, which systematically
    # preferred lowercased spans (noise artifacts) over capitalized ones.
    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    claimed_values: set[str] = set()
    for _, _, _, name, span, mechs, raw in scored:
        if name in results:
            continue
        f = field_by_name[name]
        cf = compiled[name]
        value = normalize(f.get("normalize"), span,
                          f.get("strip"),
                          alternates=f.get("normalize_alt"),
                          clean=f.get("clean"))
        if value is None and f.get("resolve"):
            # pronominal reference ("laws thereof"): search backward from
            # the span for the field's own pattern; cite both spans.
            value = local.resolve_reference(body, span, f)
            if value is not None:
                hit = (grounding.locate(span, doc.pages)
                       or grounding.locate(span.splitlines()[0], doc.pages, context=span)
                       or {})
                results[name] = {"value": value, "verbatim": span.strip(),
                                 **hit, "grounded": True, "source": "local",
                                 "resolved_reference": True,
                                 "confidence": "high",
                                 "_mechanisms": ["resolve", *sorted(mechs)]}
                claimed_values.add(value)
            continue
        if value is None:
            continue  # anchor matched but no value present (template/placeholder)
        rej_re = cf["reject_re"]
        if rej_re and rej_re.search(value):
            continue  # known trap shape (year range as phone): skip span
        if value in claimed_values and not f.get("share_value"):
            continue  # same value already claimed by a higher scorer
        hit = (grounding.locate(span, doc.pages)
               or grounding.locate(span.splitlines()[0], doc.pages, context=span)
               or {})
        results[name] = {"value": value, "verbatim": span.strip(),
                         **hit, "grounded": True, "source": "local",
                         "confidence": _span_confidence(span, f, mechs, raw, value=value),
                         "_mechanisms": sorted(mechs)}
        claimed_values.add(value)
    for f in pending:
        # Pack-supplied compute hook: derives values from document/sibling state.
        comp = f.get("compute")
        if not comp or not hasattr(comp, "compute_single"):
            continue
        got = comp.compute_single(body, results, f, is_anchored=_is_anchored)
        if not got:
            continue
        if len(got) == 3:
            value, span, comp_conf = got
        else:
            value, span = got
            comp_conf = "high"
        hit = (grounding.locate(span, doc.pages)
               or grounding.locate(span.splitlines()[0], doc.pages, context=span)
               or {})
        results[f["name"]] = {"value": value, "verbatim": span.strip(),
                             **hit, "grounded": True, "source": "local",
                             "computed": True, "confidence": comp_conf,
                             "_mechanisms": ["compute"]}


def _llm_pass(doc: Document, llm_fields: list[dict], results: dict, dry: bool = False) -> None:
    """Small model first; escalate flagged fields that miss or unground. dry=True records stats and abstains without any model call."""
    if not llm_fields:
        return  # keyless local-only; _backfill writes the honest notes
    _run_lm_pass(doc, llm_fields, results, model=None, dry=dry)
    if dry:
        return  # no escalation without model calls
    big_fields = [f for f in llm_fields if f.get("escalate")
                  and not results.get(f["name"], {}).get("grounded")]
    if big_fields:
        big_model = os.getenv("MODEL_BIG", DEFAULT_BIG_MODEL)
        if big_model:
            _run_lm_pass(doc, big_fields, results, model=big_model, tier="big")


def _backfill(fields: list[dict], results: dict) -> None:
    """Every declared field appears in output; unmatched get honest notes."""
    for f in fields:
        if f["name"] not in results:
            if f.get("strategy", "llm") == "llm":
                note = "no local match; needs LLM (deep=true or key)"
            else:
                note = "no match at any tier"
            results[f["name"]] = {"value": None, "grounded": False,
                                  "source": f.get("strategy", "llm"),
                                  "confidence": "none", "note": note}


def _normalize_claim(f: dict, value: str, verbatim: str) -> str | None:
    """Run the field's declared normalize/clean hooks over a grounded LLM claim.

    When the model explicitly provides a distinct scalar `value`, normalize it
    first so a start/reference token inside `verbatim` does not overwrite a
    computed scalar answer. Any hook failure or no-match falls back cleanly.
    """
    if not (f.get("normalize") or f.get("normalize_alt") or f.get("clean") is not None):
        return value
    candidates_in = (value, verbatim) if (value and value != verbatim) else (verbatim,)
    for span in candidates_in:
        if not span:
            continue
        try:
            out = normalize(f.get("normalize"), span, f.get("strip"),
                            alternates=f.get("normalize_alt"), clean=f.get("clean"))
        except Exception:
            continue
        if out is not None:
            return out
    return None

_SPLIT_RE = _re.compile(r"\.\.\.|…|\[\s*(?:\.\.\.|…)\s*\]|\s*;\s*|(?<=\.)\s+(?=[A-Z0-9\"“\(])")


def _verbatim_spans(item: dict) -> list[str]:
    """Model proof as atomic spans: list passthrough, string singleton."""
    v = item.get("verbatim")
    if isinstance(v, (list, tuple)):
        return [s.strip() for s in v if isinstance(s, str) and s.strip()]
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    return []


def _ground_claim(doc: Document, f: dict, item: dict) -> dict | None:
    """Ground one model claim; keep every exact-located atomic span.

    Returns the result dict (grounded) or None. Multi-sentence clauses cite
    1+ exact substrings; spans that fail exact locate are dropped while
    verified spans ship (a 3-of-4 list grounds as 3). A joined quote with
    .../; splits into segments that each locate exact. Proof invariant
    unchanged: every shipped character located exact, or the claim is null.
    """
    value = item.get("value")
    if not isinstance(value, str) or not value.strip():
        value = None
    elif _is_null_sentinel(value):
        return None
    spans = _verbatim_spans(item)
    if not spans and value:
        spans = [value.strip()]  # scalar answer doubles as its own proof
    if not spans:
        return None
    grounded: list[str] = []
    first_hit = None
    for s in spans:
        hit = grounding.locate(s, doc.pages, exact=True, ocr_tolerant=True)
        if hit:
            grounded.append(s)
            first_hit = first_hit or hit
            continue
        parts = [p.strip() for p in _SPLIT_RE.split(s) if p.strip()]
        parts = [p for p in parts if len(p.split()) >= 4]
        if len(parts) >= 2:
            for p in parts:  # keep each verified segment, drop drifted ones
                ph = grounding.locate(p, doc.pages, exact=True, ocr_tolerant=True)
                if ph:
                    grounded.append(p)
                    first_hit = first_hit or ph
    if not grounded:
        return None
    verbatim = grounded[0] if len(grounded) == 1 else " ; ".join(grounded)
    if not value:
        value = verbatim
    cleaned = _normalize_claim(f, value, verbatim)
    if f.get("normalize") and f.get("value_first"):
        if cleaned is None:
            return None
        if f.get("reject") and _re.search(f["reject"], cleaned, _re.IGNORECASE):
            return None
    out = {"value": cleaned if cleaned is not None else value,
           "verbatim": verbatim, **first_hit, "grounded": True, "confidence": "high"}
    if len(grounded) > 1:
        out["_spans"] = grounded
    return out

def _field_line(f: dict, verbose: bool = True) -> str:
    line = f"- {f['name']}: {f.get('hint', '')}"
    if verbose and f.get("multi"):
        n = f.get("spans")
        if n:
            line += (f" [multi-part answer: return EXACTLY {n} verbatim quotes "
                     "as a list, one per required sentence]")
        else:
            line += (" [multi-part answer: return EACH required sentence as a "
                     "separate verbatim list item]")
    return line


def _run_lm_pass(doc: Document, llm_fields: list[dict], results: dict,
                 model: str | None = None, tier: str = "small", dry: bool = False) -> None:
    """LLM pass over fields; ground each claim locally. Mutates results.

    Pass 1 covers every field; one micro-retry (small tier) re-asks whatever
    failed to ground, multi-span partials included. Two calls total fit the
    per-doc budget.
    """
    if dry:  # keyless mode: abstain honestly, never call the model
        for f in llm_fields:
            results.setdefault(f["name"], {"value": None, "grounded": False,
                                           "source": f.get("strategy", "llm"),
                                           "confidence": "none",
                                           "note": "keyless (deep=False): abstained without model call"})
        return
    chunk = list(llm_fields)
    raw_all: dict = {}
    merged: dict = {}
    budgets = [f.get("context_budget") for f in chunk]
    ctx_budget = (
        min(12000, sum(budgets))
        if (budgets and all(isinstance(b, int) and not isinstance(b, bool) and b > 0 for b in budgets))
        else 12000
    )
    if chunk:
        _materialize_lazy_pdf(doc, _lazy_candidate_pages(doc, chunk))
        context, stats = _targeted_context(doc, chunk, scorer=score, radius=300,
                                           clean=None, snap=len(chunk) > 1,
                                           budget=ctx_budget, fair=True)
        merged.update(stats.get("fields", {}))
        user = "FIELDS:\n" + "\n".join(_field_line(f, False) for f in chunk)
        user += "\n\nDOCUMENT:\n" + context
        try:
            raw = chat(SYSTEM, user[:100_000], _schema_hint(chunk), model=model)
        except LMError as e:
            for f in chunk:  # keyless: report honestly instead of dropping
                results.setdefault(f["name"], {"value": None, "grounded": False,
                                               "source": f.get("strategy", "llm"),
                                               "confidence": "none",
                                               "note": str(e)})
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        raw_all.update(raw)
        for f in chunk:
            item = raw.get(f["name"], {})
            if not isinstance(item, dict):
                item = {}
            res = _ground_claim(doc, f, item)
            if res:
                res["source"] = f"llm-{tier}"
                results[f["name"]] = res
            else:
                # Unverified guesses never ship as values: grounded or null.
                # The model's verbatim stays for audit; verdicts and downstream
                # consumers only ever see verified claims.
                if tier == "big" and results.get(f["name"], {}).get("grounded"):
                    continue  # big never clobbers a verified answer with a guess
                results[f["name"]] = {"value": None,
                                      "verbatim": item.get("verbatim"),
                                      "grounded": False, "source": f"llm-{tier}",
                                      "confidence": "none",
                                      "note": "unverified model output nulled",
                                      "page_number": item.get("page_number")}
    stats = {"fields": merged}
    if tier == "small":
        _micro_retry(doc, llm_fields, results, raw_all, stats, None, model,
                     budget=min(8000, ctx_budget), cap=16)
    prev = results.get("_retrieval")
    if isinstance(prev, dict) and isinstance(prev.get("fields"), dict):
        prev["fields"].update(merged)
    else:
        results["_retrieval"] = stats


def _micro_retry(doc: Document, llm_fields: list[dict], results: dict,
                 raw: dict, stats: dict, clean, model: str | None,
                 budget: int = 6000, cap: int = 12) -> None:
    """One compact follow-up for fields that failed to ground in pass 1.

    Multi-span partials re-ask for the rest; fair round-robin context
    guarantees every listed field its top window.
    """
    fields_stats = stats.get("fields", {}) if isinstance(stats, dict) else {}
    missed = []
    for f in llm_fields:
        res = results.get(f["name"], {})
        if res.get("grounded"):
            # Multi-part fields need 2+ atomic spans; a single grounded span
            # cannot cover a multi-sentence truth, so re-ask for the rest.
            spans = res.get("_spans")
            if not (f.get("multi") and (not spans or len(spans) < 2)):
                continue
        if f.get("nullable"):
            continue  # N/A-expectation field: an honest null stands, never retried
        name = f["name"]
        if not res.get("grounded"):
            # Do not re-prompt an explicit pass-1 abstention (no value and no verbatim).
            item1 = raw.get(name) if isinstance(raw, dict) else None
            if isinstance(item1, dict):
                v1 = item1.get("value")
                vb1 = item1.get("verbatim")
                has_v = isinstance(v1, str) and bool(v1.strip()) and not _is_null_sentinel(v1)
                has_vb = bool(_verbatim_spans(item1))
                if not has_v and not has_vb:
                    continue
            elif len(llm_fields) == 1 and item1 is None:
                continue  # single-field pass returned null/empty abstention
        st = fields_stats.get(name, {})
        if st.get("head") or (not st.get("sent") and not st.get("covered")):
            continue  # head-only or nowhere in context: retry adds nothing
        missed.append(f)
    missed.sort(key=lambda f: (0 if f.get("multi") else 1,
                               fields_stats.get(f["name"], {}).get("windows", 99)))
    missed = missed[:cap]  # multi-span partials first, then rarest drops
    if not missed:
        return
    context, _ = _targeted_context(doc, missed, scorer=score, radius=300,
                                   clean=clean, snap=True, budget=budget, fair=True)
    user = ("FIELDS (for each field directly answered by DOCUMENT, quote exact "
            "substrings as a verbatim list; return null if DOCUMENT does not answer it):\n"
            + "\n".join(_field_line(f) for f in missed)
            + "\n\nDOCUMENT:\n" + context)
    try:
            raw2 = chat(SYSTEM, user[:100_000], _schema_hint(missed), model=model)
    except LMError:
        return
    if not isinstance(raw2, dict):
        return
    for f in missed:
        item = raw2.get(f["name"], {})
        if not isinstance(item, dict):
            continue
        res = _ground_claim(doc, f, item)
        if res:
            res["source"] = "llm-small"
            results[f["name"]] = res


def finalize(doc: Document, results: dict, pdf_data: bytes | None) -> dict:
    """Attach bboxes for PDF hits. PII gets bboxes for every match (redaction-ready)."""
    if pdf_data and doc.format == "PDF":
        for name, r in results.items():
            if not (r.get("grounded") and r.get("page_number")):
                continue
            try:
                if r.get("source") == "pii" and r.get("matches"):
                    boxes = []
                    for m in r["matches"]:
                        hit = grounding.locate(m, doc.pages, ocr_tolerant=True)
                        if hit:
                            boxes.extend(highlight.find_bboxes(
                                pdf_data, hit["page_number"], m))
                    r["bboxes"] = boxes
                elif r.get("verbatim") and not r.get("bbox"):
                    boxes = highlight.find_bboxes(
                        pdf_data, r["page_number"], r["verbatim"])
                    if not boxes and r.get("_spans"):
                        boxes = highlight.find_bboxes(
                            pdf_data, r["page_number"], r["_spans"][0])
                    r["bbox"] = boxes
            except Exception:
                pass
    for r in results.values():
        if not (isinstance(r, dict) and r.get("grounded") and r.get("verbatim")):
            continue
        if isinstance(r.get("value"), list):
            continue  # table items carry per-row cites, checked at build
        use_exact = str(r.get("source", "")).startswith("llm")
        spans = r.pop("_spans", None)
        if spans:
            # Multi-span proof: every atomic span must locate; the joined
            # verbatim is display only (never a contiguous source substring).
            if not all(grounding.locate(s, doc.pages, exact=use_exact, ocr_tolerant=True) for s in spans):
                r["grounded"] = False  # invariant: no location, no grounding claim
                r["confidence"] = "none"
                note = "finalize: verbatim span not found in pages"
                r["note"] = f"{r.get('note', '')}; {note}" if r.get("note") else note
            continue
        pno = r.get("page_number")
        page_hit = (
            isinstance(pno, int)
            and 1 <= pno <= len(doc.pages)
            and grounding.locate(r["verbatim"], [doc.pages[pno - 1]], exact=use_exact, ocr_tolerant=True)
        )
        if not (page_hit or grounding.locate(r["verbatim"], doc.pages, exact=use_exact, ocr_tolerant=True)):
            r["grounded"] = False  # invariant: no location, no grounding claim
            r["confidence"] = "none"
            note = "finalize: verbatim not found in pages"
            r["note"] = f"{r.get('note', '')}; {note}" if r.get("note") else note
    for name, r in results.items():
        if name == "_retrieval" or not isinstance(r, dict):
            continue
        if not r.get("grounded") or r.get("value") is None:
            r.setdefault("confidence", "none")
            if not r.get("grounded"):
                r["confidence"] = "none"
        else:
            r.setdefault("confidence", "high")
    grounded = sum(1 for r in results.values() if isinstance(r, dict) and r.get("grounded"))
    stats = results.pop("_retrieval", None)
    debug = {}
    for name in list(results.keys()):
        r = results[name]
        if isinstance(r, dict) and "_mechanisms" in r:
            debug[name] = sorted(r.pop("_mechanisms"))
    meta: dict = {"format": doc.format, "pages": len(doc.pages),
                  "grounding_rate": f"{grounded}/{len(results)}"}
    bl = doc.boilerplate_lines
    if bl:
        meta["boilerplate_removed"] = len(bl)
    try:
        from . import costs as _costs
        meta["cost"] = _costs.total()
    except Exception:
        pass
    if stats:
        meta["retrieval"] = stats
    if debug and os.getenv("QLERIC_DEBUG"):
        meta["debug"] = {"mechanisms": debug}
    return {"fields": results, "meta": meta}
