"""Core query: fields -> values, every value grounded to verbatim + bbox.

Each field declares strategy: local (offline span search) or llm (reasoning).
Regex survives only as span normalizer, never as extraction strategy.
"""
from __future__ import annotations

import io
import os
import re as _re
from typing import Literal, Sequence
from . import grounding, highlight, local
from .documents import Document
from .lm import DEFAULT_BIG_MODEL, LMError, chat, has_key
from .layout.kv import find_kv
from .layout.sections import find_section, prepare_section_index
from .normalize import normalize
from .retrieval.compress import index_context_spans, resolve_span_item
from .retrieval.context import _targeted_context
from .span.index import SpanIndex
from .span.scoring import score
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

SYSTEM_COMPACT = (
    "You are a precise document reader. Extract the requested fields. "
    "DOCUMENT blocks are labeled [S#] or [T#]. "
    "For each field answered by DOCUMENT: cite the exact label as \"sid\": \"S4\" "
    "(or \"sids\": [\"S12\", \"S15\"] if multi-part) instead of copying long text, "
    "AND return \"v\": the concise exact answer (date, name, region, dollar figure, "
    "or short requested value; omit \"v\" ONLY when quoting the entire cited [S#] "
    "passage is the answer). Optionally add \"a\"/\"z\" (2-4 start/end words) "
    "to slice part of one long span. Never guess or return page_number; "
    "return null if DOCUMENT does not answer a field."
)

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
    low = (value or "").strip().strip(".!\"'").lower()
    return bool(low) and (low in _NULL_SENTINELS or any(low.startswith(p) for p in _NULL_PREFIXES))


def _span_confidence(
    verbatim: str,
    field: dict,
    mechs,
    raw_score: float,
    value: str | None = None,
) -> Literal["high", "low"]:
    """Classify a local span hit as high vs low confidence without domain words."""
    mset = set(mechs or ())
    if "value_first" not in mset or {"match_first", "resolve", "headings", "couple"} & mset or raw_score >= 70.0:
        return "high"
    v_low = (verbatim or "").lower()
    if len(v_low) > 320:
        return "low"
    val_low = (value or "").strip().lower()
    idx = v_low.find(val_low) if val_low else -1
    win = v_low[max(0, idx - 85):min(len(v_low), idx + len(val_low) + 85)] if idx >= 0 else v_low
    if raw_score >= local.TUNE["span_threshold"]:
        prefixes = _anchor_prefixes(field.get("anchors")) - _anchor_prefixes(field.get("anchor_exclude"))
        if not prefixes or any(w[:5] in prefixes for w in _WORD5_RE.findall(win)):
            return "high"
    return "high" if any(" " in a and a.lower() in win for a in (field.get("anchors") or ())) else "low"


def _schema_hint(fields: list[dict]) -> str:
    names = ", ".join(f["name"] for f in fields)
    return ('{"<field>": {"verbatim": string|array|null, "value": string|null}}  '
            f'fields: {names}  '
            '(1-3 exact passages as verbatim string or list; short scalar as '
            'value, or omit value to default to the quote)')


def _schema_hint_compact(fields: list[dict]) -> str:
    names = ", ".join(f["name"] for f in fields)
    return ('{"<field>": {"sid": "S1", "v": "concise exact answer"} | null}  '
            f'fields: {names}  '
            '(always cite [S#]/[T#] sid instead of verbatim; always set v for names/dates/amounts/phrases)')


def query(doc: Document, fields: list[dict], pdf_data: bytes | None = None,
          deep: bool | None = None, *,
          min_confidence: Literal["low", "high"] = "low",
          escalate_low: bool = True,
          compact: bool = False,
          coverage: Literal["fast", "full"] = "fast",
          max_cost_usd: float | None = None,
          max_workers: int = 12,
          invariants: Sequence | None = None,
          reconcile: bool = False,
          visual: bool = False,
          visual_model: str | None = None,
          visual_fn=None,
          max_visual_crops: int = 8) -> dict:
    """Run extraction. local/pii spans offline, LLM only for missing or low-confidence fields.

    deep=None (default) is auto: the small tier fills gaps and the big tier
    escalates failures whenever a key is present; without a key the call is
    pure keyless. Pass deep=False to force keyless (no model calls even with
    a key present), deep=True to force it.
    coverage="fast" (default) preserves targeted 12k retrieval; coverage="full"
    runs overlapping Map-Filter-Reduce over 100% of readable pages with an
    auditable CoverageLedger and fail-closed max_cost_usd breaker.
    """
    if min_confidence not in ("low", "high"):
        raise ValueError(f"invalid min_confidence {min_confidence!r}; expected 'low' or 'high'")
    if coverage not in ("fast", "full"):
        raise ValueError(f"invalid coverage {coverage!r}; expected 'fast' or 'full'")
    if max_cost_usd is not None and (isinstance(max_cost_usd, bool) or not isinstance(max_cost_usd, (int, float)) or max_cost_usd < 0):
        raise ValueError(f"invalid max_cost_usd {max_cost_usd!r}; expected non-negative float or None")
    deep = has_key() if deep is None else deep
    validate_fields(fields)
    from .coverage import INSPECTED_DEEP, SCREENED_DETERMINISTIC, build_initial_ledger, run_full_coverage_pass

    if coverage == "full" and doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        _materialize_lazy_pdf(doc, [p.number for p in doc.pages])
    ledger = build_initial_ledger(doc, mode=coverage, max_cost_usd=max_cost_usd)

    results: dict[str, dict] = {}
    _offline_pass(doc, fields, results)
    keyless = any(f.get("strategy", "llm") != "llm" for f in fields)
    if keyless and coverage == "full" and not (doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes")):
        ledger.mark_pages(ledger.readable_pages, SCREENED_DETERMINISTIC)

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

    g_full = None
    if coverage != "full" or not deep:
        _llm_pass(doc, llm_fields, results, dry=(deep is False), compact=compact)
    else:
        from .layout.graph import _canon_bare, _canon_nid, build_graph
        from .layout.tree import find_node_for_span

        g_full = build_graph(doc)
        ledger.external_gaps = [g.to_dict() for g in g_full.external_gaps]
        for f in fields:
            name = f["name"]
            r = results.get(name)
            if not r or not r.get("grounded") or f.get("strategy", "llm") == "llm":
                continue
            nodes = find_node_for_span(g_full.tree, r.get("verbatim") or "")
            has_ov = any(
                g_full.incoming_overrides.get(_canon_nid(n.id))
                or g_full.incoming_overrides.get(_canon_bare(n.id))
                for n in nodes
            )
            if has_ov and name not in low_backups:
                low_backups[name] = results.pop(name)
                llm_fields.append(f)
        if llm_fields:
            run_full_coverage_pass(
                doc,
                llm_fields,
                results,
                ledger,
                chat_fn=chat,
                ground_fn=_ground_claim,
                should_escalate_fn=_should_escalate_big,
                field_line_fn=_field_line,
                system_prompt=SYSTEM,
                schema_hint_fn=_schema_hint,
                system_compact=SYSTEM_COMPACT,
                schema_hint_compact_fn=_schema_hint_compact,
                big_model=os.getenv("MODEL_BIG", DEFAULT_BIG_MODEL),
                max_cost_usd=max_cost_usd,
                max_workers=max_workers,
                compact=compact,
                reconcile=reconcile,
                graph=g_full,
            )
    if coverage == "fast":
        # Lightweight page bookkeeping for coverage="fast" (zero extra scans)
        fast_pages = {r["page_number"] for r in results.values()
                      if isinstance(r, dict) and r.get("grounded") and isinstance(r.get("page_number"), int)}
        if fast_pages:
            ledger.mark_pages(sorted(fast_pages), INSPECTED_DEEP if deep else SCREENED_DETERMINISTIC)

    for name, backup in low_backups.items():
        if results.get(name, {}).get("grounded"):
            continue
        if min_confidence == "low" or backup.get("confidence") == "high":
            results[name] = backup
        else:
            results[name] = _abstain_entry(
                results.get(name, {}).get("source", backup.get("source", "local")),
                "abstained: low-confidence candidate unconfirmed by LLM")
    if min_confidence == "high":
        for f in fields:
            r = results.get(f["name"])
            if not (isinstance(r, dict) and r.get("confidence") == "low"):
                continue
            results[f["name"]] = _abstain_entry(
                r.get("source", "local"), "abstained: confidence 'low' below min_confidence='high'")
    for f in fields:
        name = f["name"]
        if name not in results:
            strat = f.get("strategy", "llm")
            note = "no local match; needs LLM (deep=true or key)" if strat == "llm" else "no match at any tier"
            results[name] = _abstain_entry(strat, note)
    if visual and pdf_data and doc.format == "PDF":
        from .visual import maybe_run_visual
        maybe_run_visual(doc, fields, results, ledger, pdf_data=pdf_data, max_cost_usd=max_cost_usd, visual_model=visual_model, visual_fn=visual_fn, max_visual_crops=max_visual_crops)
    for f in fields:
        name = f["name"]
        r = results[name]
        if isinstance(r, dict) and (r.get("value") is None or not r.get("grounded")):
            r["abstain_kind"] = ledger.classify_abstention(f, deep=bool(deep))
    results["_coverage"] = ledger
    out = finalize(doc, results, pdf_data)
    from .verify import verify_result
    return verify_result(out, doc, fields, invariants=invariants or (), reconcile=reconcile, graph=g_full)


def _materialize_lazy_pdf(doc: Document, page_numbers) -> None:
    from .ingest.pdf import materialize_pages
    materialize_pages(doc, page_numbers)


def _check_reorder_lazy_pages(doc: Document, page_numbers) -> bool:
    from .ingest.pdf import check_reorder_lazy_pages
    return check_reorder_lazy_pages(doc, page_numbers)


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
    sec_index: dict | None = None
    sec_stops: list[dict] | None = None
    for f in fields:
        strategy = f.get("strategy", "llm")
        if strategy in ("kv", "pii", "local", "table"):
            offline_names.append(f["name"])
        if strategy == "kv":
            kv = find_kv(doc, f, sibling_anchors=kv_siblings)
            if not kv:
                continue
            tpage = [doc.pages[kv["page_number"] - 1]] if 1 <= kv["page_number"] <= len(doc.pages) else doc.pages
            lines = kv.get("lines") or []
            multi = [grounding.locate(ln, tpage) for ln in lines] if len(lines) > 1 else []
            hit = None if (multi and all(multi)) else grounding.locate(kv["verbatim"], tpage)
            if multi and all(multi):
                pno, snip, spans = kv["page_number"], multi[0].get("snippet", lines[0]), lines
            elif hit:
                pno, snip, spans = hit["page_number"], hit.get("snippet", kv["verbatim"]), None
            else:
                continue
            results[f["name"]] = {"value": kv["value"], "verbatim": kv["verbatim"], "page_number": pno,
                                  "snippet": snip, "bbox": kv["bbox"], "grounded": True,
                                  "source": "kv", "confidence": kv.get("confidence", "high")}
            if spans:
                results[f["name"]]["_spans"] = spans
        elif strategy == "pii" and f.get("pattern"):
            claimed = [m for other in (f.get("exclude_fields") or ())
                       for m in (results.get(other, {}).get("matches") or [])]
            matches = []
            for p in doc.pages:
                for m in _re.finditer(f["pattern"], p.text):
                    if (cand := " ".join(m.group(0).split())) not in claimed and not any(cand in c for c in claimed):
                        matches.append(cand)
            if matches:
                first = grounding.locate(matches[0], doc.pages) or {}
                results[f["name"]] = {"value": f"{len(matches)} found",
                                      "matches": matches,
                                      "verbatim": matches[0], **first,
                                      "grounded": True, "source": "pii",
                                      "confidence": "high"}
        elif strategy == "local" and f.get("section"):
            if sec_stops is None:
                sec_stops = [x for x in fields if x.get("section")] or None
            if sec_index is None:
                sec_index = prepare_section_index(doc.body_text)
            span = find_section(doc.body_text, f, stop_fields=sec_stops, scorer=score, scan_index=sec_index)
            value = _normalize_span(f, span) if span else None
            if value is None and f.get("fallback"):
                span = f["fallback"](doc.body_text)
                value = _normalize_span(f, span) if span else None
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
        elif strategy == "table":
            items = _table_items(doc, f)
            if items:
                first = grounding.locate(items[0]["verbatim"], doc.pages) or {}
                results[f["name"]] = {"value": items, "verbatim": items[0]["verbatim"],
                                      **first, "grounded": True, "source": "table",
                                      "confidence": "high",
                                      "bboxes": [b for it in items for b in it["bboxes"]]}
        elif strategy == "local":
            pending.append(f)

    _assign_spans(doc, pending, results)
    if _allow_remat and doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        hit_pages = {r["page_number"] for name in offline_names for r in (results.get(name),)
                     if isinstance(r, dict) and isinstance(r.get("page_number"), int)}
        if hit_pages and _check_reorder_lazy_pages(doc, hit_pages):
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
    if ({"headings", "couple"} & mechs or "value_first" not in mechs
            or score(verbatim or "", field.get("anchors", [])) >= local.TUNE["span_threshold"]):
        return True
    # Pack-declared stop stems prevent false stem collisions across sibling fields.
    prefixes = _anchor_prefixes(field.get("anchors")) - _anchor_prefixes(field.get("anchor_exclude"))
    return any(w[:5] in prefixes for w in _WORD5_RE.findall((verbatim or "").lower()))

def _normalize_span(f: dict, span: str) -> str | None:
    return normalize(f.get("normalize"), span, f.get("strip"),
                     alternates=f.get("normalize_alt"), clean=f.get("clean"))


def _store_local(results: dict, name: str, value: str, span: str, doc: Document, source: str,
                 confidence: str, extra: dict, mechs: list) -> None:
    hit = (grounding.locate(span, doc.pages)
           or grounding.locate(span.splitlines()[0], doc.pages, context=span)
           or {})
    results[name] = {"value": value, "verbatim": span.strip(), **hit, "grounded": True,
                     "source": source, **extra, "confidence": confidence, "_mechanisms": mechs}

def _assign_spans(doc: Document, pending: list[dict], results: dict) -> None:
    """Global best-assignment: highest score claims each span first."""
    if not pending:
        return
    body = doc.body_text
    span_index: SpanIndex | None = None
    norm_cache: dict[tuple[str, int], bool] = {}
    compiled = {f["name"]: compile_field(f) for f in pending}
    field_by_name = {f["name"]: f for f in pending}
    scored: list[tuple[float, int, float, str, str, set, float]] = []  # (score, anchor-hits, tie-raw, field, span, mechs, raw)
    for f in pending:
        cf = compiled[f["name"]]
        prefixes = _anchor_prefixes(f.get("anchors")) - _anchor_prefixes(f.get("anchor_exclude"))
        ranked = f.get("tie_break", "doc_order") == "anchor"  # explicit tie-break prior
        if f.get("match_first") and f.get("normalize"):
            best = find_span(body, f.get("anchors", []), f.get("normalize"), reject=f.get("reject"))
            v0 = _normalize_span(f, best) if best else None
            if v0 is not None and not (cf["reject_re"] and cf["reject_re"].search(v0)):
                scored.append((local.TUNE["match_first_score"], 99 if ranked else 0,
                               100.0 if ranked else 0.0, f["name"], best, {"match_first"}, 100.0))
            continue
        if span_index is None:
            span_index = SpanIndex(local.candidates(body))
        rej_span_re = cf["reject_span_re"]
        thresh = local.TUNE["span_threshold"]
        cand_idxs, vf_set, couple_set, trig_set = span_index.candidate_flags(cf, thresh)
        c_list = span_index.cands
        l_list = span_index.labels_low
        s_list = span_index.spans_low
        has_couple = bool(cf["couple_res"])
        has_trig = bool(cf["trig_res"])
        for span_idx in cand_idxs:
            span = c_list[span_idx]
            s, mechs, raw = _score_span_compiled(
                span, cf, norm_cache, span_idx,
                label_low=l_list[span_idx],
                span_low=s_list[span_idx],
                min_threshold=thresh,
                need_low_raw=ranked,
                check_vf=(span_idx in vf_set),
                check_couple=(has_couple and span_idx in couple_set),
                check_trig=(has_trig and span_idx in trig_set),
            )
            if s <= thresh or (rej_span_re and rej_span_re.search(span)):
                continue  # known trap span: skip before appending
            # Tiebreak by anchor-stem hits, then raw affinity when tie_break="anchor".
            words = _WORD5_RE.findall(span.lower()) if ranked else ()
            scored.append((s, sum(1 for w in words if w[:5] in prefixes), raw if ranked else 0.0,
                           f["name"], span, mechs, raw))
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
        value = _normalize_span(f, span)
        if value is None:
            if f.get("resolve"):
                # pronominal reference: search backward for the field's own pattern; cite both spans.
                value = local.resolve_reference(body, span, f)
                if value is not None:
                    _store_local(results, name, value, span, doc, "local", "high",
                                 {"resolved_reference": True}, ["resolve", *sorted(mechs)])
                    claimed_values.add(value)
            continue  # anchor matched but no value present (template/placeholder)
        rej_re = cf["reject_re"]
        if (rej_re and rej_re.search(value)) or (value in claimed_values and not f.get("share_value")):
            continue  # known trap shape, or value already claimed by a higher scorer
        _store_local(results, name, value, span, doc, "local",
                     _span_confidence(span, f, mechs, raw, value=value), {}, sorted(mechs))
        claimed_values.add(value)
    for f in pending:
        # Pack-supplied compute hook: derives values from document/sibling state.
        comp = f.get("compute")
        got = comp.compute_single(body, results, f, is_anchored=_is_anchored) if comp and hasattr(comp, "compute_single") else None
        if not got:
            continue
        _store_local(results, f["name"], got[0], got[1], doc, "local", got[2] if len(got) == 3 else "high",
                     {"computed": True}, ["compute"])


def _is_uncertain_llm_claim(f: dict, res: dict) -> bool:
    """Detect grounded small-tier claims that remain derived or ambiguous."""
    if not res.get("grounded") or res.get("confidence") == "low" or res.get("_retried"):
        return True
    norm_pat = f.get("normalize")
    if norm_pat:
        val = str(res.get("value") or "").strip()
        verb = str(res.get("verbatim") or "").strip()
        if val and verb:
            val_ws = " ".join(val.lower().split())
            verb_ws = " ".join(verb.lower().split())
            if val_ws not in verb_ws:
                return True
            try:
                matches = {
                    " ".join((m if isinstance(m, str) else " ".join(m)).lower().split())
                    for m in _re.findall(norm_pat, verb, _re.IGNORECASE)
                } - {""}
                if len(matches) >= 2:
                    return True
            except Exception:
                pass
    return False


def _should_escalate_big(f: dict, res: dict, field_stats: dict) -> bool:
    """Surgical big-tier gate: escalate only when retrieval evidence exists."""
    esc = f.get("escalate")
    if not esc:
        return False
    min_score = float(f.get("escalate_min_score", 1.0))
    if not field_stats.get("has_evidence") or float(field_stats.get("best_score", 0.0)) < min_score:
        return False
    if not res.get("grounded"):
        return True
    return esc == "uncertain" and _is_uncertain_llm_claim(f, res)


def _llm_pass(doc: Document, llm_fields: list[dict], results: dict, dry: bool = False, compact: bool = False) -> None:
    """Small model first; surgically escalate evidence-backed misses/uncertain claims."""
    if not llm_fields:
        return  # keyless local-only; per-field notes written in query
    _run_lm_pass(doc, llm_fields, results, model=None, dry=dry, compact=compact)
    if dry:
        return  # no escalation without model calls
    fields_stats = (results.get("_retrieval") or {}).get("fields", {})
    big_fields = [f for f in llm_fields
                  if _should_escalate_big(f, results.get(f["name"], {}), fields_stats.get(f["name"], {}))]
    big_model = os.getenv("MODEL_BIG", DEFAULT_BIG_MODEL)
    if big_fields and big_model:
        _run_lm_pass(doc, big_fields, results, model=big_model, tier="big", compact=compact)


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
            out = _normalize_span(f, span)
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
        parts = [p for p in (x.strip() for x in _SPLIT_RE.split(s)) if p and len(p.split()) >= 4]
        if len(parts) >= 2:
            for p in parts:  # keep each verified segment, drop drifted ones
                ph = grounding.locate(p, doc.pages, exact=True, ocr_tolerant=True)
                if ph:
                    grounded.append(p)
                    first_hit = first_hit or ph
    if not grounded:
        return None
    verbatim = grounded[0] if len(grounded) == 1 else " ; ".join(grounded)
    value = value or verbatim
    cleaned = _normalize_claim(f, value, verbatim)
    if f.get("normalize") and f.get("value_first") and (
        cleaned is None or (f.get("reject") and _re.search(f["reject"], cleaned, _re.IGNORECASE))
    ):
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
        line += " [multi-part answer: return " + (
            f"EXACTLY {n} verbatim quotes as a list, one per required sentence]" if n
            else "EACH required sentence as a separate verbatim list item]")
    return line

def _prompt_parts(context: str, fields: list[dict], compact: bool) -> tuple:
    if compact:
        ctx_prompt, span_map = index_context_spans(context)
        return ctx_prompt, span_map, SYSTEM_COMPACT, _schema_hint_compact(fields)
    return context, {}, SYSTEM, _schema_hint(fields)


def _abstain_entry(source: str, note: str) -> dict:
    return {"value": None, "grounded": False, "source": source, "confidence": "none", "note": note}

def _run_lm_pass(doc: Document, llm_fields: list[dict], results: dict,
                 model: str | None = None, tier: str = "small", dry: bool = False,
                 compact: bool = False) -> None:
    """LLM pass over fields; ground each claim locally. Mutates results.

    Pass 1 covers every field; one micro-retry (small tier) re-asks whatever
    failed to ground, multi-span partials included. Two calls total fit the
    per-doc budget.
    """
    if dry:  # keyless mode: abstain honestly, never call the model
        for f in llm_fields:
            results.setdefault(f["name"], _abstain_entry(
                f.get("strategy", "llm"), "keyless (deep=False): abstained without model call"))
        return
    chunk = list(llm_fields)
    raw_all: dict = {}
    merged: dict = {}
    ext_gaps: list[dict] = []
    budgets = [f.get("context_budget") for f in chunk]
    ctx_budget = 12000
    if budgets and all(isinstance(b, int) and not isinstance(b, bool) and b > 0 for b in budgets):
        ctx_budget = min(12000, sum(budgets))
    if chunk:
        _materialize_lazy_pdf(doc, _lazy_candidate_pages(doc, chunk))
        context, cstats = _targeted_context(doc, chunk, scorer=score, radius=300, clean=None,
                                            snap=len(chunk) > 1, budget=ctx_budget, fair=True)
        merged.update(cstats.get("fields", {}))
        ext_gaps = list(cstats.get("external_gaps") or [])
        ctx_prompt, span_map, sys_prompt, hint = _prompt_parts(context, chunk, compact)
        user = "FIELDS:\n" + "\n".join(_field_line(f, False) for f in chunk)
        user += "\n\nDOCUMENT:\n" + ctx_prompt
        try:
            raw = chat(sys_prompt, user[:100_000], hint, model=model)
        except LMError as e:
            for f in chunk:  # keyless: report honestly instead of dropping
                results.setdefault(f["name"], _abstain_entry(
                    f.get("strategy", "llm"), str(e)))
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        raw_all.update(raw)
        for f in chunk:
            item = raw.get(f["name"], {})
            if not isinstance(item, dict):
                item = {}
            resolved_item = resolve_span_item(item, span_map) if (compact and span_map) else item
            res = _ground_claim(doc, f, resolved_item)
            if not res:  # unverified guesses never ship as values: grounded or null
                if tier != "big" or not results.get(f["name"], {}).get("grounded"):
                    results[f["name"]] = {"value": None, "verbatim": resolved_item.get("verbatim") or item.get("verbatim"),
                                          "grounded": False, "source": f"llm-{tier}", "confidence": "none",
                                          "note": "unverified model output nulled", "page_number": item.get("page_number")}
                continue
            res["source"] = f"llm-{tier}"
            results[f["name"]] = res
    stats = {"fields": merged}
    if ext_gaps:
        stats["external_gaps"] = ext_gaps
    if tier == "small":
        _micro_retry(doc, llm_fields, results, raw_all, stats, None, model,
                     budget=min(8000, ctx_budget), cap=16, compact=compact)
    prev = results.get("_retrieval")
    if isinstance(prev, dict) and isinstance(prev.get("fields"), dict):
        prev["fields"].update(merged)
        if ext_gaps:
            prev["external_gaps"] = ext_gaps
    else:
        results["_retrieval"] = stats


def _micro_retry(doc: Document, llm_fields: list[dict], results: dict,
                 raw: dict, stats: dict, clean, model: str | None,
                 budget: int = 6000, cap: int = 12, compact: bool = False) -> None:
    """One compact follow-up for fields that failed to ground in pass 1.

    Multi-span partials re-ask for the rest; fair round-robin context
    guarantees every listed field its top window.
    """
    fields_stats = stats.get("fields", {}) if isinstance(stats, dict) else {}
    missed = []
    for f in llm_fields:
        res = results.get(f["name"], {})
        # Multi-part fields need 2+ atomic spans; a single grounded span
        # cannot cover a multi-sentence truth, so re-ask for the rest.
        if f.get("nullable") or (res.get("grounded") and not (f.get("multi") and len(res.get("_spans") or []) < 2)):
            continue  # N/A-expectation null stands; multi-partials with <2 spans re-ask below
        name = f["name"]
        if not res.get("grounded"):
            # Do not re-prompt an explicit pass-1 abstention (no value and no verbatim).
            item1 = raw.get(name) if isinstance(raw, dict) else None
            if isinstance(item1, dict):
                v1 = item1.get("value") if "value" in item1 else item1.get("v")
                if not ((isinstance(v1, str) and v1.strip() and not _is_null_sentinel(v1)) or _verbatim_spans(item1) or item1.get("sid") or item1.get("sids")):
                    continue
            elif name in raw and item1 is None:
                continue  # explicit null/empty abstention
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
    ctx_prompt, span_map2, sys_prompt, hint = _prompt_parts(context, missed, compact)
    user = ("FIELDS (for each field directly answered by DOCUMENT, return exact "
            "span citations; return null if DOCUMENT does not answer it):\n"
            + "\n".join(_field_line(f) for f in missed)
            + "\n\nDOCUMENT:\n" + ctx_prompt)
    try:
        raw2 = chat(sys_prompt, user[:100_000], hint, model=model)
    except LMError:
        return
    if not isinstance(raw2, dict):
        return
    for f in missed:
        item = raw2.get(f["name"], {})
        if not isinstance(item, dict):
            continue
        resolved_item = resolve_span_item(item, span_map2) if (compact and span_map2) else item
        res = _ground_claim(doc, f, resolved_item)
        if res:
            res["source"] = "llm-small"
            res["_retried"] = True
            results[f["name"]] = res


def finalize(doc: Document, results: dict, pdf_data: bytes | None) -> dict:
    """Attach bboxes for PDF hits. PII gets bboxes for every match (redaction-ready)."""
    if pdf_data and doc.format == "PDF":
        need = [r for r in results.values() if isinstance(r, dict) and r.get("grounded") and r.get("page_number")
                and ((r.get("source") == "pii" and r.get("matches")) or (r.get("verbatim") and not r.get("bbox")))]
        if need:
            fitz_doc = None
            try:
                import fitz
                fitz_doc = fitz.open(stream=io.BytesIO(pdf_data), filetype="pdf")
                for r in need:
                    try:
                        if r.get("source") == "pii" and r.get("matches"):
                            boxes = []
                            for m in r["matches"]:
                                hit = grounding.locate(m, doc.pages, ocr_tolerant=True)
                                if hit:
                                    boxes.extend(highlight.find_bboxes_on_doc(
                                        fitz_doc, hit["page_number"], m))
                            r["bboxes"] = boxes
                        elif r.get("verbatim") and not r.get("bbox"):
                            boxes = highlight.find_bboxes_on_doc(
                                fitz_doc, r["page_number"], r["verbatim"])
                            if not boxes and r.get("_spans"):
                                boxes = highlight.find_bboxes_on_doc(
                                    fitz_doc, r["page_number"], r["_spans"][0])
                            r["bbox"] = boxes
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                if fitz_doc is not None:
                    fitz_doc.close()
    for r in results.values():
        if isinstance(r, dict):
            r.pop("_retried", None)
        if not (isinstance(r, dict) and r.get("grounded")):
            continue
        if r.get("source") == "vlm-crop":
            csha, cb, pno = str(r.get("crop_sha256") or ""), r.get("crop_bbox"), r.get("page_number")
            if not (len(csha) == 64 and all(ch in "0123456789abcdef" for ch in csha.lower())
                    and isinstance(cb, (list, tuple)) and len(cb) == 4 and cb[2] > cb[0] and cb[3] > cb[1]
                    and isinstance(pno, int) and 1 <= pno <= len(doc.pages)):
                r["grounded"] = False
                r["confidence"] = "none"
                r["note"] = "finalize: invalid visual crop provenance"
                continue
            cap = r.get("verbatim_caption") or r.get("verbatim")
            if isinstance(cap, str) and cap.strip():
                if not grounding.locate(cap, [doc.pages[pno - 1]], exact=True):
                    r["verbatim_caption"] = ""
                    r["verbatim"] = None
            continue
        if not r.get("verbatim") or isinstance(r.get("value"), list):
            continue  # empty proof, or table items (per-row cites checked at build)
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
            elif len(spans) >= 2:
                r["spans"] = list(spans)
            continue
        pno = r.get("page_number")
        page_hit = (isinstance(pno, int) and 1 <= pno <= len(doc.pages)
                    and grounding.locate(r["verbatim"], [doc.pages[pno - 1]], exact=use_exact, ocr_tolerant=True))
        if not (page_hit or grounding.locate(r["verbatim"], doc.pages, exact=use_exact, ocr_tolerant=True)):
            r["grounded"] = False  # invariant: no location, no grounding claim
            r["confidence"] = "none"
            note = "finalize: verbatim not found in pages"
            r["note"] = f"{r.get('note', '')}; {note}" if r.get("note") else note
    debug: dict = {}
    for name, r in results.items():
        if name == "_retrieval" or not isinstance(r, dict):
            continue
        if not r.get("grounded") or r.get("value") is None:
            r.setdefault("confidence", "none")
            if not r.get("grounded"):
                r["confidence"] = "none"
        else:
            r.setdefault("confidence", "high")
        if "_mechanisms" in r:
            debug[name] = sorted(r.pop("_mechanisms"))
    grounded = sum(1 for r in results.values() if isinstance(r, dict) and r.get("grounded"))
    stats = results.pop("_retrieval", None)
    cov_ledger = results.pop("_coverage", None)
    meta: dict = {"format": doc.format, "pages": len(doc.pages),
                  "grounding_rate": f"{grounded}/{len(results)}"}
    if doc.boilerplate_lines:
        meta["boilerplate_removed"] = len(doc.boilerplate_lines)
    try:
        from . import costs as _costs
        meta["cost"] = _costs.total()
    except Exception:
        pass
    if stats:
        meta["retrieval"] = stats
        if stats.get("external_gaps"):
            meta["external_gaps"] = stats["external_gaps"]
    if cov_ledger is not None:
        meta["coverage"] = cov_ledger.as_dict()
        if cov_ledger.external_gaps and "external_gaps" not in meta:
            meta["external_gaps"] = cov_ledger.external_gaps
    if debug and os.getenv("QLERIC_DEBUG"):
        meta["debug"] = {"mechanisms": debug}
    return {"fields": results, "meta": meta}
