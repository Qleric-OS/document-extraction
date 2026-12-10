"""Active self-compiling runtime: refresh specs from audited user fixes.

Stdlib plus internal mechanism modules only. Zero model calls, zero
domain lists. Merges new retrieval phrases, stub anchors, and heading
cues mined from grounded fix verbatims into prior keyword, section,
and key-value specs. Prior terms are never dropped, so prior fields
hold steady while fixed fields gain recall.
"""
from __future__ import annotations

import re as _re
from typing import Any
from ..types import VALID_STRATEGIES, validate_fields as _validate_fields

_WORD4_RE = _re.compile(r"[A-Za-z][A-Za-z'\-]{3,}")
_WS_RE = _re.compile(r"\s+")
_STOP = frozenset({
    "with", "from", "that", "this", "have", "will", "shall", "such",
    "each", "other", "into", "over", "under", "about", "after",
    "before", "than", "then", "also", "when", "where", "which",
    "while", "been", "were", "your", "they", "them", "then",
})


def _norm_ws(s: str) -> str:
    return _WS_RE.sub(" ", (s or "")).strip()


def _field_of(entry: Any) -> str:
    if isinstance(entry, dict):
        for k in ("field", "field_name", "name"):
            v = entry.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    for attr in ("field_name", "field", "name"):
        try:
            v = getattr(entry, attr, None)
        except Exception:
            v = None
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _verbatims_of(entry: Any) -> list[str]:
    raw: Any = None
    if isinstance(entry, dict):
        raw = entry.get("verbatim")
        if raw is None:
            raw = entry.get("quote") or entry.get("span")
    else:
        try:
            raw = getattr(entry, "verbatim", None)
        except Exception:
            raw = None
    if raw is None:
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out: list[str] = []
    for it in items:
        if isinstance(it, str) and it.strip():
            out.append(it)
    return out


def _doc_ref_of(entry: Any) -> Any:
    if isinstance(entry, dict):
        for k in ("doc_idx", "doc_index", "doc_id", "doc"):
            if entry.get(k) is not None:
                return entry.get(k)
        return None
    for attr in ("doc_idx", "doc_index", "doc_id"):
        try:
            v = getattr(entry, attr, None)
        except Exception:
            v = None
        if v is not None:
            return v
    return None


def _docs_as_list(docs: Any) -> tuple[list[Any], dict[str, Any]]:
    if docs is None:
        return [], {}
    if isinstance(docs, dict):
        vals = list(docs.values())
        return vals, {str(k): v for k, v in docs.items()}
    if isinstance(docs, (list, tuple)):
        return list(docs), {}
    return [], {}


def _pages_for_ref(
    docs_list: list[Any],
    docs_map: dict[str, Any],
    ref: Any,
) -> list[Any]:
    if ref is None or (not docs_list and not docs_map):
        out: list[Any] = []
        for d in docs_list:
            try:
                out.extend(list(getattr(d, "pages", None) or ()))
            except Exception:
                continue
        for d in docs_map.values():
            try:
                out.extend(list(getattr(d, "pages", None) or ()))
            except Exception:
                continue
        return out
    if isinstance(ref, bool):
        return []
    if isinstance(ref, int) and docs_list:
        if 0 <= ref < len(docs_list):
            try:
                return list(getattr(docs_list[ref], "pages", None) or ())
            except Exception:
                return []
        return []
    key = str(ref)
    if key in docs_map:
        try:
            return list(getattr(docs_map[key], "pages", None) or ())
        except Exception:
            return []
    if docs_list and key.isdigit():
        idx = int(key)
        if 0 <= idx < len(docs_list):
            try:
                return list(getattr(docs_list[idx], "pages", None) or ())
            except Exception:
                return []
    out_all: list[Any] = []
    for d in docs_list:
        try:
            out_all.extend(list(getattr(d, "pages", None) or ()))
        except Exception:
            continue
    return out_all


def _is_grounded(verb: str, pages: list[Any], *, docs_supplied: bool = False) -> bool:
    if not pages:
        # Empty page set proves nothing: fail closed when a docs gate exists.
        return not docs_supplied
    try:
        from .. import grounding as _g
    except Exception:
        return not docs_supplied
    try:
        return bool(_g.locate(verb, pages, exact=True))
    except Exception:
        return False


def _toks(verb: str) -> list[str]:
    return [t.lower() for t in _WORD4_RE.findall(verb or "")]


def _mine_phrases(
    verbs: list[str],
    *,
    prior_lower: set[str],
    max_phrases: int = 8,
) -> list[str]:
    freq: dict[str, int] = {}
    order: dict[str, int] = {}
    for verb in verbs:
        toks = [t for t in _toks(verb) if t not in _STOP and len(t) >= 4]
        if not toks:
            continue
        cands: list[str] = []
        cands.extend(toks)
        for i in range(len(toks) - 1):
            cands.append(f"{toks[i]} {toks[i + 1]}")
        for i in range(len(toks) - 2):
            cands.append(f"{toks[i]} {toks[i + 1]} {toks[i + 2]}")
        for ph in cands:
            if ph in prior_lower:
                continue
            if ph not in freq:
                freq[ph] = 0
                order[ph] = len(order)
            freq[ph] += 1
    ranked = sorted(
        freq.items(),
        key=lambda kv: (-kv[1], -len(kv[0].split()), order[kv[0]], kv[0]),
    )
    out: list[str] = []
    seen: set[str] = set()
    for ph, _ in ranked:
        if ph in seen:
            continue
        # Skip single words already covered by a chosen longer phrase.
        if " " not in ph and any(ph in q.split() for q in out if " " in q):
            continue
        seen.add(ph)
        out.append(ph)
        if len(out) >= max_phrases:
            break
    return out


def _mine_headings(verbs: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for verb in verbs:
        lines = [ln.strip() for ln in (verb or "").splitlines() if ln.strip()]
        if not lines:
            continue
        head = _norm_ws(lines[0])[:80]
        if len(head) < 4 or not _re.search(r"[A-Za-z]", head):
            continue
        low = head.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(head)
        if len(out) >= 4:
            break
    return out


def _mine_kv_labels(verbs: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for verb in verbs:
        cands: list[str] = []
        if ":" in verb:
            pre = verb.split(":", 1)[0].strip().splitlines()
            if pre:
                cands.append(_norm_ws(pre[-1])[:60])
        else:
            lines = [ln.strip() for ln in (verb or "").splitlines() if ln.strip()]
            if lines:
                first = _norm_ws(lines[0])
                if len(first) <= 40 and _re.match(r"^[A-Z][A-Za-z .'\-]{2,}$", first):
                    cands.append(first)
        for cand in cands:
            if len(cand) < 2 or not _re.search(r"[A-Za-z]", cand):
                continue
            low = cand.lower()
            if low in seen:
                continue
            seen.add(low)
            out.append(cand)
            if len(out) >= 4:
                return out
    return out


def _spec_allows(spec: dict[str, Any], key: str) -> bool:
    strat = str(spec.get("strategy") or "llm")
    is_section = bool(spec.get("section")) and strat == "local"
    if key == "retrieve":
        return strat in ("local", "llm", "kv")
    if key == "anchors":
        return strat in ("local", "kv") or is_section
    if key == "headings":
        return strat == "local" and not is_section
    return False


def _traces_field_names(traces: Any) -> list[str]:
    if isinstance(traces, dict):
        return [str(k) for k in traces.keys() if str(k).strip()]
    if isinstance(traces, (list, tuple)):
        names: list[str] = []
        for t in traces:
            n = _field_of(t)
            if n and n not in names:
                names.append(n)
        return names
    return []


def _trace_hits(traces: Any) -> list[tuple[str, str, Any]]:
    """Flatten prior traces to (field, verbatim, doc_ref) hits."""
    entries: list[Any] = []
    if isinstance(traces, dict):
        for k, v in traces.items():
            if isinstance(v, dict):
                d = dict(v)
                d.setdefault("field", str(k))
                entries.append(d)
            elif isinstance(v, (list, tuple)):
                for e in v:
                    if isinstance(e, dict):
                        d = dict(e)
                        d.setdefault("field", str(k))
                        entries.append(d)
                    elif isinstance(e, str) and e.strip():
                        entries.append({"field": str(k), "verbatim": e})
            elif isinstance(v, str) and v.strip():
                entries.append({"field": str(k), "verbatim": v})
    elif isinstance(traces, (list, tuple)):
        entries = list(traces)
    hits: list[tuple[str, str, Any]] = []
    for e in entries:
        name = _field_of(e)
        if not name:
            continue
        ref = _doc_ref_of(e)
        for v in _verbatims_of(e):
            hits.append((name, v, ref))
    return hits


def _hijacks(field: str, cand: str, shield: dict[str, list[str]]) -> bool:
    """True when cand sits inside another field's grounded prior span."""
    cl = _norm_ws(cand).lower()
    if not cl or not shield:
        return False
    for other, verbs in shield.items():
        if other == field:
            continue
        for v in verbs:
            if _re.search(r"(?<![a-z0-9])" + _re.escape(cl) + r"(?![a-z0-9])", _norm_ws(v).lower()):
                return True
    return False


def compile_from_corrections(
    traces: Any,
    corrections: Any,
    *,
    specs: Any = None,
    docs: Any = None,
    max_new_phrases: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refresh failing specs from audited fixes; returns (specs, report).

    ``traces`` may be a prior trace map, a trace list, or None. When
    ``docs`` is supplied, prior trace hits are re-verified against the
    docs: misses count as ``regressions``, and grounded prior spans
    shield other fields from hijacking anchor additions (rejected, not
    added). ``corrections`` is a list of fix dicts (or trace-like
    objects) with field name plus grounded verbatim. ``specs`` holds
    prior FieldSpecs as a list or name map; when omitted, minimal
    specs are built per fixed field. ``docs`` (list or id map) gates
    mining to exact-grounded verbatims only, failing closed on refs
    that miss every doc. Prior terms stay intact. Raises on invalid
    output specs instead of swallowing schema faults.
    """
    corr_list = list(corrections or ()) if isinstance(corrections, (list, tuple)) else []
    docs_list, docs_map = _docs_as_list(docs)
    docs_supplied = bool(docs_list or docs_map)
    trace_hits = _trace_hits(traces)
    regressions = 0
    regression_hits: list[dict[str, str]] = []
    shield: dict[str, list[str]] = {}
    if docs_supplied and trace_hits:
        for _tn, _tv, _tr in trace_hits:
            if _is_grounded(_tv, _pages_for_ref(docs_list, docs_map, _tr), docs_supplied=True):
                shield.setdefault(_tn, []).append(_tv)
            else:
                regressions += 1
                regression_hits.append({"field": _tn, "verbatim": _tv})

    by_field_verbs: dict[str, list[str]] = {}
    skipped_ungrounded = 0
    applied = 0
    for entry in corr_list:
        name = _field_of(entry)
        if not name:
            continue
        verbs = _verbatims_of(entry)
        if not verbs:
            continue
        pages = _pages_for_ref(docs_list, docs_map, _doc_ref_of(entry))
        kept: list[str] = []
        for v in verbs:
            if _is_grounded(v, pages, docs_supplied=docs_supplied):
                kept.append(v)
            else:
                skipped_ungrounded += 1
        if not kept:
            continue
        applied += 1
        by_field_verbs.setdefault(name, []).extend(kept)

    prior_list: list[dict[str, Any]] = []
    if isinstance(specs, dict):
        for k, v in specs.items():
            if isinstance(v, dict):
                d = dict(v)
                d.setdefault("name", str(k))
                prior_list.append(d)
    elif isinstance(specs, (list, tuple)):
        for s in specs:
            if isinstance(s, dict) and str(s.get("name") or "").strip():
                prior_list.append(dict(s))
    prior_by_name: dict[str, dict[str, Any]] = {
        str(s["name"]): s for s in prior_list if str(s.get("name") or "").strip()
    }

    if not prior_by_name:
        for n in _traces_field_names(traces):
            if n not in prior_by_name and n not in by_field_verbs:
                prior_by_name[n] = {"name": n, "strategy": "llm", "hint": "", "retrieve": []}

    updated: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for s in prior_list:
        n = str(s.get("name"))
        seen_names.add(n)
        updated.append(dict(s))
    for n in list(by_field_verbs.keys()) + list(prior_by_name.keys()):
        if n in seen_names:
            continue
        seen_names.add(n)
        base = prior_by_name.get(n)
        updated.append(dict(base) if isinstance(base, dict) else {"name": n, "strategy": "llm", "hint": "", "retrieve": []})

    field_reports: dict[str, dict[str, Any]] = {}
    for spec in updated:
        n = str(spec.get("name"))
        verbs = by_field_verbs.get(n, [])
        if not verbs:
            field_reports[n] = {
                "added_retrieve": [], "added_anchors": [], "added_headings": [],
                "rejected_anchors": [],
                "corrections": 0, "prior_terms": len(spec.get("retrieve") or []) + len(spec.get("anchors") or []),
            }
            continue
        strat = str(spec.get("strategy") or "llm")
        if strat not in VALID_STRATEGIES:
            spec["strategy"] = "llm"
            strat = "llm"

        prior_ret = [str(x) for x in (spec.get("retrieve") or []) if str(x).strip()]
        prior_low = {p.lower() for p in prior_ret}
        prior_anch = [str(x) for x in (spec.get("anchors") or []) if str(x).strip()]
        prior_anch_low = {p.lower() for p in prior_anch}
        prior_head = [str(x) for x in (spec.get("headings") or []) if str(x).strip()]
        prior_head_low = {p.lower() for p in prior_head}

        added_ret: list[str] = []
        added_anch: list[str] = []
        added_head: list[str] = []
        rejected_anch: list[str] = []

        if _spec_allows(spec, "retrieve"):
            for ph in _mine_phrases(verbs, prior_lower=prior_low | prior_anch_low, max_phrases=max_new_phrases):
                if ph.lower() in prior_low or len(prior_ret) + len(added_ret) >= 32:
                    continue
                added_ret.append(ph)
            if added_ret:
                spec["retrieve"] = prior_ret + added_ret

        if _spec_allows(spec, "anchors"):
            for cand in _mine_phrases(verbs, prior_lower=prior_anch_low | prior_low, max_phrases=4):
                if " " in cand:
                    continue
                if cand.lower() in prior_anch_low or len(prior_anch) + len(added_anch) >= 24:
                    continue
                if _hijacks(n, cand, shield):
                    rejected_anch.append(cand)
                    continue
                added_anch.append(cand)
            for lab in _mine_kv_labels(verbs):
                if lab.lower() in prior_anch_low or lab.lower() in {a.lower() for a in added_anch}:
                    continue
                if len(prior_anch) + len(added_anch) >= 24:
                    break
                if _hijacks(n, lab, shield):
                    rejected_anch.append(lab)
                    continue
                added_anch.append(lab)
            if added_anch:
                spec["anchors"] = prior_anch + added_anch

        if _spec_allows(spec, "headings"):
            for h in _mine_headings(verbs):
                if h.lower() in prior_head_low or len(prior_head) + len(added_head) >= 12:
                    continue
                added_head.append(h)
            if added_head:
                spec["headings"] = prior_head + added_head

        field_reports[n] = {
            "added_retrieve": added_ret,
            "added_anchors": added_anch,
            "added_headings": added_head,
            "rejected_anchors": rejected_anch,
            "corrections": len(verbs),
            "prior_terms": len(prior_ret) + len(prior_anch),
            "new_terms": len(prior_ret) + len(added_ret) + len(prior_anch) + len(added_anch),
        }

    _validate_fields([s for s in updated if isinstance(s, dict)])

    report = {
        "corrections_applied": applied,
        "corrections_skipped_ungrounded": skipped_ungrounded,
        "fields": field_reports,
        "regressions": regressions,
        "regression_hits": regression_hits,
        "regressions_measured": bool(docs_supplied and trace_hits),
        "rejected_anchors": sum(len(fr.get("rejected_anchors") or []) for fr in field_reports.values()),
        "prior_fields": len(prior_list),
        "updated_fields": len(updated),
    }
    return updated, report
