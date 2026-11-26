"""Core query: fields -> values, every value grounded to verbatim + bbox.

Each field declares strategy: local (offline span search) or llm (reasoning).
Regex survives only as span normalizer, never as extraction strategy.
"""
from __future__ import annotations

import os
import re as _re
from . import grounding, highlight, local
from .documents import Document
from .lm import DEFAULT_BIG_MODEL, LMError, chat, has_key
from .local import TUNE
from .layout.sections import find_section
from .packs.pii import EXCLUDE
SYSTEM = ("You are a precise document reader. Extract the requested fields. "
          "For each field return value, verbatim (exact substring from the text), "
          "and page_number (1-based). If not found, value is null.")


def _table_items(doc: Document, f: dict) -> list[dict]:
    """Row-grounded line items: header match -> rows as items with cell bboxes."""
    cols = [c.lower() for c in f.get("columns", [])]
    items: list[dict] = []
    for t in doc.tables:
        heads = [h.lower() for h in t.headers]
        if not heads or sum(any(c in h for h in heads) for c in cols) < 2:
            continue  # not an item table: need 2+ column hits
        idx = {c: next((i for i, h in enumerate(heads) if c in h), None) for c in cols}
        for ri, row in enumerate(t.rows):
            cells = t.cells[ri] if ri < len(t.cells) else []
            item = {}
            for c in cols:
                i = idx[c]
                if i is not None and i < len(row):
                    item[c] = row[i].strip()
            if not any(item.values()):
                continue
            verbatim = " ".join(v for v in item.values() if v)
            boxes = [cells[i] for c in cols if (i := idx[c]) is not None and i < len(cells)]
            items.append({**item, "verbatim": verbatim, "bboxes": boxes,
                          "page_number": t.page_number})
    return items


def _schema_hint(fields: list[dict]) -> str:
    names = ", ".join(f["name"] for f in fields)
    return ('{"<field>": {"value": string|null, "verbatim": string|null, '
            f'"page_number": int|null}}  fields: {names}')


def query(doc: Document, fields: list[dict], pdf_data: bytes | None = None,
          deep: bool | None = None) -> dict:
    """Run extraction. local/pii spans offline, LLM only for llm fields.

    deep=None (default) is auto: the small tier fills gaps and the big tier
    escalates failures whenever a key is present; without a key the call is
    pure keyless. Pass deep=False to force keyless, deep=True to force it.
    """
    if deep is None:
        deep = has_key()
    results: dict[str, dict] = {}
    _offline_pass(doc, fields, results)
    llm_fields = [f for f in fields
                  if f["name"] not in results
                  and (deep or f.get("strategy", "llm") == "llm")]
    _llm_pass(doc, llm_fields, results)
    _backfill(fields, results)
    return finalize(doc, results, pdf_data)


def _offline_pass(doc: Document, fields: list[dict], results: dict) -> None:
    """Keyless strategies: PII sweeps, local sections, tables, span assignment."""
    pending: list[dict] = []
    for f in fields:
        strategy = f.get("strategy", "llm")
        if strategy == "pii" and f.get("pattern"):
            claimed = [m for other in EXCLUDE.get(f["name"], set())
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
                                      "grounded": True, "source": "pii"}
            continue
        if strategy == "local" and f.get("section"):
            stops = [x for x in fields if x.get("section")] or None
            span = find_section(doc.body_text, f, stop_fields=stops, scorer=local.score)
            value = None
            if span:
                value = local.normalize(f.get("normalize"), span, f.get("strip"),
                                                        alternates=f.get("normalize_alt"), clean=f.get("clean"))
            if value is None and f.get("fallback"):
                span = f["fallback"](doc.body_text)
                if span:
                    value = local.normalize(f.get("normalize"), span, f.get("strip"),
                                                            alternates=f.get("normalize_alt"), clean=f.get("clean"))
            if span:
                hit = grounding.locate(span.splitlines()[0], doc.pages) or {}
                results[f["name"]] = {"value": value, "verbatim": span.strip(),
                                      **hit, "grounded": True, "source": "local"}
            continue
        if strategy == "table":
            items = _table_items(doc, f)
            if items:
                first = grounding.locate(items[0]["verbatim"], doc.pages) or {}
                results[f["name"]] = {"value": items, "verbatim": items[0]["verbatim"],
                                      **first, "grounded": True, "source": "table",
                                      "bboxes": [b for it in items for b in it["bboxes"]]}
            continue
        if strategy == "local":
            pending.append(f)

    _assign_spans(doc, pending, results)


def _is_stated(value: str | None, *refs: str | None) -> bool:
    """A grounded extracted date that isn't the start date states the answer.

    Term arithmetic may fill gaps but must not clobber an explicitly stated
    end date (L2 stated pairs: stated beats computed). Unparseable values
    fall through so compute can still try.
    """
    from qleric.primitives import date as _D
    try:
        v = _D.parse_date(value) if value else None
    except Exception:
        return False
    if v is None:
        return False
    for r in refs:
        if not r:
            continue
        try:
            if _D.parse_date(r) == v:
                return False  # merely echoing the start date
        except Exception:
            continue
    return True


def _assign_spans(doc: Document, pending: list[dict], results: dict) -> None:
    """Global best-assignment: highest score claims each span first."""
    if not pending:
        return
    scored: list[tuple[float, str, str]] = []  # (score, field, span)
    for f in pending:
        if f.get("match_first") and f.get("normalize"):
            best = local.find_span(doc.body_text, f.get("anchors", []),
                                   f.get("normalize"), reject=f.get("reject"))
            if best:
                v0 = local.normalize(f.get("normalize"), best, f.get("strip"),
                                                        alternates=f.get("normalize_alt"), clean=f.get("clean"))
                rej = f.get("reject")
                if v0 is not None and not (rej and _re.search(rej, v0, _re.IGNORECASE)):
                    scored.append((TUNE["match_first_score"], f["name"], best, {"match_first"}))
            continue
        for span in local.candidates(doc.body_text):
            if f.get("reject_span") and _re.search(f["reject_span"], span):
                continue  # known trap span (filing metadata): skip before scoring
            s, mechs = _score_span(span, f)
            if s > TUNE["span_threshold"]:
                scored.append((s, f["name"], span, mechs))
    # Stable on score only: ties keep candidate (document) order instead of
    # reverse-lexicographic span text, which systematically preferred
    # lowercased spans (noise artifacts) over capitalized ones.
    scored.sort(key=lambda t: t[0], reverse=True)
    claimed_values: set[str] = set()
    for _, name, span, mechs in scored:
        if name in results:
            continue
        f = next(x for x in pending if x["name"] == name)
        value = local.normalize(f.get("normalize"), span,
                                f.get("strip"),
                                alternates=f.get("normalize_alt"),
                                clean=f.get("clean"))
        if value is None and f.get("resolve"):
            # pronominal reference ("laws thereof"): search backward from
            # the span for the field's own pattern; cite both spans.
            value = local.resolve_reference(doc.body_text, span, f)
            if value is not None:
                hit = grounding.locate(span.splitlines()[0], doc.pages) or {}
                results[name] = {"value": value, "verbatim": span.strip(),
                                 **hit, "grounded": True, "source": "local",
                                 "resolved_reference": True,
                                 "_mechanisms": ["resolve", *sorted(mechs)]}
                claimed_values.add(value)
            continue
        if value is None:
            continue  # anchor matched but no value present (template/placeholder)
        rej = f.get("reject")
        if rej and _re.search(rej, value, _re.IGNORECASE):
            continue  # known trap shape (year range as phone): skip span
        if value in claimed_values and not f.get("share_value"):
            continue  # same value already claimed by a higher scorer
        hit = grounding.locate(span.splitlines()[0], doc.pages) or {}
        results[name] = {"value": value, "verbatim": span.strip(),
                         **hit, "grounded": True, "source": "local",
                         "_mechanisms": sorted(mechs)}
        claimed_values.add(value)
    for f in pending:
        # Computed values (term arithmetic): overrides extraction when it fires
        # (duel-tested); literal perpetuity always wins. Cites the term clause;
        # the start clause is cited via the effective_date result. Flagged computed.
        if f.get("compute") != "term_end":
            continue
        from qleric.primitives import period as _P
        cur = (results.get(f["name"]) or {}).get("value")
        if cur is not None and _re.match(r"(?i)^\s*perpetu\w*\s*$", cur):
            continue  # literal perpetuity beats arithmetic
        start = (results.get("effective_date") or {}).get("value")
        agree = (results.get("agreement_date") or {}).get("value")
        if not start and not agree:
            # Single-field queries lack siblings: mine the recital directly
            # with the agreement pattern (entered into / dated as of).
            from qleric.packs.contract import FIELDS as _CF
            af = next((x for x in _CF if x.get("name") == "agreement_date"), None)
            if af and af.get("normalize"):
                for rm in _re.finditer(r"(?i)(?:entered into|dated|effective)\s+as\s+of\b.{0,80}",
                                       doc.body_text):
                    dm = _re.search(af["normalize"], rm.group(0), _re.IGNORECASE)
                    if dm:
                        agree = dm.group(0)
                        break
        if not start and not agree:
            continue
        if cur is not None and _is_stated(cur, start, agree):
            continue  # a stated end date beats arithmetic; compute only fills gaps
        got = _P.term_end(doc.body_text, start, agree)
        if not got:
            continue
        value, span = got
        hit = grounding.locate(span.splitlines()[0], doc.pages) or {}
        results[f["name"]] = {"value": value, "verbatim": span.strip(),
                             **hit, "grounded": True, "source": "local",
                             "computed": True, "_mechanisms": ["compute"]}


def _score_span(span: str, f: dict) -> tuple[float, set]:
    """Score a span, tracking which mechanisms fired. Pure function for attribution."""
    s = local.score(span, f.get("anchors", []))
    mechs: set = set()
    norm = f.get("normalize")
    pats = ([norm] if norm else []) + list(f.get("normalize_alt") or [])
    hit = next((p for p in pats if _re.search(p, span, _re.IGNORECASE)), None)
    if hit:
        if f.get("value_first"):
            # distinctive shape admits the span; anchors decide rank
            s = max(s, TUNE["value_first_floor"]) + TUNE["value_first_bonus"]
            mechs.add("value_first")
        elif s > TUNE["proximity_floor"]:
            s += TUNE["proximity_boost"]  # anchor-proximate value
            mechs.add("proximity")
    trig = (f.get("resolve") or {}).get("triggers", [])
    if trig and any(_re.search(t, span, _re.IGNORECASE) for t in trig):
        # pronominal reference: admit for backward resolution
        s = max(s, TUNE["span_threshold"] + 1.0)
        mechs.add("resolve_trigger")
    if _re.match(r"\s*\d+\.\s+[A-Z][A-Z \-/&]+", span):
        s += TUNE["heading_bonus"]  # numbered section heading in span
        mechs.add("heading")
    for h in f.get("headings", []):
        if h.lower() in span.lower():
            s += TUNE["headings_bonus"]  # field's own section heading
            mechs.add("headings")
            break
    for pat in f.get("couple", []):
        if _re.search(pat, span, _re.IGNORECASE):
            s += TUNE["couple_bonus"]  # verb+value tight adjacency
            mechs.add("couple")
            break
    for pat in f.get("demote", []):
        if _re.search(pat, span, _re.IGNORECASE):
            s -= TUNE["demote_penalty"]  # decoy context (incorporation/address)
            mechs.add("demote")
            break
    return s, mechs

def _llm_pass(doc: Document, llm_fields: list[dict], results: dict) -> None:
    """Small model first; escalate flagged fields that miss or unground."""
    if not llm_fields:
        return  # keyless local-only; _backfill writes the honest notes
    _run_lm_pass(doc, llm_fields, results, model=None)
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
                                  "source": f.get("strategy", "llm"), "note": note}


def re_words(s: str) -> list[str]:
    return _re.findall(r"[A-Za-z]{4,}", s)


# Pack-specific cleaning hook (CUAD/SEC filing stamps ride in the text as
# "Source: ... 10-K ..." lines). Default preserves current behavior; pass
# clean= to override per call. Generic path owns no pack patterns.
_FILING_SRC = _re.compile(r"(?i)^\s*source\s*:.*\b(10-K|10-Q|8-K|S-1|20-F|485BPOS)\b.*$")


def _clean_filing_lines(t: str) -> str:
    return "\n".join(ln for ln in t.splitlines() if not _FILING_SRC.match(ln))


def _targeted_context(doc: Document, llm_fields: list[dict],
                      budget: int = 12000, clean=None) -> tuple[str, dict]:
    """Clause-targeted retrieval: keyword windows per field, not the full dump.

    Returns (context, stats). Stats ride in meta.retrieval; no module globals,
    so threaded servers can't cross-talk (gunicorn sync workers were safe
    either way, but explicit beats safe-by-accident).
    """
    if clean is None:
        clean = _clean_filing_lines
    windows: list[tuple[float, str, str]] = []  # (score, field, text)
    per_field: dict[str, dict] = {}
    for f in llm_fields:
        keys = f.get("retrieve") or [w for w in re_words(f.get("hint", "")) if len(w) > 3]
        hits = 0
        for page in doc.pages:
            if page.sparse:
                continue
            text = clean(page.text)
            for m in _re.finditer(r".{0,600}(?:" + "|".join(map(_re.escape, keys)) + r").{0,600}",
                                  text, _re.IGNORECASE | _re.DOTALL):
                seg = " ".join(m.group(0).split())
                s = local.score(seg, keys)  # same ranker as span verdicts (raw counts overrank stuffing)
                windows.append((s, f["name"], f"[Page {page.number}] {seg}"))
                hits += 1
        per_field[f["name"]] = {"keys": len(keys), "windows": hits, "_keys": keys}
    windows.sort(reverse=True)
    # Per-key quotas first: every query term deserves representation, so a
    # keyword-stuffed window can't crowd out the only window carrying a rare
    # key. Quota order is field order, then key order — deterministic.
    ordered, _seen = [], set()
    for f in llm_fields:
        for k in per_field[f["name"]].pop("_keys"):
            cands = [w for w in windows
                     if w[1] == f["name"] and k.lower() in w[2].lower()]
            if cands:
                best = max(cands)
                if best[2] not in _seen:
                    _seen.add(best[2])
                    ordered.append(best)
    for w in windows:
        if w[2] not in _seen:
            _seen.add(w[2])
            ordered.append(w)
    out, total, used = [], 0, {}
    for score, name, w in ordered:
        if total + len(w) > budget:
            break
        out.append(w)
        total += len(w)
        used[name] = used.get(name, 0) + 1
    for f in llm_fields:
        if used.get(f["name"], 0) > 0:
            continue
        for page in doc.pages:  # starved field: letterhead zone (bare seller names live here)
            if page.sparse:
                continue
            head = " ".join(clean(page.text).split()[:120])
            out.append(f"[Page {page.number} head] {head}")
            used[f["name"]] = used.get(f["name"], 0) + 1
            break
    for name, st in per_field.items():
        st["sent"] = used.get(name, 0)
    stats = {"budget": budget, "chars": total,
             "fallback": not bool(out), "fields": per_field}
    if not out:  # nothing scored: full doc fallback (capped)
        out = [f"[Page {p.number}]\n{clean(p.text)}" for p in doc.pages if not p.sparse]
        return "\n\n".join(out)[:100_000], stats
    return "\n\n---\n\n".join(out), stats


def _run_lm_pass(doc: Document, llm_fields: list[dict], results: dict,
                 model: str | None = None, tier: str = "small") -> None:
    """Single LLM pass over fields; ground each claim locally. Mutates results."""
    context, stats = _targeted_context(doc, llm_fields)
    results["_retrieval"] = stats  # finalize moves this into meta
    user = "FIELDS:\n" + "\n".join(f"- {f['name']}: {f.get('hint', '')}" for f in llm_fields)
    user += "\n\nDOCUMENT:\n" + context
    try:
        raw = chat(SYSTEM, user[:100_000], _schema_hint(llm_fields), model=model)
    except LMError as e:
        for f in llm_fields:  # keyless: report honestly instead of dropping
            results.setdefault(f["name"], {"value": None, "grounded": False,
                                           "source": f.get("strategy", "llm"),
                                           "note": str(e)})
        return
    for f in llm_fields:
        item = raw.get(f["name"], {}) if isinstance(raw, dict) else {}
        value, verbatim = item.get("value"), item.get("verbatim")
        hit = grounding.locate(verbatim, doc.pages, exact=True) if verbatim else None
        if value and hit:
            results[f["name"]] = {"value": value, "verbatim": verbatim,
                                  **hit, "grounded": True, "source": f"llm-{tier}"}
        else:
            # Unverified guesses never ship as values: grounded or null.
            # The model's verbatim stays for audit; verdicts and downstream
            # consumers only ever see verified claims.
            if tier == "big" and results.get(f["name"], {}).get("grounded"):
                continue  # big never clobbers a verified answer with a guess
            results[f["name"]] = {"value": None, "verbatim": verbatim,
                                  "grounded": False, "source": f"llm-{tier}",
                                  "note": "unverified model output nulled",
                                  "page_number": item.get("page_number")}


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
                        hit = grounding.locate(m, doc.pages)
                        if hit:
                            boxes.extend(highlight.find_bboxes(
                                pdf_data, hit["page_number"], m))
                    r["bboxes"] = boxes
                elif r.get("verbatim"):
                    r["bbox"] = highlight.find_bboxes(
                        pdf_data, r["page_number"], r["verbatim"])
            except Exception:
                pass
    for r in results.values():
        if not (isinstance(r, dict) and r.get("grounded") and r.get("verbatim")):
            continue
        if isinstance(r.get("value"), list):
            continue  # table items carry per-row cites, checked at build
        if not grounding.locate(r["verbatim"], doc.pages):
            r["grounded"] = False  # invariant: no location, no grounding claim
            note = "finalize: verbatim not found in pages"
            r["note"] = f"{r.get('note', '')}; {note}" if r.get("note") else note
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
