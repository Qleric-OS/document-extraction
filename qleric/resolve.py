"""Operative resolution, v2 + cross-doc compute, patches, deltas, and contradiction detection.

Takes documents in precedence order (base first, revisions after) and returns
the operative value for one field plus its derivation chain. Adjacent
duplicate values collapse. Undated conflicting revisions abstain.
Supports section-addressed delete/replace patches, opt-in relative delta hooks
(ComputeHook.apply_delta), and cross-clause/cross-doc contradiction abstention.

Domain-free: sibling field defs arrive via `date_fields` param or the
field's compute hook. This module imports no pack or primitive.
"""
from __future__ import annotations

import re as _re

from qleric import grounding, query
from qleric.documents import Document, Page
from qleric.layout.sentences import _sentences
from qleric.layout.tree import build_tree, find_node_for_span
from qleric.normalize.canonical import _canon_scalar, _clause_figures
from qleric.types import validate_fields

_DATED = _re.compile(r"(?im)^\s*dated\s+.+")

# Section-addressed patch directives (Slice 7.1)
_SEC_KIND = r"(?:Section|Sec\.|Clause|Article|Art\.|Item|Part|Paragraph|Para\.|Rule|§+)"
_SEC_ID = r"([IVXLC]+|\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?(?:\([a-z0-9]+\))*|[A-Z](?:\.\d+)+)"
_SEC_REF = rf"(?:{_SEC_KIND}\s*(?:No\.?\s*)?{_SEC_ID})"
_TRAILING_STOP = r"(?=\s*(?:\n\s*Dated\s+|\n\s*" + _SEC_KIND + r"\s*(?:No\.?\s*)?(?:[IVXLC]+|\d+|[A-Z]\.\d)|\Z))"

_PATCH_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?[^\n.]{{0,80}}?"
    rf"(?:deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    rf"replaced(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"substituted(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"amended\s+and\s+restated(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"(?:amended|revised|modified)(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"now\s+reads)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+as\s+follows)?\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_PATCH_IMP_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*((?:Replace|Revise|Substitute)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"[^\n.]{{0,60}}?(?:with|by|to\s+read(?:\s+as\s+follows)?)\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_REPLACE_CUE_RE = _re.compile(r"(?i)\b(?:replaced|substituted|restated|to\s+read|now\s+reads|in\s+lieu)\b")
_FULL_REPLACE_CUE_RE = _re.compile(
    r"(?i)\b(?:in\s+its\s+entirety|deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    r"replaced|substituted|amended\s+and\s+restated)\b"
)
_PATCH_DELETE_RE = _re.compile(
    rf"(?im)(?<![A-Za-z0-9_])({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s+"
    rf"(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:deleted|removed|repealed|revoked|"
    rf"struck|stricken|omitted|rescinded|voided|eliminated)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+and\s+reserved)?\.?|"
    rf"(?:Delete|Remove|Repeal|Revoke|Strike)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"(?:\s+in\s+its\s+entirety)?\.?|"
    rf"{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s*\[\s*Reserved\s*\])"
)
_SEC_ID_EXTRACT_RE = _re.compile(rf"(?i)^[ \t]*(?:Delete|Remove|Repeal|Revoke|Strike|Replace|Revise|Substitute)?\s*{_SEC_REF}")
_SEC_PREFIX_STRIP_RE = _re.compile(
    r"^(?:part|chapter|article|art\.?|section|sec\.?|clause|item|appendix|schedule|exhibit|paragraph|para\.?|rule|§+)\s*(?:no\.?\s*)?"
)


# Clause polarity cues (domain-free, zero DOMAIN_WORDS)
_DOUBLE_NEG_RE = _re.compile(
    r"(?i)\b(?:not\s+prohibited|no\s+restriction|shall\s+not\s+be\s+restricted|"
    r"no\s+obligation\s+to|need\s+not\s+(?:be\s+)?marked|without\s+necessity\s+of\s+marking)\b"
)
_NEG_POLARITY_RE = _re.compile(
    r"(?i)\b(?:shall\s+not|may\s+not|must\s+not|will\s+not|cannot|can\s+not|never|"
    r"prohibited\s+from|strictly\s+prohibited|forbidden|not\s+permitted|not\s+allowed|"
    r"not\s+authorized|no\s+right\s+to|under\s+no\s+circumstances|expressly\s+excluded|"
    r"is\s+not\s+required|without\s+(?:the\s+)?(?:prior\s+)?written\s+consent|"
    r"only\s+if\s+(?:expressly\s+)?(?:marked|identified|designated|labeled)|"
    r"shall\s+destroy\s+all|shall\s+return\s+or\s+destroy\s+all|refrain\s+from)\b"
)
_POS_POLARITY_RE = _re.compile(
    r"(?i)\b(?:may\s+(?:disclose|share|use|retain|keep|acquire|develop|assign|transfer|provide|copy|make)|"
    r"is\s+permitted\s+to|is\s+allowed\s+to|is\s+authorized\s+to|"
    r"has\s+the\s+right\s+to|shall\s+have\s+the\s+right|entitled\s+to|"
    r"regardless\s+of\s+whether(?:\s+or\s+not)?\s+(?:marked|identified|designated|labeled)|"
    r"whether\s+or\s+not\s+(?:marked|identified|designated|labeled)|"
    r"may\s+retain\s+(?:one|a|an|archival|backup)|"
    r"without\s+restriction|freely\s+assignable)\b"
)


def _same(a: str, b: str) -> bool:
    return " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())


def _canon_sec_id(raw_id: str) -> str:
    s = " ".join((raw_id or "").strip().split()).lower().rstrip(".")
    s = _SEC_PREFIX_STRIP_RE.sub("", s)
    return s.strip().rstrip(".")


def _extract_section_patches(text: str) -> list[dict]:
    """Extract section-addressed replace/replacement-void and delete directives from revision text."""
    patches: list[dict] = []
    seen_spans: list[tuple[int, int]] = []

    def _add_replace(match: _re.Match, is_imp: bool) -> None:
        full_s = match.group(1).strip()
        body = match.group(match.lastindex or 2).strip()
        # Trim trailing Signature / Dated block from captured replacement body
        cut = next((k for k, ln in enumerate(body.splitlines()) if _DATED.match(ln)), None)
        body = "\n".join(body.splitlines()[:cut]).strip()
        m_id = (_re.search(rf"(?i)\b(?:Replace|Revise|Substitute)\s+{_SEC_REF}", full_s) if is_imp
                else _SEC_ID_EXTRACT_RE.match(full_s))
        tid = m_id.group(1) if m_id else ""
        if not tid:
            return
        seen_spans.append(match.span())
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "replace",
            "full_replace": bool(_FULL_REPLACE_CUE_RE.search(full_s)),
            "body": body,
            "verbatim": full_s,
            "start": match.start(),
        })

    for m in _PATCH_REPLACE_RE.finditer(text):
        _add_replace(m, False)
    for m in _PATCH_IMP_REPLACE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        _add_replace(m, True)

    for m in _PATCH_DELETE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        stmt = m.group(0).strip()
        # Check the containing line/sentence to ensure it isn't actually "deleted and replaced"
        ls = max(0, text.rfind("\n", 0, m.start()) + 1)
        le = text.find("\n", m.end())
        line = text[ls:(le if le != -1 else len(text))]
        if _REPLACE_CUE_RE.search(line):
            continue
        m_id = _re.search(rf"(?i){_SEC_REF}", stmt)
        tid = m_id.group(1) if m_id else ""
        if not tid:
            continue
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "delete",
            "full_replace": True,
            "body": "",
            "verbatim": stmt,
            "start": m.start(),
        })
    patches.sort(key=lambda p: p["start"])
    return patches


def _locate_verbatim(verb: str, doc) -> dict | None:
    if not verb:
        return None
    hit = grounding.locate(verb, doc.pages)
    if hit:
        return hit
    lines = [ln.strip() for ln in verb.splitlines() if ln.strip()]
    if len(lines) > 1 and all(grounding.locate(ln, doc.pages) for ln in lines):
        return grounding.locate(lines[0], doc.pages)
    return None


def _clause_polarity(text: str) -> int:
    """Return -1 (prohibitive/restrictive), +1 (permissive/inclusive), or 0 (neutral)."""
    s = " ".join((text or "").split())
    if not s:
        return 0
    if _DOUBLE_NEG_RE.search(s):
        return 1
    neg = _NEG_POLARITY_RE.search(s)
    pos = _POS_POLARITY_RE.search(s)
    if pos and not neg:
        return 1
    if neg and not pos:
        return -1
    if pos and neg:
        # Check which governs main intent when exception clause is embedded
        if _re.search(r"(?i)\b(?:whether\s+or\s+not|regardless\s+of\s+whether|may\s+retain\s+(?:one|a|an|archival|backup))\b", s):
            return 1
        if _re.search(r"(?i)\b(?:shall\s+not|may\s+not|must\s+not|cannot|without\s+(?:the\s+)?(?:prior\s+)?written\s+consent)\b", s):
            return -1
        return 1 if pos.start() < neg.start() else -1
    return 0


def _claims_conflict(c1: dict, c2: dict, *, is_section: bool = False, canonicalize=None, polarity=None) -> bool:
    v1, v2 = str(c1.get("value") or ""), str(c2.get("value") or "")
    if not v1 or not v2:
        return False
    if canonicalize is not None:
        return canonicalize(v1) != canonicalize(v2)
    t1 = str(c1.get("verbatim") or v1)
    t2 = str(c2.get("verbatim") or v2)
    short1 = (not is_section) and len(v1) <= 64 and "\n" not in v1
    short2 = (not is_section) and len(v2) <= 64 and "\n" not in v2
    if short1 and short2:
        k1 = _canon_scalar(v1)
        k2 = _canon_scalar(v2)
        if k1 == k2:
            return False
        if k1[0] == k2[0]:
            return True if k1[0] != "str" else str(k1[1]) != str(k2[1])
        if k1[0] != "str" and k2[0] != "str":
            return True
    # Clause-valued comparison: embedded single-figure clash or opposing polarity
    f1, f2 = _clause_figures(t1), _clause_figures(t2)
    for key in ("money", "dur", "pct"):
        if len(f1[key]) == 1 and len(f2[key]) == 1 and f1[key] != f2[key]:
            return True
    pol_fn = polarity or _clause_polarity
    p1, p2 = pol_fn(t1), pol_fn(t2)
    return p1 != 0 and p2 != 0 and p1 == -p2


def _same_event(a: dict, b: dict) -> bool:
    va, vb = a.get("value"), b.get("value")
    if va is None or vb is None:
        return va is vb and a.get("op") == b.get("op") and a.get("target") == b.get("target")
    return _same(str(va), str(vb))


_HEAD_START_RE = _re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s|[IVXLC]+\.\s|(?:Part|Chapter|Article|Section|Clause|Item|Appendix|Schedule|Exhibit|§))",
    _re.I,
)


def _unfold_wraps(text: str) -> str:
    """Join soft line wraps inside prose while preserving headings and paragraph boundaries."""
    out: list[str] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            out.append("")
            continue
        if out and out[-1] and not out[-1].endswith((".", "!", "?", ":", ";")) and not _HEAD_START_RE.match(s):
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    return "\n".join(out)


def _split_prose_sentences(text: str) -> list[str]:
    parts = _re.split(r"(?<!\d)\.\s+(?=[A-Z0-9])", _unfold_wraps(text))
    return [p.strip(" .") for p in parts if len(p.strip(" .")) > 3]


def _is_qualified_cand(got: dict, field: dict) -> bool:
    if got.get("value") is None or not got.get("grounded"):
        return False
    if got.get("confidence") == "high":
        return True
    verb = (got.get("verbatim") or "").lower()
    excl = {a.lower() for a in (field.get("anchor_exclude") or ())}
    for a in (field.get("anchors") or ()):
        al = (a or "").strip().lower()
        if len(al) >= 5 and al not in excl and _re.search(r"\b" + _re.escape(al) + r"\b", verb):
            return True
    return False


def _section_chunks(doc: Document) -> list[str]:
    """Partition doc into non-overlapping clause/section chunks for multi-claim scan."""
    chunks: list[str] = []
    tree = build_tree(doc)
    stack = [tree]
    while stack:
        node = stack.pop(0)
        if node.id != "root":
            own = _unfold_wraps("\n".join(x for x in (node.title, node.body) if x and x.strip())).strip()
            if own:
                chunks.append(own)
        stack = list(node.children) + stack
    if len(chunks) >= 2:
        expanded: list[str] = []
        for ch in chunks:
            paras = [p.strip() for p in _re.split(r"\n\s*\n+", ch) if len(p.strip()) >= 15]
            expanded.extend(paras if len(paras) >= 2 else [ch])
        return expanded
    # Check visual paragraph gaps on p.blocks when tree has < 2 nodes
    vis_paras: list[str] = []
    for p in doc.pages:
        if p.blocks:
            cur_lines: list[str] = []
            prev_b = None
            for b in p.blocks:
                t = b.text.strip()
                if not t:
                    continue
                gap = (b.bbox[1] - prev_b.bbox[3]) if prev_b is not None else 0.0
                prev_h = max(prev_b.bbox[3] - prev_b.bbox[1], 8.0) if prev_b is not None else 10.0
                if cur_lines and (gap > 0.65 * prev_h or _HEAD_START_RE.match(t)):
                    vis_paras.append(_unfold_wraps("\n".join(cur_lines)))
                    cur_lines = [t]
                else:
                    cur_lines.append(t)
                prev_b = b
            if cur_lines:
                vis_paras.append(_unfold_wraps("\n".join(cur_lines)))
    if len(vis_paras) >= 2:
        return vis_paras
    full = _unfold_wraps("\n".join(p.text for p in doc.pages))
    paras = [p.strip() for p in _re.split(r"\n\s*\n+", full) if len(p.strip()) >= 15]
    if len(paras) >= 2:
        return paras
    sents = _split_prose_sentences(full)
    return sents if len(sents) >= 2 else [full]


_NLI_SYSTEM = (
    "You are a strict logical-consistency judge. Given a TOPIC and two excerpts "
    "(A and B) from co-equal documents:\n"
    "1) If TOPIC states a proposition or rule, classify whether A affirms ('yes'), "
    "negates/forbids ('no'), or does not decide ('unclear') THAT EXACT proposition "
    "— ignore secondary details such as differing day counts, notice windows, or "
    "procedures when both excerpts take the same side on TOPIC. Do the same for B.\n"
    "2) Return verdict='contradiction' ONLY if one excerpt is 'yes' and the other is "
    "'no' on TOPIC, OR (when TOPIC is a general label rather than a proposition) A and "
    "B directly impose mutually exclusive rules on TOPIC. Otherwise return 'consistent'.\n"
    'Return JSON: {"a": "yes"|"no"|"unclear", "b": "yes"|"no"|"unclear", '
    '"verdict": "contradiction"|"consistent"}.'
)


def _llm_nli_comparator(topic: str, text_a: str, text_b: str, *, model: str | None = None) -> str:
    """Pairwise semantic consistency check over already-grounded spans."""
    try:
        from .lm import LMError, chat
    except Exception:
        return "consistent"
    user = f"TOPIC: {topic}\n\nEXCERPT A:\n{text_a[:2500]}\n\nEXCERPT B:\n{text_b[:2500]}"
    try:
        out = chat(
            _NLI_SYSTEM,
            user,
            '{"a": "yes"|"no"|"unclear", "b": "yes"|"no"|"unclear", "verdict": "contradiction"|"consistent"}',
            model=model,
            max_completion=512,
        )
    except (LMError, Exception):
        return "consistent"
    sa = str((out or {}).get("a") or "").strip().lower()
    sb = str((out or {}).get("b") or "").strip().lower()
    if sa in ("yes", "no") and sb in ("yes", "no"):
        return "contradiction" if sa != sb else "consistent"
    verdict = str((out or {}).get("verdict") or "").strip().lower()
    if verdict.startswith(("contradict", "conflict")):
        return "contradiction"
    return "consistent"


def _co_equal_docs(ca: dict, cb: dict) -> bool:
    if ca["doc"] == cb["doc"]:
        return True
    ra = ca["role"] or "peer"
    rb = cb["role"] or "peer"
    if ra.startswith("amend") and rb.startswith("amend"):
        return not ca["dated"] and not cb["dated"]
    if not ra.startswith("amend") and not rb.startswith("amend"):
        return True
    return False


def _exact_cand_span(joined: str, group: list[dict], doc: Document) -> str | None:
    if joined and grounding.locate(joined, doc.pages, exact=True):
        return joined
    for c in sorted(group, key=lambda x: len(x.get("verbatim") or ""), reverse=True):
        vb = c.get("verbatim") or ""
        if vb and grounding.locate(vb, doc.pages, exact=True):
            return vb
        lines = [ln.strip() for ln in vb.splitlines() if len(ln.strip()) >= 12]
        if lines and all(grounding.locate(ln, doc.pages, exact=True) for ln in lines):
            return max(lines, key=len)
    return None


def _contra_out(alts: list, note: str, mechs: list) -> dict:
    return {"value": None, "grounded": False, "abstained": True, "contradiction": True,
            "chain": [], "alternatives": alts, "superseded": [], "note": note, "mechanisms": mechs}


def detect_contradictions(
    docs: list,
    field: dict,
    roles: list[str | None] | None = None,
    *,
    canonicalize=None,
    polarity=None,
    comparator=None,
    deep: bool = False,
    model: str | None = None,
) -> dict:
    """Detect co-equal intra-doc or cross-doc contradictions across high-confidence grounded claims."""
    validate_fields([field])
    if roles is None:
        roles = ["peer"] * len(docs)
    texts = ["\n".join(p.text for p in d.pages) for d in docs]
    dated = [bool(_DATED.search(t)) for t in texts]
    cands: list[dict] = []

    def _add_cand(doc_idx: int, val: str, verb: str) -> None:
        clean_verb = verb.strip()
        if "\n" in clean_verb and not grounding.locate(clean_verb, docs[doc_idx].pages):
            # Collapse duplicated heading/member lines emitted by find_section reassembly
            seen_ln: set[str] = set()
            dedup_lines = []
            for ln in clean_verb.splitlines():
                k = " ".join(ln.lower().split())
                if k and k not in seen_ln:
                    seen_ln.add(k)
                    dedup_lines.append(ln.strip())
            rejoined = "\n".join(dedup_lines).strip()
            if rejoined and grounding.locate(rejoined, docs[doc_idx].pages):
                clean_verb = rejoined
        loc = _locate_verbatim(clean_verb, docs[doc_idx])
        if not loc:
            return
        vn = " ".join(clean_verb.lower().split())
        for existing in cands:
            if existing["doc"] != doc_idx:
                continue
            en = " ".join(existing["verbatim"].lower().split())
            if vn == en or vn in en or en in vn:
                return
        cands.append({
            "doc": doc_idx,
            "role": roles[doc_idx],
            "dated": dated[doc_idx],
            "value": str(val),
            "verbatim": clean_verb,
            "page_number": loc.get("page_number", 1),
        })

    for i, doc in enumerate(docs):
        if i > 0 and roles[i] in ("junk", "unrelated"):
            continue
        doc_cands_before = len(cands)
        chunks = _section_chunks(doc)
        is_sec_field = bool(field.get("section"))
        if len(chunks) >= 2:
            for ch in chunks:
                ch_added = False
                if len(ch) > 120 and not is_sec_field:
                    sents = _split_prose_sentences(ch)
                    if len(sents) >= 2:
                        head = ch.splitlines()[0] if "\n" in ch else ""
                        for sent in sents:
                            probe = f"{head}\n{sent}".strip() if head else sent
                            res_s = query(Document(format=doc.format, pages=[Page(number=1, text=probe)]),
                                          [field], None, deep=False, min_confidence="low")
                            got_s = (res_s["fields"] or {}).get(field["name"]) or {}
                            if _is_qualified_cand(got_s, field):
                                sv = got_s.get("verbatim") or sent
                                if head and _same(sv, head):
                                    continue
                                _add_cand(i, got_s["value"], sv)
                                ch_added = True
                if not ch_added:
                    sub_doc = Document(format=doc.format, pages=[Page(number=1, text=ch)])
                    res_sub = query(sub_doc, [field], None, deep=False, min_confidence="low")
                    got_sub = (res_sub["fields"] or {}).get(field["name"]) or {}
                    if _is_qualified_cand(got_sub, field):
                        verb = got_sub.get("verbatim") or ch
                        _add_cand(i, got_sub["value"], verb)

        if len(cands) == doc_cands_before:
            res_full = query(doc, [field], None, deep=False, min_confidence="low")
            got_full = (res_full["fields"] or {}).get(field["name"]) or {}
            if _is_qualified_cand(got_full, field):
                _add_cand(i, got_full["value"], got_full.get("verbatim") or str(got_full["value"]))

    for idx_a in range(len(cands)):
        for idx_b in range(idx_a + 1, len(cands)):
            ca, cb = cands[idx_a], cands[idx_b]
            if not _co_equal_docs(ca, cb):
                continue
            if _claims_conflict(ca, cb, is_section=bool(field.get("section")), canonicalize=canonicalize, polarity=polarity):
                return _contra_out(
                    [{"doc": ca["doc"], "value": ca["value"], "verbatim": ca["verbatim"], "page_number": ca["page_number"]},
                     {"doc": cb["doc"], "value": cb["value"], "verbatim": cb["verbatim"], "page_number": cb["page_number"]}],
                    "conflicting grounded claims: abstained", ["contradiction-abstain"])

    if comparator is not None or deep:
        cmp_fn = comparator or (lambda topic, a, b: _llm_nli_comparator(topic, a, b, model=model))
        topic = str(field.get("hint") or field.get("name") or "").strip()

        def _is_contra(verdict) -> bool:
            return verdict is True or (
                isinstance(verdict, str) and verdict.strip().lower().startswith(("contradict", "conflict")))

        def _skip_semantic(va: str, vb: str, is_sec: bool) -> bool:
            return _same(va, vb) or ((not is_sec) and len(va) <= 64 and "\n" not in va
                                     and len(vb) <= 64 and "\n" not in vb and _canon_scalar(va) == _canon_scalar(vb))

        if len(docs) >= 2:
            by_doc: dict[int, list[dict]] = {}
            for c in cands:
                by_doc.setdefault(c["doc"], []).append(c)
            doc_ids = sorted(by_doc.keys())
            for ia in range(len(doc_ids)):
                for ib in range(ia + 1, len(doc_ids)):
                    ga = by_doc[doc_ids[ia]]
                    gb = by_doc[doc_ids[ib]]
                    if not _co_equal_docs(ga[0], gb[0]):
                        continue
                    ja = "\n".join(c["verbatim"] for c in ga)
                    jb = "\n".join(c["verbatim"] for c in gb)
                    if _skip_semantic(ja, jb, bool(field.get("section"))):
                        continue
                    exa = _exact_cand_span(ja, ga, docs[ga[0]["doc"]])
                    exb = _exact_cand_span(jb, gb, docs[gb[0]["doc"]])
                    if not exa or not exb:
                        continue
                    if _is_contra(cmp_fn(topic, ja, jb)):
                        return _contra_out(
                            [{"doc": ga[0]["doc"], "value": exa, "verbatim": exa, "page_number": ga[0]["page_number"]},
                             {"doc": gb[0]["doc"], "value": exb, "verbatim": exb, "page_number": gb[0]["page_number"]}],
                            "conflicting grounded claims (semantic): abstained", ["contradiction-abstain", "semantic-nli"])
        else:
            seen_pairs = 0
            for idx_a in range(len(cands)):
                for idx_b in range(idx_a + 1, len(cands)):
                    if seen_pairs >= 10:
                        break
                    ca, cb = cands[idx_a], cands[idx_b]
                    if _skip_semantic(ca["verbatim"], cb["verbatim"], bool(field.get("section"))):
                        continue
                    if not (
                        grounding.locate(ca["verbatim"], docs[ca["doc"]].pages, exact=True)
                        and grounding.locate(cb["verbatim"], docs[cb["doc"]].pages, exact=True)
                    ):
                        continue
                    seen_pairs += 1
                    if _is_contra(cmp_fn(topic, ca["verbatim"], cb["verbatim"])):
                        return _contra_out(
                            [{"doc": ca["doc"], "value": ca["value"], "verbatim": ca["verbatim"], "page_number": ca["page_number"]},
                             {"doc": cb["doc"], "value": cb["value"], "verbatim": cb["verbatim"], "page_number": cb["page_number"]}],
                            "conflicting grounded claims (semantic): abstained", ["contradiction-abstain", "semantic-nli"])

    last = cands[-1] if cands else None
    return {
        "contradiction": False,
        "abstained": False,
        "value": last["value"] if last else None,
        "grounded": bool(last),
        "alternatives": [],
        "candidates": cands,
    }


def resolve(
    docs: list,
    field: dict,
    roles: list[str | None] | None = None,
    date_fields: list[dict] | None = None,
    *,
    detect_contradictions: bool = False,
    comparator=None,
    deep: bool = False,
) -> dict:
    """Resolve the operative value for `field` across `docs` in order.

    Supports section-addressed delete/replace patches, opt-in relative deltas
    (`ComputeHook.apply_delta`), and optional L4 contradiction abstention.
    """
    if roles is None:
        roles = ["base"] + ["amend"] * (len(docs) - 1)
    comp = field.get("compute")
    if date_fields is None:
        date_fields = list(comp.sibling_fields()) if (comp and hasattr(comp, "sibling_fields")) else []
    date_fields = [d for d in date_fields if d.get("name") != field.get("name")]
    validate_fields([field] + date_fields)

    has_meta_fn = comp is not None and callable(getattr(comp, "is_metadata_span", None))
    has_conflict_fn = comp is not None and callable(getattr(comp, "find_conflict", None))
    has_cross_fn = comp is not None and callable(getattr(comp, "compute_cross_doc", None))
    has_echo_fn = comp is not None and callable(getattr(comp, "is_echo", None))
    has_delta_fn = comp is not None and callable(getattr(comp, "apply_delta", None))

    texts = ["\n".join(p.text for p in d.pages) for d in docs]
    qfields = [field] + date_fields
    starts: list[str | None] = []
    hits: list[dict] = []
    active_sec_ids: set[str] = set()
    active_sec_heading = ""

    for i, doc in enumerate(docs):
        res = query(doc, qfields, None, deep=False)
        got = (res["fields"] or {}).get(field["name"]) or {}
        sibs = [((res["fields"] or {}).get(d["name"]) or {}).get("value") for d in date_fields]
        starts.append(next((s for s in sibs if s), None))
        is_dated = bool(_DATED.search(texts[i]))

        direct_ok = False
        if got.get("value") is not None and got.get("grounded"):
            verb = got.get("verbatim") or ""
            if _locate_verbatim(verb, doc) and not (has_meta_fn and comp.is_metadata_span(verb)):
                if i == 0 or (roles[i] or "").startswith("amend"):
                    # If opt-in apply_delta recognizes this span as a relative delta, compose over base
                    if i > 0 and has_delta_fn and hits and hits[-1].get("value") is not None:
                        d_val = comp.apply_delta(str(hits[-1]["value"]), verb)
                        if d_val is not None:
                            direct_ok = True
                            hits.append({
                                "doc": i,
                                "value": d_val,
                                "verbatim": verb,
                                "dated": is_dated,
                                "computed": True,
                                "delta": True,
                                "mechanisms": ["operative-delta"],
                            })
                    if not direct_ok:
                        direct_ok = True
                        hits.append({
                            "doc": i,
                            "value": got["value"],
                            "verbatim": verb,
                            "dated": is_dated,
                            "computed": bool(got.get("computed")),
                            "mechanisms": list(got.get("_mechanisms", [])),
                        })
                        sec_nodes = find_node_for_span(build_tree(docs[i]), verb)
                        if sec_nodes:
                            active_sec_ids = {_canon_sec_id(n.id) for n in sec_nodes}
                            active_sec_heading = sec_nodes[0].title
        if direct_ok or i == 0 or not (roles[i] or "").startswith("amend"):
            continue

        # Slice 7.1: section-addressed delete / replace patches targeting active section IDs
        patched = False
        if active_sec_ids:
            patches = [p for p in _extract_section_patches(texts[i]) if p["canon_id"] in active_sec_ids]
            if patches:
                patch = patches[-1]
                if patch["op"] == "replace" and patch["body"]:
                    # Try raw body first so synthetic heading cannot leak base values
                    body_doc = Document(format=doc.format, pages=[Page(number=1, text=patch["body"])])
                    r_res = query(body_doc, qfields, None, deep=False)
                    r_got = (r_res["fields"] or {}).get(field["name"]) or {}
                    used_heading = False
                    if (r_got.get("value") is None or not r_got.get("grounded")) and active_sec_heading:
                        headed_doc = Document(format=doc.format, pages=[Page(number=1, text=f"{active_sec_heading}\n{patch['body']}")])
                        r_res = query(headed_doc, qfields, None, deep=False)
                        r_got = (r_res["fields"] or {}).get(field["name"]) or {}
                        used_heading = True
                    if r_got.get("value") is not None and r_got.get("grounded"):
                        rverb = (r_got.get("verbatim") or "").strip()
                        if used_heading and active_sec_heading and rverb.lower().startswith(active_sec_heading.lower()):
                            rverb = rverb[len(active_sec_heading):].strip()
                        loc_verb = None
                        for cand_v in (rverb, patch["body"], patch["body"].splitlines()[0].strip(), patch["verbatim"]):
                            if cand_v and _locate_verbatim(cand_v, doc):
                                loc_verb = cand_v
                                break
                        if loc_verb and not (used_heading and not rverb and active_sec_heading and str(r_got["value"]) in active_sec_heading):
                            hits.append({
                                "doc": i,
                                "value": r_got["value"],
                                "verbatim": loc_verb,
                                "dated": is_dated,
                                "computed": bool(r_got.get("computed")),
                                "mechanisms": ["operative-patch-replace"],
                            })
                            patched = True
                if not patched and patch["full_replace"] and _locate_verbatim(patch["verbatim"], doc):
                    op_name = "delete" if patch["op"] == "delete" else "replace-void"
                    mech = "operative-patch-delete" if patch["op"] == "delete" else "operative-patch-void"
                    hits.append({
                        "doc": i,
                        "value": None,
                        "verbatim": patch["verbatim"],
                        "dated": is_dated,
                        "computed": False,
                        "op": op_name,
                        "target": patch["canon_id"],
                        "mechanisms": [mech],
                    })
                    patched = True
        if patched:
            continue

        # Slice 7.2: opt-in relative delta arithmetic hook
        if has_delta_fn and hits and hits[-1].get("value") is not None:
            cur_val = str(hits[-1]["value"])
            for sent in _sentences(texts[i]):
                new_val = comp.apply_delta(cur_val, sent)
                if new_val is not None and _locate_verbatim(sent, doc):
                    hits.append({
                        "doc": i,
                        "value": new_val,
                        "verbatim": sent,
                        "dated": is_dated,
                        "computed": True,
                        "delta": True,
                        "mechanisms": ["operative-delta"],
                    })
                    break

    # Adjacent duplicates collapse; non-adjacent repeats (reverts) keep the full chain.
    deduped = [hits[0]] if hits else []
    for h in hits[1:]:
        if _same_event(h, deduped[-1]):
            continue
        deduped.append(h)
    hits = deduped

    if detect_contradictions:
        cd = globals()["detect_contradictions"](
            docs, field, roles=roles, comparator=comparator, deep=deep
        )
        if cd.get("contradiction"):
            return cd

    if not hits:
        computed = comp.compute_cross_doc(texts, starts, roles) if has_cross_fn else None
        if computed:
            value, cites = computed
            if not all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                return {"value": None, "grounded": False, "chain": [],
                        "superseded": [], "note": "computed but uncitable"}
            chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
            return {"value": value, "grounded": True, "chain": chain,
                    "superseded": [], "note": "computed across docs",
                    "computed": True, "mechanisms": ["operative-computed"]}
        return {"value": None, "grounded": False, "chain": [],
                "superseded": [], "note": "no grounded value in any doc"}

    amend_hits = [h for h in hits if (roles[h["doc"]] or "").startswith("amend")]
    if (len(amend_hits) >= 2 and not _same_event(amend_hits[-1], amend_hits[-2])
            and not amend_hits[-1]["dated"] and not amend_hits[-2]["dated"]):
        earlier, last = amend_hits[-2], amend_hits[-1]
        return {
            "value": None,
            "grounded": False,
            "chain": [],
            "alternatives": [
                {"doc": earlier["doc"], "value": earlier["value"], "verbatim": earlier["verbatim"]},
                {"doc": last["doc"], "value": last["value"], "verbatim": last["verbatim"]},
            ],
            "superseded": [h["value"] for h in hits if h not in (earlier, last) and h.get("value") is not None],
            "note": "conflicting undated amendments: abstained",
            "mechanisms": ["operative-abstain"],
        }

    operative = hits[-1]
    if operative.get("value") is None:
        return {
            "value": None,
            "grounded": False,
            "deleted": True,
            "chain": [{"doc": h["doc"], "value": h["value"], "verbatim": h["verbatim"]} for h in hits],
            "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
            "note": "voided by section patch",
            "mechanisms": list(operative.get("mechanisms", [])),
        }

    if comp and all(h.get("value") is not None for h in hits):
        if has_conflict_fn:
            conflict_alts = comp.find_conflict(texts, roles)
            if conflict_alts:
                return {
                    "value": None,
                    "grounded": False,
                    "chain": [],
                    "alternatives": conflict_alts,
                    "superseded": [h["value"] for h in hits if h.get("value") is not None],
                    "note": "conflicting derived counts: abstained",
                    "mechanisms": ["operative-abstain"],
                }
        if has_cross_fn:
            computed = comp.compute_cross_doc(texts, starts, roles)
            if computed is not None:
                value, cites = computed
                if all(grounding.locate(c["verbatim"], docs[c["doc"]].pages) for c in cites):
                    over = all(h.get("computed") or (has_echo_fn and comp.is_echo(h["value"], starts)) for h in hits)
                    if over:
                        chain = [{"doc": c["doc"], "verbatim": c["verbatim"]} for c in cites]
                        return {
                            "value": value,
                            "grounded": True,
                            "chain": chain,
                            "superseded": list(dict.fromkeys(
                                [h["value"] for h in hits if h["value"] != value]
                            )),
                            "note": "computed across docs",
                            "computed": True,
                            "mechanisms": ["operative-computed"],
                        }

    res_out = {
        "value": operative["value"],
        "grounded": True,
        "chain": [{"doc": h["doc"], "value": h["value"], "verbatim": h["verbatim"]} for h in hits],
        "superseded": [h["value"] for h in hits[:-1] if h.get("value") is not None],
        "mechanisms": (
            list(operative["mechanisms"])
            if any(m.startswith("operative-") for m in operative["mechanisms"])
            else ["operative-latest"] + sorted(operative["mechanisms"])
        ),
    }
    if operative.get("computed") or operative.get("delta"):
        res_out["computed"] = True
    return res_out
