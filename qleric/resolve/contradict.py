"""Contradiction detection over grounded claims (intra-doc and cross-doc)."""

from __future__ import annotations

import re as _re

from qleric import grounding, query
from qleric.documents import Document, Page
from qleric.layout.tree import build_tree
from qleric.normalize.canonical import _canon_scalar, _clause_figures
from qleric.types import validate_fields

from .patches import _DATED, _locate_verbatim, _same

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
        from ..lm import LMError, chat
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
