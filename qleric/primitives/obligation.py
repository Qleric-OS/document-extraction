"""Obligation primitive: party + modal + action extraction with polarity and conditions.

Pure function over a section span. No LLM, no core changes. Sentence-scoped
grant logic generalizes the termination pack's tested machinery:
a sentence grants iff it names the category verb + a modal and carries
a weak/strong marker (or, for prohibitions, a negated modal), with no
disqualifier unless a strong marker protects it.
"""
from __future__ import annotations

import functools
import re

from qleric.layout.sentences import _sentences  # single source (layout owns text segmentation)


@functools.lru_cache(maxsize=256)
def _re_icase(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


# Closed modal map. Unlisted modals never qualify.
MODALS = {
    "reserves the right to": "may",
    "shall be entitled to": "may",
    "will be entitled to": "may",
    "may be entitled to": "may",
    "is entitled to": "may",
    "is permitted to": "may",
    "has the right to": "may",
    "have the right to": "may",
    "may": "may",
    "can": "may",
    "agrees not to": "shall",
    "agree not to": "shall",
    "is not assignable": "shall",
    "are not assignable": "shall",
    "agrees to": "shall",
    "agree to": "shall",
    "covenants": "shall",
    "undertakes": "shall",
    "shall": "shall",
    "must": "shall",
    "will": "shall",
}
NEGATION = (
    r"not\b|never\b|n't\b|neither\b|\bnor\b|\bno\b|prohibit\w*\s+(from|against)"
    r"|\brefrain\w*\s+from|\bbarred\s+from"
)

_CONDITIONS = (r"if|when|upon|unless|until|provided\s+that|in\s+the\s+event\s+(?:of|that)"
               r"|following|subject\s+to|conditioned\s+upon|contingent\s+(?:upon|on)"
               r"|except\s+(?:where|as|to\s+the\s+extent)|for\s+(?:convenience|cause|any\s+reason|no\s+reason)")

# Weak/strong markers + disqualifiers: frozen TFC-tested tables (blind-proven).
# New entries arrive only via the blind loop, never by invention.
WEAK = (r"convenience|without\s+cause|at\s+its\s+option|sole\s+discretion"
        r"|at\s+any\s+time|for\s+any\s+reason|without\s+reason"
        r"|(?:upon|on|with)\s+(?:\S+\s+){0,4}?(?:days?|months?|years?)'?\s+(?:prior\s+)?written\s+notice|without\s+(?:the\s+payment\s+of\s+any\s+)?penalt\w*")
STRONG = (r"convenience|without\s+cause|for\s+any\s+reason|at\s+(?:its\s+)?will"
          r"|for\s+no\s+reason|without\s+reason")
DISQUALIFY = (r"effects?\s+of\s+terminat|consequences?\s+of|surviv\w*"
              r"|shall\s+not\s+relea|shall\s+not\s+relie|for\s+cause"
              r"|terminat\w+\s+(for|upon).{0,40}?(breach|default)"
              r"|breach.{0,40}?terminat|insolven|deadlock|disagre"
              r"|exercis\w*\s+\w+\s+decision|decision[\s-]making"
                      r"|competent\w*|exclusive\s+rights?|reserved\s+rights?"
                      r"|intellectual\s+property"
                      r"|whether\s+or\s+not|non[-\s]?compet\w*\s+agreement"
              r"|failure\s+to\s+(agree|cure|perform|pay)|cure\s+period"
              r"|shall\s+not\s+be\s+deemed|shall\s+be\s+deemed|construed\s+as"
              r"|interpreted\s+as|\bdefined\s+as|\bdefinition\s+of")

_ADVERBS = {"immediately", "promptly", "forthwith", "duly", "hereby", "thereby"}

# Per-category grant verbs (substring/regex on action+object) and section anchors.
CATEGORIES = {
    "termination": {
        "verbs": r"terminat\w*",
        "anchors": ["termination", "term and termination", "termination rights",
                    "effect of termination", "cancellation"],
        "needs_marker": True,
    },
    "non_compete": {
        "verbs": r"compet\w*|rival\w*|contend\w*|engag\w+.{0,60}?compet\w*"
                   r"|develop\w+.{0,60}?compet\w*|market\w+.{0,60}?compet\w*"
                   r"|sell\w+.{0,60}?compet\w*|carry\s+on.{0,60}?compet\w*",
        "anchors": ["non-compete", "non-competition", "covenant not to compete",
                    "restrictive covenant", "competition"],
        "needs_marker": False,
    },
    "exclusivity": {
        "verbs": r"exclusiv\w*|sole\s+(source|supplier|provider)|single\s+source",
        "anchors": ["exclusivity", "exclusive", "sole source", "single source",
                    "preferred provider"],
        "needs_marker": False,
        # G1: remedies boilerplate is not a commercial-exclusivity grant.
        # Cumulative/substitution phrasing, or sole-and-exclusive remedy
        # caps (warranty/liability remedy limits). Sentence-scoped.
        # G3: explicit denials ("is not exclusive", "does not agree").
        # G4: jurisdiction carve-outs ("exclusive jurisdiction").
        "exclude": r"cumulat\w*|not\s+in\s+substitution|sole\s+and\s+exclusive"
                   r"|does\s+not\s+agree|is\s+not\s+exclusive|no\s+exclusivity\s+granted"
    },
    "no_solicit_customers": {
        "verbs": r"solicit\w*|recruit\w*|poach|hire\s+away",
        "anchors": ["non-solicit", "non-solicitation", "solicit", "customers", "clients"],
        "needs_marker": False,
    },
    "no_solicit_employees": {
        "verbs": r"solicit\w*|recruit\w*|poach|hire\s+away|employ\w*\s+.*away\s+from",
        "anchors": ["non-solicit", "non-solicitation", "solicit", "employees",
                    "personnel", "hire", "recruit"],
        "needs_marker": False,
        "target": r"employ\w*|personnel|\bstaff\b|workforce",
    },
    "license_grant": {
        "verbs": r"licen[sc]e(?!es?\b)|grant\w*\s+.*right|authorized\s+to\s+use",
        "anchors": ["license grant", "license", "authorized use", "grant of rights"],
        "needs_marker": False,
        "exclude": r"reserv\w*|governmental\s+(authoriz|approvals?)|licenses?,\s+permits",
    },
    "most_favored_nation": {
        "verbs": r"most\s+favou?r\w*|no\s+less\s+favou?r\w*|at\s+least\s+as\s+favou?r\w*|more\s+favou?r\w*|equal\s+to\s+or\s+more\s+favou?r|favou?red\s+nation|lowest\s+price|\bMFN\b",
        "anchors": ["most favored nation", "most favored", "MFN", "favored nation",
                    "favored customer", "no less favorable"],
        "needs_marker": False,
        "markers": r"at\s+least\s+as\s+favou?r\w*|more\s+favou?r\w*|no\s+less\s+favou?r\w*|most\s+favou?r\w*|equal\s+to\s+or\s+more\s+favou?r\w*|lowest\s+price",
        "target": r"terms?|provisions?|conditions?|pricing|prices?|rates?|rights?|licen[sc]e|treatment|nation|customer|fees?|charges?|distributo\w*|resell\w*|dealer|partner",
    },
    "anti_assignment": {
        "verbs": r"assign(?!(?:s|ee|or)\b)\w*|delegat\w*|transfer\w*|convey\w*",
        "anchors": ["anti-assignment", "assignment", "assignability", "assign",
                    "successors and assigns", "delegation"],
        "needs_marker": False,
        "unmarked_ok": True,
        "markers": r"consent|approval",
        "exclude": r"(?:inure\s+to\s+the\s+benefit|binding\s+(?:up\s+)?on.{0,60}successors?)(?![^.]*?(?:shall\s+not|may\s+not|neither\b|without\s+consent|consent))|meanings?\s+(as\s+)?assigned\b",
        "target": r"agreement|contract|rights?\b|obligations?|interests?|duties",
    },
    "covenant_not_to_sue": {
        "verbs": r"\b(?:covenant\s+not\s+to\s+sue|sue|sued|suing|lawsuit|contest\w*|challeng\w*|attack\w*|institut\w*\s+(?:any\s+)?(?:suit|action|proceeding)|assert\w*\s+(?:any\s+)?claims?)\b",
        "anchors": ["covenant not to sue", "covenant", "no suits", "not to sue",
                    "no contest", "non-assert"],
        "needs_marker": False,
        "target": r"validity|ownership|title|patent\w*|trademark|marks?\b|intellectual\s+property|\bIP\b|rights?\b|suit|lawsuits?|litigation",
    },
    "non_disparagement": {
        "verbs": r"disparag\w*|defam\w*|libel|slander|derogatory|disparagement",
        "anchors": ["non-disparagement", "non-disparage", "disparagement",
                    "mutual non-disparagement", "defamation"],
        "needs_marker": False,
        "exclude": r"\bus\w*\s+(?:of\s+|the\s+)*(?:licensed|compan\w*|licensor|marks?\b|materials?|name\b|logo|goodwill)\b",
    },
    "cap_on_liability": {
        "verbs": r"liab\w*|responsib\w*|exceed\w*",
        "anchors": ["limitation of liability", "cap on liability", "cap", "liability",
                    "limited liability", "exclusion of damages"],
        "needs_marker": False,
        "markers": r"in\s+no\s+event|no\s+event|shall\s+not\s+be\s+liable|not\s+liable|exceed|cap\s+(?:on|of)?|limited\s+to|capped?\s+at|maximum|uncapped|unlimited",
        "exclude": r"(?:shall|will|must|agrees?\s+to|covenants?\s+to)\s+(?:defend,?\s+)?(?:and\s+)?indemnif\w*|indemnif\w*\s+(?:and\s+)?hold\s+harmless|hold\s+harmless\s+from|reimburs\w*|personal\s+liabilit\w*|power\b.{0,50}?\bbind\b|shall\s+mean\b|means\s+(?:the\s+)?(?:all\s+)?(?:the\s+)?\b|incurred\s+prior\s+to|prior\s+to\s+the\s+date|force\s+majeure|hindered|prevented|beyond\s+(?:its|their|reasonable)\s+control|limited\s+liabilit\w*\s+compan\w*|liabilit\w*\s+compan\w*|no\s+person\s+other\s+than|exceed.{0,40}royalt|royalt.{0,40}exceed",
        "target": r"liabilit\w*|damages?|losses|indemnif\w*|agreement|contract|fees?|amounts?",
    },
    "liquidated_damages": {
        "verbs": r"liquidated\s+damages|as\s+liquidated|liquidated\s+amount|termination\s+payments?|termination\s+fees?|cancellation\s+fees?|payable\s+upon\s+terminat",
        "anchors": ["liquidated damages", "liquidated", "damages", "specific performance"],
        "needs_marker": False,
        "markers": r"liquidated\s+damages|as\s+liquidated|liquidated\s+amount|agree\w*\s+to\s+pay|shall\s+pay|will\s+pay|amount\s+equal\s+to|\bpay\b",
        "target": r"\$|dollar|amount|equal|sum|percent|salary|wages|fees?|damages",
    },
    "insurance": {
        "verbs": r"insurance\b|insured\b|insurer\b",
        "anchors": ["insurance", "insured", "coverage", "policies", "indemnification"],
        "needs_marker": False,
        "markers": r"obtain|maintain|carry|carries|procure|coverage|polic\w*|premium|named\s+insured|additional\s+insured",
        "exclude": r"\b(tax|pension|employment)\s+insurance\b|sett\w*.{0,40}insurance\s+claims?|insurance\s+claims?.{0,40}settl\w*|cooperat\w*.{0,40}insurer|insurer.{0,40}cooperat\w*",
    },

}


def _find_modal(sentence: str) -> tuple[str, str] | None:
    """First closed-set modal in the sentence -> (canonical, matched_text)."""
    for phrase in sorted(MODALS, key=len, reverse=True):
        m = re.search(r"\b" + phrase + r"\b", sentence, re.IGNORECASE)
        if m:
            return MODALS[phrase], m.group(0)
    return None


def _split_grant(sentence: str, modal_text: str) -> tuple[str, str] | None:
    """Split into (pre_modal, post_modal) at the modal occurrence."""
    m = re.search(r"\b" + re.escape(modal_text) + r"\b", sentence, re.IGNORECASE)
    if not m:
        return None
    return sentence[: m.start()].strip(" ,;:"), sentence[m.end():].strip(" ,;:")


def _party_from(pre: str) -> str | None:
    """Subject phrase before the modal: strip section numbers, cap length."""
    pre = re.sub(r"^[\s\d\.\)\(a-z]+\s+", "", pre).strip(" ,;:")
    pre = re.sub(r"\bagree[sd]?\s+(that|to)\b.*$", "", pre, flags=re.IGNORECASE).strip(" ,;:")
    pre = re.sub(r"^(?:that|and|or|but)\b\s*", "", pre, flags=re.I).strip(" ,;:")
    pre = re.sub(r"^(?:during|in|under|throughout)\b[^,]*,\s*", "", pre, flags=re.I).strip(" ,;:")
    if not pre or len(pre.split()) > 12:
        return None
    return pre or None


_PARTY_WORDS = ("either", "neither", "each", "both", "all", "the")


def _passive_party(post: str) -> str | None:
    """'may be terminated by X' -> X (capitalized or a known party word)."""
    m = re.search(r"\bbe\s+\w+ed\b\s+by\s+(.+?)(?:\.|,|;|$)", post)
    if not m:
        return None
    cand = m.group(1).strip(" ,;:")
    if not cand:
        return None
    cand = re.split(r"\s+(?:upon|on|within|after|before|unless|if|when|until)\b", cand, flags=re.I)[0].strip(" ,;:")
    if not cand:
        return None
    if cand[0].isupper() or cand.split()[0].lower() in _PARTY_WORDS:
        return cand
    return None


def _action_object(post: str) -> tuple[str, str | None]:
    """First verb (+adverb skip) is the action; the rest is the object.
    Passive ('be terminated by X') yields the participle; party comes from by-phrase."""
    words = post.split()
    i = 0
    while i < len(words) and words[i].lower().strip(",") in _ADVERBS | {"not", "no", "never", "n't"}:
        i += 1
    if i >= len(words):
        return post, None
    if words[i].lower() == "be" and i + 1 < len(words) and words[i + 1].lower().endswith(("ed", "en")):
        return words[i + 1], None
    verb = words[i]
    rest = " ".join(words[i + 1 :]).strip(" ,;:")
    return verb, (rest or None)


def clean_termination(raw: str | None) -> str | None:
    """TFC verdict via P5: span grants termination-for-convenience, else null.

    Replaces field-level qualify/strong/disqualify for termination_for_convenience.
    Span discovery (headings/anchors/member) is untouched; only the verdict moves here.
    """
    if not raw:
        return None
    obs = find_obligations(raw, "termination")
    return raw if obs else None


def _split_conditions(rest: str) -> tuple[str, list[str]]:
    """Split grant core from trailing condition clauses."""
    parts = re.split(r"(\b(?:" + _CONDITIONS + r")\b)", rest, flags=re.IGNORECASE)
    core = parts[0].strip(" ,;:")
    conds: list[str] = []
    i = 1
    while i < len(parts) - 1:
        conds.append((parts[i] + parts[i + 1]).strip(" ,;:."))
        i += 2
    return core, [c for c in conds if c]


_OCR_WORD_NOISE_RE = re.compile(r"[A-Za-z][015][A-Za-z]|[A-Za-z]{3,}5\b")
_OCR_SKIP_TOK = re.compile(r"^(?:[$€£]?\d|[A-Za-z]-?\d+$|\d+(?:st|nd|rd|th)$|\d+-[A-Za-z]+$)")


def _dehomoglyph_variants(sent: str) -> list[str]:
    """Produce de-homoglyphed sentence variants strictly inside noisy alphabetic words."""
    if not _OCR_WORD_NOISE_RE.search(sent):
        return []
    t_i = str.maketrans({"0": "o", "5": "s", "1": "i"})
    t_l = str.maketrans({"0": "o", "5": "s", "1": "l"})

    def _fold(trans) -> str:
        out = []
        pos = 0
        for m in re.finditer(r"\S+", sent):
            if m.start() > pos:
                out.append(sent[pos:m.start()])
            tok = m.group(0)
            core = tok.strip(".,;:!?()[]{}\"'")
            letters = sum(1 for c in core if c.isalpha())
            if letters >= 2 and not any(c in core for c in "$€£%/") and not _OCR_SKIP_TOK.match(core):
                lead = len(tok) - len(tok.lstrip(".,;:!?()[]{}\"'"))
                trail = len(tok) - len(tok.rstrip(".,;:!?()[]{}\"'"))
                new_core = core.translate(trans)
                out.append(tok[:lead] + new_core + (tok[len(tok) - trail:] if trail else ""))
            else:
                out.append(tok)
            pos = m.end()
        if pos < len(sent):
            out.append(sent[pos:])
        return "".join(out)

    v1 = _fold(t_i)
    v2 = _fold(t_l)
    return [v1] if v1 == v2 else [v1, v2]


def _match_sentence_obligation(sent: str, cfg: dict, *, needs_marker: bool) -> dict | None:
    verb_re = _re_icase(cfg["verbs"])
    if not verb_re.search(sent):
        return None
    if cfg.get("target") and not _re_icase(cfg["target"]).search(sent):
        return None
    if cfg.get("exclude") and _re_icase(cfg["exclude"]).search(sent):
        return None
    found = _find_modal(sent)
    if not found:
        return None
    modal, modal_text = found
    split = _split_grant(sent, modal_text)
    if not split:
        return None
    pre, post = split
    marked_weak = bool(_WEAK_RE.search(sent))
    marked_strong = bool(_STRONG_RE.search(sent))
    negated = bool(_NEGATION_RE.search(sent))
    marked_cat = False
    if cfg.get("markers"):
        vm = verb_re.search(sent)
        window = sent[max(0, vm.start() - 100):vm.end() + 100] if vm else sent
        marked_cat = bool(_re_icase(cfg["markers"]).search(window))
    if needs_marker and not (marked_weak or marked_strong):
        return None
    if not needs_marker and not cfg.get("unmarked_ok") and not (marked_weak or marked_strong or negated or marked_cat):
        return None
    if _DISQUALIFY_RE.search(sent) and not marked_strong:
        return None
    core, conds = _split_conditions(post)
    action, obj = _action_object(core)
    party = _passive_party(post) or _party_from(pre)
    return {
        "party": party,
        "modal": modal,
        "action": action,
        "object": obj,
        "conditions": conds,
        "polarity": "neg" if negated else "pos",
        "verbatim": sent,
    }


def find_obligations(span: str, category: str) -> list[dict]:
    """Extract qualifying obligations for a category from a section span.

    Accept iff a sentence names the category verb + a modal and carries a
    weak/strong marker (or, for prohibitive categories, a negated modal),
    with no disqualifier unless a strong marker protects it. Categories with
    a `target` pattern additionally require the solicitation target class in
    the granting sentence (e.g. employee words for no_solicit_employees, so
    "solicit any Merchants" and "unsolicited e-mail" do not grant).
    Categories with a `markers` pattern accept those as grant markers too
    (e.g. parity phrasing "at least as favorable" for most_favored_nation).
    """
    cfg = CATEGORIES[category]
    needs_marker = cfg.get("needs_marker", True)
    out = []
    sents = _sentences(span) if any(p in span for p in (".", "!", "?")) else [span]
    for sent in sents:
        hit = _match_sentence_obligation(sent, cfg, needs_marker=needs_marker)
        if hit is not None:
            out.append(hit)
            continue
        for variant in _dehomoglyph_variants(sent):
            vhit = _match_sentence_obligation(variant, cfg, needs_marker=needs_marker)
            if vhit is not None:
                vhit["verbatim"] = sent
                out.append(vhit)
                break
    return out


_NEGATED = (r"\bnot\b|\bnever\b|n't\b|\bneither\b|\bnor\b|\bno\b"
             r"|prohibit\w*\s+(?:from|against)|\brefrain\w*\s+from"
             r"|\bbarred\s+from")
_WEAK_RE = re.compile(WEAK, re.IGNORECASE)
_STRONG_RE = re.compile(STRONG, re.IGNORECASE)
_NEGATION_RE = re.compile(NEGATION, re.IGNORECASE)
_DISQUALIFY_RE = re.compile(DISQUALIFY, re.IGNORECASE)
_NEGATED_RE = re.compile(_NEGATED, re.IGNORECASE)


@functools.lru_cache(maxsize=4)
def _cached_sentences(text: str) -> tuple[str, ...]:
    return tuple(_sentences(text))


def find_unheaded(text: str, category: str) -> str | None:
    """Doc-wide fallback: first negated-or-strong sentence with a qualifying grant.

    Only fires when headed-section discovery yields nothing. The negated/strong
    gate is load-bearing: bare weak-marker matches FP at scale (see TFC line-grant
    experiments). Verdict itself is full find_obligations (verb + modal + category
    + disqualify unless strong).
    """
    cfg = CATEGORIES[category]
    needs_marker = cfg.get("needs_marker", True)
    for sent in _cached_sentences(text):
        if not _STRONG_RE.search(sent) and not _NEGATED_RE.search(sent):
            continue
        if _match_sentence_obligation(sent, cfg, needs_marker=needs_marker) is not None:
            return sent
        for variant in _dehomoglyph_variants(sent):
            if _match_sentence_obligation(variant, cfg, needs_marker=needs_marker) is not None:
                return sent
    return None


def verdict_for(category: str):
    """clean-compatible verdict: span if it grants a qualifying obligation, else None.

    Lets section-based fields (find_section for discovery) delegate the verdict
    to P5 while keeping a single shared implementation.
    """
    def verdict(raw: str | None) -> str | None:
        if not raw:
            return None
        return raw if find_obligations(raw, category) else None
    verdict.__name__ = "clean_%s" % category
    return verdict
