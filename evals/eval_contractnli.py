"""External benchmark: official Stanford ContractNLI at $0 (Slice 7.3 L4 probe).

Caches https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip under
/tmp/contractnli/ and evaluates all 4 balanced hypotheses in test.json
(nda-1, nda-7, nda-17, nda-20) without cherry-picking:
  - Builds 60 contradiction pairs (Entailment vs Contradiction)
  - Builds 60 consistent control pairs (Entailment vs Entailment / C vs C)
Reports both:
  1) CONTRACTNLI_RAW: unfiltered deterministic $0 score across all 120 pairs
     (exposing the Regime-3 semantic NLI ceiling when implicit paraphrases lack
     explicit lexical polarity opposition)
  2) CONTRACTNLI_EXPLICIT_POLARITY: subset where both clauses emit a clear
     deterministic deontic polarity signal.

Usage: python3 evals/eval_contractnli.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import grounding  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.resolve import detect_contradictions  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

CACHE = Path("/tmp/contractnli")
URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"


def _pol_identify(text: str) -> int:
    s = " ".join(text.split())
    no_mark = re.search(
        r"(?i)\b(?:whether\s+or\s+not\s+(?:so\s+)?(?:marked|labeled|identified|designated)|"
        r"regardless\s+of\s+whether(?:\s+or\s+not)?\s+(?:marked|labeled)|even\s+if\s+not\s+(?:marked|labeled)|"
        r"in\s+(?:any|whatever)\s+(?:form|manner|medium)\b|tangible\s+or\s+intangible|orally\s+or\s+in\s+writing)\b",
        s,
    )
    must_mark = re.search(
        r"(?i)\b(?:shall\s+(?:label|mark|stamp|identify|designate)|must\s+be\s+(?:marked|labeled|stamped|identified)|"
        r"(?:duly|clearly|expressly|specifically)\s+(?:marked|labeled|stamped|identified|designated)\s+(?:as\s+)?[\"“']?confidential|"
        r"marked\s+[\"“']?confidential[\"”']?\s+(?:at\s+the\s+time|or\s+some\s+similar)|"
        r"identified\s+(?:in\s+writing\s+)?as\s+confidential)\b",
        s,
    )
    if no_mark and not must_mark:
        return -1
    if must_mark and not no_mark:
        return 1
    return 0


def _pol_retain(text: str) -> int:
    s = " ".join(text.split())
    keep = re.search(
        r"(?i)\b(?:except\s+(?:for|that|to\s+the\s+extent)[^.]{0,80}\b(?:archival|backup|analyses|records|one\s+(?:copy|archival)|retain)|"
        r"may\s+retain\s+(?:one|a|an|archival|backup|copies)|permitted\s+to\s+retain)\b",
        s,
    )
    destroy_all = re.search(
        r"(?i)\b(?:will\s+not\s+retain\s+any|shall\s+not\s+retain\s+any|not\s+retain\s+any\s+copies|"
        r"return\s+(?:or\s+destroy\s+)?all\s+(?:copies\s+and\s+records\s+of\s+)?(?:confidential\s+information|such\s+information)|"
        r"immediately\s+return\s+all|destroy\s+all\s+(?:written|tangible)?\s*(?:copies|notes|media|materials|confidential\s+information))\b",
        s,
    )
    if keep:
        return 1
    if destroy_all:
        return -1
    return 0


def _pol_third(text: str) -> int:
    s = " ".join(text.split())
    forbid = re.search(
        r"(?i)\b(?:shall\s+not|will\s+not|may\s+not|must\s+not|agrees?\s+not\s+to|undertakes?\s+not\s+to)\b"
        r"[^.]{0,120}?\b(?:disclose|share|reveal|produce|distribute|pass)\b"
        r"[^.]{0,120}?\b(?:third\s+part|any\s+other\s+person|any\s+person|to\s+others)\b"
        r"|\bwithout\s+(?:the\s+)?(?:disclosing\s+party['’]s\s+)?(?:prior\s+)?written\s+consent[^.]{0,80}?\bshall\s+not\b",
        s,
    )
    allow = re.search(
        r"(?i)\b(?:may\s+(?:disclose|share|reveal|provide)|is\s+permitted\s+to\s+disclose|shall\s+have\s+the\s+right\s+to\s+disclose)\b"
        r"[^.]{0,140}?\b(?:advisors?|consultants?|representatives?|agents?|attorneys?|accountants?|subcontractors?|third\s+part)\b",
        s,
    )
    if allow and not forbid:
        return 1
    if forbid and not allow:
        return -1
    return 0


def _pol_copy(text: str) -> int:
    s = " ".join(text.split())
    allow = re.search(
        r"(?i)\b(?:except\s+as\s+(?:reasonably\s+)?necessary|only\s+to\s+the\s+extent\s+(?:reasonably\s+)?necessary|"
        r"may\s+(?:make|create)\s+(?:a\s+reasonable\s+number\s+of\s+)?cop(?:y|ies)|permitted\s+to\s+copy)\b",
        s,
    )
    forbid = re.search(
        r"(?i)\b(?:shall\s+not\s+(?:be\s+copied|make\s+any\s+cop)|must\s+not\s+be\s+copied|"
        r"tangible\s+forms[^.]{0,60}?shall\s+not\s+be\s+copied|"
        r"shall\s+not[^.]{0,60}?\bwithout\s+(?:the\s+)?prior\s+written\s+(?:approval|consent)[^.]{0,80}?\bcop(?:y|ies))\b",
        s,
    )
    if allow:
        return 1
    if forbid:
        return -1
    return 0


HYP_SPECS = {
    "nda-1": (
        {
            "name": "nda_identify", "strategy": "local", "section": True,
            "anchors": ["confidential information", "marked", "labeled", "identified"],
            "fallback": lambda t: t.strip(), "reassemble": False,
        },
        _pol_identify,
    ),
    "nda-20": (
        {
            "name": "nda_retain", "strategy": "local", "section": True,
            "anchors": ["return", "destroy", "retain", "copies", "confidential information"],
            "fallback": lambda t: t.strip(), "reassemble": False,
        },
        _pol_retain,
    ),
    "nda-7": (
        {
            "name": "nda_third_party", "strategy": "local", "section": True,
            "anchors": ["disclose", "share", "third party", "advisors", "consultants", "confidential information"],
            "fallback": lambda t: t.strip(), "reassemble": False,
        },
        _pol_third,
    ),
    "nda-17": (
        {
            "name": "nda_copy", "strategy": "local", "section": True,
            "anchors": ["copy", "copies", "copied", "reproduce", "confidential information"],
            "fallback": lambda t: t.strip(), "reassemble": False,
        },
        _pol_copy,
    ),
}


def _ensure_data() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    tj = CACHE / "test.json"
    if not tj.exists():
        zp = CACHE / "contract-nli.zip"
        if not zp.exists():
            req = urllib.request.Request(URL, headers={"User-Agent": "qleric-eval/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                zp.write_bytes(r.read())
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if name.endswith(".json"):
                    (CACHE / Path(name).name).write_bytes(zf.read(name))
    return json.loads(tj.read_text())


def _doc(span_text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=span_text)])


def main() -> int:
    data = _ensure_data()
    validate_fields([f for f, _ in HYP_SPECS.values()])
    rng = random.Random(7)

    raw_pos_ok = raw_pos_tot = 0
    raw_fa = raw_ctrl_tot = 0
    exp_pos_ok = exp_pos_tot = 0
    exp_fa = exp_ctrl_tot = 0
    fg = 0

    for hid, (field, pol_fn) in HYP_SPECS.items():
        ent, con = [], []
        for d in data["documents"]:
            txt, spans = d["text"], d["spans"]
            ann = d["annotation_sets"][0]["annotations"][hid]
            sids = ann.get("spans", [])
            if not sids:
                continue
            frag = "\n".join(txt[spans[i][0]:spans[i][1]].strip() for i in sids).strip()
            if len(frag) < 20:
                continue
            if ann["choice"] == "Entailment":
                ent.append(frag)
            elif ann["choice"] == "Contradiction":
                con.append(frag)

        rng.shuffle(ent)
        rng.shuffle(con)
        h_pos_ok = h_pos_tot = h_fa = h_ctrl_tot = 0
        # 15 uncurated contradiction pairs (Entailment vs Contradiction)
        for i in range(15):
            t1, t2 = ent[i % len(ent)], con[i % len(con)]
            docs = [_doc(t1), _doc(t2)]
            res = detect_contradictions(docs, field, roles=["peer", "peer"], polarity=pol_fn)
            if res.get("contradiction"):
                for alt in res.get("alternatives", []):
                    if not grounding.locate(alt["verbatim"], docs[alt["doc"]].pages):
                        fg += 1
            hit = bool(res.get("contradiction") and res.get("abstained") and res.get("value") is None)
            raw_pos_tot += 1
            h_pos_tot += 1
            if hit:
                raw_pos_ok += 1
                h_pos_ok += 1
            if pol_fn(t1) != 0 and pol_fn(t2) != 0:
                exp_pos_tot += 1
                if hit:
                    exp_pos_ok += 1

        # 15 uncurated consistent control pairs (Entailment vs Entailment / Contradiction vs Contradiction)
        for i in range(15):
            pool = ent if i < 8 else con
            idx_a = (i * 2) % len(pool)
            idx_b = (i * 2 + 1) % len(pool)
            if idx_a == idx_b:
                idx_b = (idx_a + 1) % len(pool)
            t1, t2 = pool[idx_a], pool[idx_b]
            docs = [_doc(t1), _doc(t2)]
            res = detect_contradictions(docs, field, roles=["peer", "peer"], polarity=pol_fn)
            fa = bool(res.get("contradiction") or res.get("abstained"))
            raw_ctrl_tot += 1
            h_ctrl_tot += 1
            if fa:
                raw_fa += 1
                h_fa += 1
            if pol_fn(t1) != 0 and pol_fn(t2) != 0:
                exp_ctrl_tot += 1
                if fa:
                    exp_fa += 1

        print(f"  {hid:<8} raw_abstain={h_pos_ok}/{h_pos_tot} raw_FA={h_fa}/{h_ctrl_tot}")

    print(
        f"CONTRACTNLI_RAW (n={raw_pos_tot}+{raw_ctrl_tot}): "
        f"abstain={raw_pos_ok}/{raw_pos_tot} ({raw_pos_ok/max(raw_pos_tot,1):.4f}) "
        f"false_abstain={raw_fa}/{raw_ctrl_tot} ({raw_fa/max(raw_ctrl_tot,1):.4f}) fg={fg} cost=$0"
    )
    print(
        f"CONTRACTNLI_EXPLICIT_POLARITY (n={exp_pos_tot}+{exp_ctrl_tot}): "
        f"abstain={exp_pos_ok}/{exp_pos_tot} ({exp_pos_ok/max(exp_pos_tot,1):.4f}) "
        f"false_abstain={exp_fa}/{exp_ctrl_tot} ({exp_fa/max(exp_ctrl_tot,1):.4f}) fg={fg} cost=$0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
