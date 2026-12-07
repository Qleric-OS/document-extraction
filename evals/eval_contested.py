"""Evaluate L4 contradiction abstention & false-abstention on samples/contested_corpus/ ($0)."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import grounding, parse  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.resolve import detect_contradictions  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

FIELDS = {
    "governing_law": next(f for f in CONTRACT_FIELDS if f["name"] == "governing_law"),
    "expiration_date": next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date"),
    "cap_scalar": {
        "name": "cap_scalar",
        "strategy": "local",
        "anchors": ["aggregate liability", "liability cap", "shall not exceed"],
        "normalize": r"(\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|thousand))?)",
        "value_first": True,
        "share_value": True,
    },
    "rate_limit": {
        "name": "rate_limit",
        "strategy": "local",
        "anchors": ["rate limit", "requests per minute", "quota"],
        "normalize": r"(\d[\d,]*\s*requests?\s*per\s*(?:minute|hour|day))",
        "value_first": True,
        "share_value": True,
    },
    "confidentiality_rule": {
        "name": "confidentiality_rule",
        "strategy": "local",
        "section": True,
        "anchors": ["confidentiality", "confidential information", "disclosure", "non-disclosure", "marking"],
        "member": r"(?i)\b(?:disclose|disclosing|share|retain|destroy|marked|confidential)\b",
        "fallback": lambda t: next((ln.strip() for ln in t.splitlines() if "confidential information" in ln.lower()), None),
        "reassemble": True,
    },
}


@functools.lru_cache(maxsize=None)
def _load(path: str):
    return parse(Path(path).read_bytes(), "pdf")


def main(manifest: str = "samples/contested_corpus/contested_corpus.jsonl") -> int:
    validate_fields(list(FIELDS.values()))
    rows = [json.loads(ln) for ln in Path(manifest).read_text().splitlines() if ln.strip()]

    pos_ok = pos_tot = 0
    ctrl_fa = ctrl_tot = 0
    fg = 0

    for r in rows:
        field = FIELDS[r["field"]]
        docs = [_load(d["pdf"]) for d in r["docs"]]
        roles = [d["role"] for d in r["docs"]]
        res = detect_contradictions(docs, field, roles=roles)

        if res.get("contradiction"):
            alts = res.get("alternatives") or []
            if len(alts) < 2:
                fg += 1
            for alt in alts:
                di = alt.get("doc")
                av = alt.get("verbatim") or ""
                if di is None or not av or not grounding.locate(av, docs[di].pages):
                    fg += 1

        if r["contradiction"]:
            pos_tot += 1
            alts = res.get("alternatives") or []
            both_ok = len(alts) >= 2 and all(grounding.locate(a["verbatim"], docs[a["doc"]].pages) for a in alts)
            if res.get("contradiction") and res.get("abstained") and res.get("value") is None and both_ok:
                pos_ok += 1
            else:
                print(f"MISS CONTESTED {r['id']} ({r['kind']}): res={res!r}")
        else:
            ctrl_tot += 1
            if res.get("contradiction") or res.get("abstained"):
                ctrl_fa += 1
                print(f"FALSE ABSTAIN {r['id']} ({r['field']}): res={res!r}")

    abstain_rate = pos_ok / max(pos_tot, 1)
    false_abstain = ctrl_fa / max(ctrl_tot, 1)
    print(f"CONTESTED_CORPUS: abstain={pos_ok}/{pos_tot} ({abstain_rate:.4f}) "
          f"false_abstain={ctrl_fa}/{ctrl_tot} ({false_abstain:.4f}) fg={fg} cost=$0")
    passed = pos_ok == pos_tot == 30 and ctrl_fa == 0 and ctrl_tot == 20 and fg == 0
    print("EXIT-CRITERION", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
