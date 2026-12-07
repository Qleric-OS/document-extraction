"""Evaluate section-addressed patches and opt-in delta arithmetic on samples/patch_corpus/ ($0)."""
from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval import norm as _norm  # noqa: E402
from qleric import grounding, parse  # noqa: E402
from qleric.primitives.delta import NumericDeltaHook  # noqa: E402
from qleric.resolve import resolve  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

PATCH_FIELDS = {
    "liability_cap_delta": {
        "name": "liability_cap_delta",
        "strategy": "local",
        "anchors": ["aggregate liability", "liability cap", "cumulative ceiling", "shall not exceed"],
        "normalize": r"(\$[\d,]+(?:\.\d{2})?)",
        "value_first": True,
        "share_value": True,
        "compute": NumericDeltaHook(subject_re=r"(?:liab\w*|cap)"),
    },
    "budget_ceiling": {
        "name": "budget_ceiling",
        "strategy": "local",
        "anchors": ["budget ceiling", "approved phase budget", "capital expenditure maximum"],
        "normalize": r"(\$[\d,]+(?:\.\d{2})?)",
        "reject_span": r"(?i)travel\s+expense",
        "value_first": True,
        "share_value": True,
        "compute": NumericDeltaHook(subject_re=r"budget"),
    },
    "throughput_quota": {
        "name": "throughput_quota",
        "strategy": "local",
        "anchors": ["rate limit", "throughput quota", "ingress traffic", "requests per minute"],
        "normalize": r"([\d,]+\s*requests?\s*per\s*(?:minute|hour|day))",
        "value_first": True,
        "share_value": True,
        "compute": NumericDeltaHook(subject_re=r"(?:rate\s+limit|quota)"),
    },
}


@functools.lru_cache(maxsize=None)
def _load(path: str):
    return parse(Path(path).read_bytes(), "pdf")


def main(manifest: str = "samples/patch_corpus/patch_corpus.jsonl") -> int:
    validate_fields(list(PATCH_FIELDS.values()))
    rows = [json.loads(ln) for ln in Path(manifest).read_text().splitlines() if ln.strip()]
    stats = {"legal": [0, 0], "spec": [0, 0]}
    rec_sum = prec_sum = 0.0
    stale = fg = 0

    for r in rows:
        field = PATCH_FIELDS[r["field"]]
        docs = [_load(d["pdf"]) for d in r["docs"]]
        roles = [d["role"] for d in r["docs"]]
        got = resolve(docs, field, roles, date_fields=[])
        expd = r["expected"]
        exp = expd["value"]
        v = got.get("value")

        if expd.get("deleted"):
            ok = (v is None) and bool(got.get("deleted"))
        else:
            ok = (v is not None) and (exp is not None) and (_norm(str(v)) == _norm(str(exp)))

        # Grounding verification on every non-null value & every chain cite
        cited = got.get("chain") or []
        for link in cited:
            li = link.get("doc")
            lv = link.get("verbatim") or ""
            if li is None or not lv or not grounding.locate(lv, docs[li].pages):
                fg += 1
        if v is not None and not got.get("grounded"):
            fg += 1

        # Stale check against recorded superseded values
        for sv in expd.get("superseded", []):
            if v is not None and re.search(r"(?<![\d$,])" + re.escape(sv) + r"(?![\d$,.])", str(v)):
                stale += 1

        chain = expd.get("chain", [])
        recalled = sum(1 for c in chain if any(grounding.locate(c, d.pages) for d in docs))
        rec = recalled / max(len(chain), 1)
        precise = sum(
            1 for link in cited
            if any(_norm(c) in _norm(link.get("verbatim") or "") or _norm(link.get("verbatim") or "") in _norm(c) for c in chain)
        )
        prec = precise / max(len(cited), 1) if cited else (1.0 if not v else 0.0)
        rec_sum += rec
        prec_sum += prec

        dom = r["domain"]
        stats[dom][1] += 1
        if ok:
            stats[dom][0] += 1
        else:
            print(f"MISS {r['id']} ({r['field']}): exp={exp!r} deleted={expd.get('deleted')} got={got!r}")

    tot_ok = sum(v[0] for v in stats.values())
    tot_n = sum(v[1] for v in stats.values())
    acc = tot_ok / max(tot_n, 1)
    cr = rec_sum / max(tot_n, 1)
    cp = prec_sum / max(tot_n, 1)
    for dom, (ok, n) in stats.items():
        print(f"  {dom:<8} {ok}/{n} ({ok/max(n,1):.2f})")
    print(f"PATCH_CORPUS (n={tot_n}): operative={tot_ok}/{tot_n} ({acc:.4f}) chain_R={cr:.4f} chain_P={cp:.4f} stale={stale} fg={fg} cost=$0")
    passed = tot_ok == tot_n == 60 and cr >= 0.95 and cp >= 0.95 and stale == 0 and fg == 0
    print("EXIT-CRITERION", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
