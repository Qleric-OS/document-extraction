"""Fifth-domain versioned corpus: checks the resolver works outside contracts.

Non-legal versioned docs (API rate-limit revisions: base spec + amendments),
exercising `qleric.resolve` byte-unchanged: operative latest, adjacent-collapse,
exhibit masking, dated precedence, undated-conflict abstention. Seeded,
deterministic. No CUAD, no pack vocabulary in the docs.

Regenerate: python3 evals/generate_fifth.py
Run: python3 evals/eval_fifth.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("samples/fifth_corpus")

BASE = """Acme API Specification, version 1.0.
Rate limit: {v0}.
Burst allowance: 50 requests.
All clients must authenticate with an API key.
"""

AMEND_MOVE = """Amendment {n} to Acme API Specification.
The rate limit is increased to {v1}.
All other terms remain unchanged.
"""

AMEND_MOVE_DOWN = """Amendment {n} to Acme API Specification.
The rate limit is reduced to {v1}.
All other terms remain unchanged.
"""

AMEND_NOOP = """Amendment {n} to Acme API Specification.
For clarity, the rate limit remains {v0}.
All other terms remain unchanged.
"""

AMEND_DATED = """Amendment {n} to Acme API Specification.
Dated March 4, 2025.
The rate limit is increased to {v1}.
All other terms remain unchanged.
"""

EXHIBIT = """Exhibit C: historical load test (informational only).
During the 2023 soak test the harness sustained {decoy}.
This exhibit states no operative limit.
"""


def w(name: str, text: str) -> None:
    (OUT / name).write_text(text)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    v0, v1, v2 = "5,000 requests per minute", "10,000 requests per minute", "2,000 requests per minute"

    def docs(*items: tuple[str, str]) -> list[dict]:
        return [{"txt": t, "role": r} for t, r in items]

    # fth_001..004: simple moves with distinct phrasing per row (no template overfit).
    moves = [
        ("The rate limit is increased to {v1}.", v0, v1),
        ("Effective with this amendment, clients may send up to {v1}.", "1,000 requests per hour", "4,000 requests per hour"),
        ("The quota is raised: {v1}.", "500 requests per day", "750 requests per day"),
        ("Rate limit: {v1} (replaces the prior cap).", "2,500 requests per minute", "7,500 requests per minute"),
    ]
    for i, (tmpl, a, b) in enumerate(moves, 1):
        base, amd = f"fth_{i:03d}_base.txt", f"fth_{i:03d}_amd.txt"
        w(base, BASE.format(v0=a))
        w(amd, f"Amendment 1 to Acme API Specification.\n{tmpl.format(v1=b)}\nAll other terms remain unchanged.\n")
        rows.append({"id": f"fth_{i:03d}", "field": "rate_limit", "docs": docs((base, "base"), (amd, "amend")),
                     "moved": True, "expected": {"value": b, "chain": [f"Rate limit: {a}.", tmpl.format(v1=b)],
                                                "superseded": [a]}})
    # fth_005: move down.
    w("fth_005_base.txt", BASE.format(v0=v0))
    w("fth_005_amd.txt", AMEND_MOVE_DOWN.format(n=1, v1=v2))
    rows.append({"id": "fth_005", "field": "rate_limit", "docs": docs(("fth_005_base.txt", "base"), ("fth_005_amd.txt", "amend")),
                 "moved": True, "expected": {"value": v2, "chain": [f"Rate limit: {v0}.", f"The rate limit is reduced to {v2}."],
                                            "superseded": [v0]}})
    # fth_006: no-op restatement (adjacent duplicate collapses to the base link).
    w("fth_006_base.txt", BASE.format(v0=v0))
    w("fth_006_amd.txt", AMEND_NOOP.format(n=1, v0=v0))
    rows.append({"id": "fth_006", "field": "rate_limit", "docs": docs(("fth_006_base.txt", "base"), ("fth_006_amd.txt", "amend")),
                 "moved": False, "expected": {"value": v0, "chain": [f"Rate limit: {v0}."], "superseded": []}})
    # fth_007: three-doc chain, two moves (dated amends: recency decides).
    w("fth_007_base.txt", BASE.format(v0=v0))
    w("fth_007_a1.txt", "Amendment 1 to Acme API Specification.\nDated February 2, 2025.\n"
       + f"The rate limit is increased to {v1}.\nAll other terms remain unchanged.\n")
    w("fth_007_a2.txt", "Amendment 2 to Acme API Specification.\nDated March 3, 2025.\n"
       + "The rate limit is increased to 20,000 requests per minute.\nAll other terms remain unchanged.\n")
    rows.append({"id": "fth_007", "field": "rate_limit",
                 "docs": docs(("fth_007_base.txt", "base"), ("fth_007_a1.txt", "amend"), ("fth_007_a2.txt", "amend")),
                 "moved": True, "expected": {"value": "20,000 requests per minute",
                                            "chain": [f"Rate limit: {v0}.", f"The rate limit is increased to {v1}.",
                                                      "The rate limit is increased to 20,000 requests per minute."],
                                            "superseded": [v0, v1]}})
    # fth_008: exhibit carries a decoy limit; standing masks it.
    w("fth_008_base.txt", BASE.format(v0=v0))
    w("fth_008_ex.txt", EXHIBIT.format(decoy="99,000 requests per minute"))
    w("fth_008_amd.txt", AMEND_MOVE.format(n=1, v1=v1))
    rows.append({"id": "fth_008", "field": "rate_limit",
                 "docs": docs(("fth_008_base.txt", "base"), ("fth_008_ex.txt", "exhibit"), ("fth_008_amd.txt", "amend")),
                 "moved": True, "expected": {"value": v1, "chain": [f"Rate limit: {v0}.", f"The rate limit is increased to {v1}."],
                                            "superseded": [v0]}})
    # fth_009, fth_010: conflicting undated amendments abstain with both cites.
    for i, (a, b) in enumerate([("8,000 requests per minute", "12,000 requests per minute"),
                                ("3,000 requests per hour", "6,000 requests per hour")], 9):
        base, aa, ab = f"fth_{i:03d}_base.txt", f"fth_{i:03d}_a1.txt", f"fth_{i:03d}_a2.txt"
        w(base, BASE.format(v0=v0))
        w(aa, f"Amendment 1 to Acme API Specification.\nThe rate limit is increased to {a}.\n")
        w(ab, f"Amendment 2 to Acme API Specification.\nThe rate limit is increased to {b}.\n")
        rows.append({"id": f"fth_{i:03d}", "field": "rate_limit",
                     "docs": docs((base, "base"), (aa, "amend"), (ab, "amend")),
                     "moved": True, "expected": {"abstain": True,
                                                "chain": [f"The rate limit is increased to {a}.",
                                                          f"The rate limit is increased to {b}."],
                                                "superseded": [v0, a, b]}})
    # fth_011: dated precedence — two disagreeing amends, latest dated wins.
    w("fth_011_base.txt", BASE.format(v0=v0))
    w("fth_011_a1.txt", "Amendment 1 to Acme API Specification.\nThe rate limit is increased to 8,000 requests per minute.\n")
    w("fth_011_a2.txt", AMEND_DATED.format(n=2, v1="12,000 requests per minute"))
    rows.append({"id": "fth_011", "field": "rate_limit",
                 "docs": docs(("fth_011_base.txt", "base"), ("fth_011_a1.txt", "amend"), ("fth_011_a2.txt", "amend")),
                 "moved": True, "expected": {"value": "12,000 requests per minute",
                                            "chain": [f"Rate limit: {v0}.",
                                                      "The rate limit is increased to 8,000 requests per minute.",
                                                      "The rate limit is increased to 12,000 requests per minute."],
                                            "superseded": [v0, "8,000 requests per minute"]}})
    # fth_012: single-doc base (no amendments).
    w("fth_012_base.txt", BASE.format(v0=v0))
    rows.append({"id": "fth_012", "field": "rate_limit", "docs": docs(("fth_012_base.txt", "base")),
                 "moved": False, "expected": {"value": v0, "chain": [f"Rate limit: {v0}."], "superseded": []}})
    # fth_013: lone undated amend that moves (a single undated amend is a move, not a conflict).
    w("fth_013_base.txt", BASE.format(v0=v0))
    w("fth_013_amd.txt", AMEND_MOVE.format(n=1, v1=v1))
    rows.append({"id": "fth_013", "field": "rate_limit", "docs": docs(("fth_013_base.txt", "base"), ("fth_013_amd.txt", "amend")),
                 "moved": True, "expected": {"value": v1, "chain": [f"Rate limit: {v0}.", f"The rate limit is increased to {v1}."],
                                            "superseded": [v0]}})
    with open(OUT / "fifth_corpus.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {OUT}/fifth_corpus.jsonl")


if __name__ == "__main__":
    main()
