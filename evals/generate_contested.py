"""Generate L4 contradiction & consistent-control corpus (Slice 7.3).

50 seeded born-digital PDF cases:
  - 30 contradictions (10 intra-doc scalar, 10 inter-doc peer scalar, 10 opposing polarity)
  - 20 consistent controls (6 scalar equivalences, 6 same-polarity restatements,
    4 dated amendment supersessions, 4 single-claim controls)

Usage: python3 evals/generate_contested.py
"""
from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import fitz

OUT = Path("samples/contested_corpus")
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261204)


def _pdf(lines: list[str], name: str) -> str:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    for ln in lines:
        for w in (textwrap.wrap(ln, 78) or [""]):
            page.insert_text((72, y), w, fontsize=11)
            y += 16
            if y > 730:
                page = doc.new_page(width=612, height=792)
                y = 72
    p = OUT / name
    doc.save(str(p))
    return str(p)


def main() -> None:
    rows: list[dict] = []

    # --- 10 Intra-doc scalar contradictions ---
    law_pairs = [("New York", "Delaware"), ("California", "Texas"), ("Illinois", "Florida")]
    for i in range(10):
        cid = f"cnt_intra_{i:03d}"
        if i < 4:
            a, b = law_pairs[i % len(law_pairs)]
            txt = [
                "MASTER SERVICES AGREEMENT",
                "4. Governing Law.",
                f"This Agreement is governed by the laws of the State of {a}.",
                "",
                "12. Disputes.",
                f"Notwithstanding Section 4, this Agreement shall be governed by the laws of {b}.",
            ]
            fname = "governing_law"
        elif i < 7:
            v1, v2 = "$2,000,000", "$9,000,000"
            txt = [
                "VENDOR SERVICES AGREEMENT",
                "5. Liability Cap.",
                f"In no event shall aggregate liability exceed {v1}.",
                "",
                "11. Special Indemnity.",
                f"Aggregate liability cap for all claims shall not exceed {v2}.",
            ]
            fname = "cap_scalar"
        else:
            r1, r2 = f"{rng.choice([2000, 5000]):,} requests per minute", f"{rng.choice([12000, 20000]):,} requests per minute"
            txt = [
                "API ADDENDUM",
                "2. Rate Limit.",
                f"Standard API rate limit is {r1}.",
                "",
                "8. Throttling Schedule.",
                f"Authorized API rate limit quota is {r2}.",
            ]
            fname = "rate_limit"
        rows.append({
            "id": cid, "kind": "intra_scalar", "field": fname, "contradiction": True,
            "docs": [{"role": "peer", "pdf": _pdf(txt, f"{cid}.pdf")}],
        })

    # --- 10 Inter-doc peer scalar contradictions ---
    for i in range(10):
        cid = f"cnt_peer_{i:03d}"
        if i < 5:
            d1, d2 = ("December 31, 2025", "June 30, 2027") if i % 2 == 0 else ("March 1, 2024", "November 15, 2026")
            t1 = ["AGREEMENT", "3. Term.", f"This Agreement expires on {d1}."]
            t2 = ["SCHEDULE A", "1. Term Schedule.", f"End of the term date is {d2}."]
            fname = "expiration_date"
        else:
            v1, v2 = f"${i + 1},000,000", f"${i + 10},000,000"
            t1 = ["MASTER AGREEMENT", "7. Limitation of Liability.", f"Aggregate liability shall not exceed {v1}."]
            t2 = ["ORDER FORM EXHIBIT", "4. Liability Cap.", f"Aggregate liability cap shall not exceed {v2}."]
            fname = "cap_scalar"
        rows.append({
            "id": cid, "kind": "peer_scalar", "field": fname, "contradiction": True,
            "docs": [{"role": "peer", "pdf": _pdf(t1, f"{cid}_0.pdf")}, {"role": "peer", "pdf": _pdf(t2, f"{cid}_1.pdf")}],
        })

    # --- 10 Opposing-polarity clause contradictions ---
    pol_pairs = [
        (
            "2. Confidentiality Disclosure.\nReceiving Party may disclose Confidential Information to its affiliates without restriction.",
            "7. Confidentiality Restriction.\nReceiving Party shall not disclose Confidential Information to any affiliate without prior written consent.",
        ),
        (
            "3. Confidentiality Retention.\nReceiving Party may retain one archival copy of Confidential Information after completion.",
            "9. Return or Destruction.\nUpon completion, Receiving Party shall destroy all copies of Confidential Information.",
        ),
        (
            "4. Confidential Marking.\nConfidential Information shall include all technical data regardless of whether marked confidential.",
            "8. Marking Requirement.\nInformation shall constitute Confidential Information only if expressly marked confidential in writing.",
        ),
    ]
    for i in range(10):
        cid = f"cnt_pol_{i:03d}"
        c_pos, c_neg = pol_pairs[i % len(pol_pairs)]
        if i % 2 == 0:
            docs = [{"role": "peer", "pdf": _pdf(c_pos.splitlines() + [""] + c_neg.splitlines(), f"{cid}.pdf")}]
        else:
            docs = [
                {"role": "peer", "pdf": _pdf(c_pos.splitlines(), f"{cid}_0.pdf")},
                {"role": "peer", "pdf": _pdf(c_neg.splitlines(), f"{cid}_1.pdf")},
            ]
        rows.append({"id": cid, "kind": "polarity", "field": "confidentiality_rule", "contradiction": True, "docs": docs})

    # --- 20 Consistent controls (must NOT false-abstain) ---
    for i in range(20):
        cid = f"ctrl_{i:03d}"
        if i < 6:
            # Scalar formatting equivalences
            if i % 2 == 0:
                d1 = ["AGREEMENT", "7. Liability Cap.", "Aggregate liability shall not exceed $5,000,000."]
                d2 = ["EXHIBIT A", "3. Cap.", "Aggregate liability cap shall not exceed $5 million."]
                fname = "cap_scalar"
            else:
                d1 = ["AGREEMENT", "3. Term.", "This Agreement expires on December 31, 2025."]
                d2 = ["SCHEDULE 1", "2. Term.", "End of the term date is 12/31/2025."]
                fname = "expiration_date"
            docs = [{"role": "peer", "pdf": _pdf(d1, f"{cid}_0.pdf")}, {"role": "peer", "pdf": _pdf(d2, f"{cid}_1.pdf")}]
        elif i < 12:
            # Same-polarity restatements
            s1 = "2. Confidentiality Restriction.\nReceiving Party shall not disclose Confidential Information to third parties."
            s2 = "6. Non-Disclosure.\nReceiving Party is prohibited from disclosing Confidential Information externally."
            fname = "confidentiality_rule"
            docs = [{"role": "peer", "pdf": _pdf(s1.splitlines() + [""] + s2.splitlines(), f"{cid}.pdf")}]
        elif i < 16:
            # Dated amendment superseding base (legal supersession, NOT contradiction)
            d1 = ["AGREEMENT", "4. Governing Law.", "Governed by the laws of the State of New York.", "Dated Jan 1, 2022"]
            d2 = ["AMENDMENT NO. 1", "Governed by the laws of Delaware.", "Dated May 10, 2024"]
            fname = "governing_law"
            docs = [{"role": "base", "pdf": _pdf(d1, f"{cid}_base.pdf")}, {"role": "amend", "pdf": _pdf(d2, f"{cid}_amend.pdf")}]
        else:
            # Single-claim control
            d1 = ["SERVICE ADDENDUM", "2. Rate Limit.", "Standard API rate limit is 10,000 requests per minute."]
            fname = "rate_limit"
            docs = [{"role": "peer", "pdf": _pdf(d1, f"{cid}.pdf")}]

        rows.append({"id": cid, "kind": "control", "field": fname, "contradiction": False, "docs": docs})

    manifest = OUT / "contested_corpus.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"Generated {len(rows)} contested/control cases -> {manifest}")


if __name__ == "__main__":
    main()
