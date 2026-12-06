"""Generate multi-domain section-patch & delta-arithmetic corpus (Slice 7.1-7.2).

60 seeded born-digital PDF chains across 2 domains:
  - 30 legal amendment chains (section delete, topic-less replace, replace-void,
    multi-hop chains, sibling no-op, opt-in NumericDeltaHook arithmetic)
  - 30 financial/engineering spec change-order chains (budget caps & API quotas)

Usage: python3 evals/generate_patch.py
"""
from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import fitz

OUT = Path("samples/patch_corpus")
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261203)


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

    # --- Domain 1: Legal Amendments (30 chains) ---
    for idx in range(30):
        cid = f"pch_leg_{idx:03d}"
        base_amt = rng.choice(["$2,000,000", "$4,000,000", "$5,000,000", "$8,000,000"])
        base_val_int = int(base_amt.replace("$", "").replace(",", ""))
        base_sent = f"In no event shall aggregate liability exceed {base_amt}."
        sib_sent = "All notices shall be delivered to 100 Harbor Way."
        base_lines = [
            "MASTER COMMERCIAL AGREEMENT",
            "7. LIMITATION OF LIABILITY.",
            "7.1 Consequential Damages. Neither party is liable for lost profits.",
            "7.2 Liability Cap.",
            base_sent,
            "9. Notices.",
            sib_sent,
            "Dated January 10, 2022",
        ]

        kind = idx % 6
        if kind == 0:
            # Section-addressed delete (no topic words in amendment)
            op_line = "Section 7.2 is hereby deleted in its entirety."
            am_lines = ["AMENDMENT NO. 1", "1. Patch.", op_line, "Dated March 15, 2023"]
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(am_lines, f"{cid}_a1.pdf")},
            ]
            exp = {"value": None, "deleted": True, "chain": [base_sent, op_line], "superseded": [base_amt]}
        elif kind == 1:
            # Topic-less deleted-and-replaced section patch
            new_amt = f"${rng.randint(11, 29)},000,000"
            op_line = f"Section 7.2 is hereby deleted in its entirety and replaced with:"
            rep_body = f"The total cumulative ceiling payable by Provider shall not be above {new_amt}."
            am_lines = ["AMENDMENT NO. 1", op_line, rep_body, "Dated April 1, 2023"]
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(am_lines, f"{cid}_a1.pdf")},
            ]
            exp = {"value": new_amt, "deleted": False, "chain": [base_sent, rep_body], "superseded": [base_amt]}
        elif kind == 2:
            # Replace-void (section completely replaced by non-cap operational text)
            op_line = "Section 7.2 is replaced in its entirety by:"
            void_body = "The parties shall hold quarterly engineering sync meetings on Tuesdays."
            am_lines = ["AMENDMENT NO. 1", op_line, void_body, "Dated May 5, 2023"]
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(am_lines, f"{cid}_a1.pdf")},
            ]
            exp = {"value": None, "deleted": True, "chain": [base_sent, op_line], "superseded": [base_amt]}
        elif kind == 3:
            # Sibling section no-op control (Section 9 deleted; Section 7.2 stands)
            sib_line = "Section 9 is hereby deleted in its entirety."
            am_lines = ["AMENDMENT NO. 1", sib_line, "Dated June 20, 2023"]
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(am_lines, f"{cid}_a1.pdf")},
            ]
            exp = {"value": base_amt, "deleted": False, "chain": [base_sent], "superseded": []}
        elif kind == 4:
            # Opt-in relative delta (1-hop or 2-hop)
            d1 = rng.choice([1_000_000, 2_000_000])
            s1 = f"The liability cap is increased by ${d1:,}."
            if idx % 12 == 4:
                s2 = "The liability cap is reduced by $500,000."
                final = base_val_int + d1 - 500_000
                docs = [
                    {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                    {"role": "amend", "pdf": _pdf(["AMENDMENT NO. 1", s1, "Dated July 1, 2023"], f"{cid}_a1.pdf")},
                    {"role": "amend", "pdf": _pdf(["AMENDMENT NO. 2", s2, "Dated Oct 1, 2023"], f"{cid}_a2.pdf")},
                ]
                exp = {"value": f"${final:,}", "deleted": False, "chain": [base_sent, s1, s2],
                       "superseded": [base_amt, f"${base_val_int + d1:,}"], "computed": True}
            else:
                final = base_val_int + d1
                docs = [
                    {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                    {"role": "amend", "pdf": _pdf(["AMENDMENT NO. 1", s1, "Dated July 1, 2023"], f"{cid}_a1.pdf")},
                ]
                exp = {"value": f"${final:,}", "deleted": False, "chain": [base_sent, s1],
                       "superseded": [base_amt], "computed": True}
        else:
            # Multi-hop: Section 7.2 deleted in Amendment 1, then restored with new value in Amendment 2
            new_amt = f"${rng.randint(10, 25)},000,000"
            d_line = "Section 7.2 is hereby removed and repealed."
            r_line = f"Section 7.2 is amended and restated to read: Aggregate liability shall not exceed {new_amt}."
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["AMENDMENT NO. 1", d_line, "Dated Aug 1, 2023"], f"{cid}_a1.pdf")},
                {"role": "amend", "pdf": _pdf(["AMENDMENT NO. 2", r_line, "Dated Nov 1, 2023"], f"{cid}_a2.pdf")},
            ]
            exp = {"value": new_amt, "deleted": False, "chain": [base_sent, d_line, r_line], "superseded": [base_amt]}

        rows.append({"id": cid, "domain": "legal", "field": "liability_cap_delta", "docs": docs, "expected": exp})

    # --- Domain 2: Financial & Spec Change Orders (30 chains) ---
    for idx in range(30):
        cid = f"pch_spc_{idx:03d}"
        use_rate = (idx % 2 == 1)
        if not use_rate:
            field_name = "budget_ceiling"
            base_n = rng.choice([200_000, 400_000, 500_000])
            base_val = f"${base_n:,}"
            base_sent = f"Approved phase budget ceiling is {base_val}."
            base_lines = [
                "CAPITAL ALLOCATION SCHEDULE",
                "Clause 4.1 Budget Ceiling.",
                base_sent,
                "Clause 6.4 Travel Reimbursement.",
                "Travel expense allowance is $5,000.",
                "Dated February 2, 2023",
            ]
            target = "Clause 4.1"
            sib_target = "Clause 6.4"
            new_n = base_n + rng.choice([150_000, 250_000])
            new_val = f"${new_n:,}"
            rep_sent = f"Approved capital expenditure maximum is {new_val}."
            delta_amt = 100_000
            delta_sent = f"Approved phase budget is increased by ${delta_amt:,}."
            delta_val = f"${base_n + delta_amt:,}"
        else:
            field_name = "throughput_quota"
            base_n = rng.choice([4_000, 8_000, 10_000])
            base_val = f"{base_n:,} requests per minute"
            base_sent = f"API rate limit quota is {base_val}."
            base_lines = [
                "SYSTEM SERVICE SPECIFICATION",
                "Item 3.2 Throughput Quota.",
                base_sent,
                "Item 5.1 Logging Retention.",
                "Logs remain archived for 90 days.",
                "Dated March 1, 2023",
            ]
            target = "Item 3.2"
            sib_target = "Item 5.1"
            new_n = base_n + 6_000
            new_val = f"{new_n:,} requests per minute"
            rep_sent = f"Authorized peak ingress traffic is {new_val}."
            delta_pct = 25
            delta_sent = f"API rate limit quota is increased by {delta_pct}%."
            delta_val = f"{int(base_n * 1.25):,} requests per minute"

        kind = idx % 5
        if kind == 0:
            op_line = f"{target} is hereby deleted and omitted."
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["CHANGE ORDER 1", op_line, "Dated June 1, 2023"], f"{cid}_c1.pdf")},
            ]
            exp = {"value": None, "deleted": True, "chain": [base_sent, op_line], "superseded": [base_val]}
        elif kind == 1:
            op_line = f"Replace {target} to read as follows:"
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["CHANGE ORDER 1", op_line, rep_sent, "Dated June 15, 2023"], f"{cid}_c1.pdf")},
            ]
            exp = {"value": new_val, "deleted": False, "chain": [base_sent, rep_sent], "superseded": [base_val]}
        elif kind == 2:
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["CHANGE ORDER 1", delta_sent, "Dated July 10, 2023"], f"{cid}_c1.pdf")},
            ]
            exp = {"value": delta_val, "deleted": False, "chain": [base_sent, delta_sent], "superseded": [base_val], "computed": True}
        elif kind == 3:
            sib_line = f"{sib_target} is hereby revoked in its entirety."
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["CHANGE ORDER 1", sib_line, "Dated Aug 1, 2023"], f"{cid}_c1.pdf")},
            ]
            exp = {"value": base_val, "deleted": False, "chain": [base_sent], "superseded": []}
        else:
            op_line = f"{target} is substituted in its entirety with:"
            void_body = "Vendor provides weekly deployment telemetry summaries."
            docs = [
                {"role": "base", "pdf": _pdf(base_lines, f"{cid}_base.pdf")},
                {"role": "amend", "pdf": _pdf(["CHANGE ORDER 1", op_line, void_body, "Dated Sep 1, 2023"], f"{cid}_c1.pdf")},
            ]
            exp = {"value": None, "deleted": True, "chain": [base_sent, op_line], "superseded": [base_val]}

        rows.append({"id": cid, "domain": "spec", "field": field_name, "docs": docs, "expected": exp})

    manifest = OUT / "patch_corpus.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"Generated {len(rows)} patch chains -> {manifest}")


if __name__ == "__main__":
    main()
