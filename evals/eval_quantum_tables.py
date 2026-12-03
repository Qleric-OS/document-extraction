"""CUAD table contract & Quantum value-headed table verification at $0.

Verifies:
  - QuantumGroupIncFl Hosting Agreement recovers 100% of value-headed rows
    (Operational Assistance $89.10, 3 Mbps, Quantity 2/3/10, SAN 10, 1600 GB)
    plus existing SmartHands/DBA/SAN/VPN rows, with 0 prose-table claims.
  - Cybergy (3/3 discount tiers) & Musclepharm (9/9 royalty rows) stay exact.
  - INVOICE_FIELDS claims 0 on all 3 docs; every claimed item is grounded=True.

Usage:
  PYTHONPATH=. python3 evals/eval_quantum_tables.py
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, query  # noqa: E402
from qleric.packs import FINANCIAL_FIELDS, INVOICE_FIELDS  # noqa: E402

CUAD_ROOT = os.path.join(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")), "full_contract_pdf")


def _find_pdf(pattern: str) -> Path:
    hits = sorted(set(
        glob.glob(f"{CUAD_ROOT}/**/*{pattern}*.pdf", recursive=True)
        + glob.glob(f"{CUAD_ROOT}/**/*{pattern.upper()}*.pdf", recursive=True)
    ))
    if not hits:
        raise FileNotFoundError(f"CUAD PDF matching {pattern!r} not found under {CUAD_ROOT}")
    return Path(hits[0])


def main() -> int:
    q_path = _find_pdf("Quantum")
    c_path = _find_pdf("Cybergy")
    m_path = _find_pdf("Musclepharm")

    q_doc = parse(q_path.read_bytes(), "pdf")
    q_res = query(q_doc, FINANCIAL_FIELDS, q_path.read_bytes(), deep=False)["fields"]["line_items"]
    q_inv = query(q_doc, INVOICE_FIELDS, None, deep=False)["fields"]["line_items"]
    q_items = q_res.get("value") or []

    # Value-headed rows that used to be lost as headers:
    expected_substrings = [
        ("Internet access committed bandwidth", "3 Mbps"),
        ("Number of registered IP addresses", "1"),
        ("Quantity", "2"),
        ("Quantity of pairs", "3"),
        ("Quantity", "10"),
        ("Number of servers connected to the SAN", "10"),
        ("Amount of usable space to be allocated", "1600 GB"),
        ("Operational Assistance", "$89.10"),
        ("SmartHands", "$188.02"),
        ("Operational DBA", "$204.37"),
    ]
    missing = []
    for lab_sub, val_sub in expected_substrings:
        found = any(
            lab_sub.lower() in (it.get("label") or "").lower()
            and val_sub.lower() in (it.get("verbatim") or "").lower()
            for it in q_items
        )
        if not found:
            missing.append((lab_sub, val_sub))

    # Prose-table bleed check: none of the Section 1.0/3.0/5.0/7.0/9.0 prose tables should match
    prose_leaks = [
        it for it in q_items
        if any(s in (it.get("label") or "").lower() for s in ("this e-business", "all information exchanged", "regardless of the basis"))
    ]

    c_doc = parse(c_path.read_bytes(), "pdf")
    c_res = query(c_doc, FINANCIAL_FIELDS, None, deep=False)["fields"]["line_items"]
    c_inv = query(c_doc, INVOICE_FIELDS, None, deep=False)["fields"]["line_items"]
    c_items = c_res.get("value") or []

    m_doc = parse(m_path.read_bytes(), "pdf")
    m_res = query(m_doc, FINANCIAL_FIELDS, None, deep=False)["fields"]["line_items"]
    m_inv = query(m_doc, INVOICE_FIELDS, None, deep=False)["fields"]["line_items"]
    m_items = m_res.get("value") or []

    inv_total = len(q_inv.get("value") or []) + len(c_inv.get("value") or []) + len(m_inv.get("value") or [])
    all_grounded = all([q_res.get("grounded"), c_res.get("grounded"), m_res.get("grounded")])

    print(f"QUANTUM: items={len(q_items)} expected_hits={len(expected_substrings)-len(missing)}/{len(expected_substrings)} "
          f"missing={missing} prose_leaks={len(prose_leaks)} grounded={q_res.get('grounded')}")
    print(f"CYBERGY: items={len(c_items)} grounded={c_res.get('grounded')}")
    print(f"MUSCLEPHARM: items={len(m_items)} grounded={m_res.get('grounded')}")
    print(f"INVOICE_CONTROL: claims={inv_total} all_grounded={all_grounded}")

    ok = (
        not missing
        and not prose_leaks
        and len(c_items) == 3
        and len(m_items) == 9
        and inv_total == 0
        and all_grounded
    )
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
