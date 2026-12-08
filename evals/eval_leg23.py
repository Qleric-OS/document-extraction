"""Leg 23 benchmark suite (CORPUS_PROOF_REPLAY_SUITE): 30 clean + 36 tampered multi-doc bundles at $0.

Run: python3 -u evals/eval_leg23.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import build_corpus_graph, export_corpus_proof, parse, verify_corpus_proof
from qleric.documents import Document, Page
from qleric.resolve import resolve
from qleric.tables.reconcile import reconcile_tables

FEE_FIELD = {
    "name": "monthly_fee",
    "strategy": "local",
    "anchors": ["monthly fee"],
    "normalize": r"Monthly Fee:\s*(\$[0-9,.]+)",
}
CAP_FIELD = {
    "name": "fee_cap",
    "strategy": "local",
    "anchors": ["maximum fee cap"],
    "normalize": r"Maximum Fee Cap:\s*(\$[0-9,.]+)",
}
ABS_FIELD = {
    "name": "missing_clause",
    "strategy": "local",
    "anchors": ["absent keyword"],
    "normalize": r"Absent Keyword:\s*(\w+)",
}


def _html_tbl(preamble: str, headers: list[str], rows: list[list[str]]) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return parse(
        f"<!doctype html><html><body>{preamble}<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></body></html>".encode("utf-8"),
        "html",
    )


def _make_corpus(idx: int, *, with_drift_table: bool = False, with_conflict: bool = False):
    v0 = 1000 + idx * 50
    v1 = v0 + 250
    v2 = v1 + 250
    cap = v2 + 500
    r0 = 800 + idx * 20
    r1 = r0 - 40

    base = Document(format="PDF", pages=[
        Page(number=1, text=(
            f"Master Agreement #{idx}\nDated Jan 10, 2024\n"
            f"1. Pricing\nMonthly Fee: ${v0:,}.00\n"
            f"2. Schedule Citation\nDetails are set forth in Schedule B."
        )),
        Page(number=2, text="3. Operations\nRoutine schedule obligations."),
    ])
    amd1 = Document(format="PDF", pages=[
        Page(number=1, text=f"FIRST AMENDMENT\nDated Jun 1, 2024\n1. Pricing\nMonthly Fee: ${v1:,}.00\n"),
    ])
    amd2_hdr = "SIDE MEMO" if with_conflict else "SECOND AMENDMENT\nDated Nov 1, 2024"
    amd2 = Document(format="PDF", pages=[
        Page(number=1, text=f"{amd2_hdr}\n1. Pricing\nMonthly Fee: ${v2:,}.00\n"),
    ])
    sched_preamble = (
        f"<p>SCHEDULE B</p><p>Financial Summary ($ in millions)</p><p>Maximum Fee Cap: ${cap:,}.00</p>"
        if with_drift_table
        else f"<p>SCHEDULE B</p><p>Note 2 - Restatement ($ in millions)</p><p>Maximum Fee Cap: ${cap:,}.00</p>"
    )
    sched_col = "2024" if with_drift_table else "2024 (As Restated)"
    sched = _html_tbl(
        sched_preamble,
        ["Line Item", sched_col],
        [["Revenue", f"${r1:,}"]],
    )
    tbl_orig = _html_tbl(
        "<p>Baseline Financial Summary ($ in millions)</p>",
        ["Line Item", "2024"],
        [["Revenue", f"${r0:,}"]],
    )
    docs = [
        ("base.pdf", base, "base"),
        ("amd1.pdf", amd1, "amend"),
        ("amd2.pdf", amd2, "peer" if with_conflict else "amend"),
        ("sched_b.html", sched, "attachment"),
    ]
    doc_objs = [base, amd1, amd2, sched]
    doc_ids = ["base.pdf", "amd1.pdf", "amd2.pdf", "sched_b.html"]
    roles = ["base", "amend", "peer" if with_conflict else "amend", "attachment"]
    cg = build_corpus_graph(docs)

    fields = {
        "monthly_fee": resolve(doc_objs, FEE_FIELD, roles=roles, doc_ids=doc_ids, coverage="full", reconcile=True, corpus_graph=cg),
        "fee_cap": resolve(doc_objs, CAP_FIELD, roles=roles, doc_ids=doc_ids, coverage="full", reconcile=True, corpus_graph=cg),
        "missing_clause": resolve(doc_objs, ABS_FIELD, roles=roles, doc_ids=doc_ids, coverage="full", reconcile=True, corpus_graph=cg),
    }
    tbls = reconcile_tables([
        ("base.pdf", tbl_orig, "base"),
        ("sched_b.html", sched, "peer" if with_drift_table else "amend"),
    ])
    # Notice tbl_orig is validated against its own doc set when needed; attach sched-level table or use tbl_orig in docs_tbl
    docs_full = [
        ("base.pdf", base, "base"),
        ("amd1.pdf", amd1, "amend"),
        ("amd2.pdf", amd2, "peer" if with_conflict else "amend"),
        ("sched_b.html", sched, "attachment"),
    ]
    tbl_self = reconcile_tables([("sched_b.html", sched, "amend")]) if not with_drift_table else tbls
    if with_drift_table:
        docs_full = [("base.pdf", tbl_orig, "base"), *docs_full[1:]]
        cg = build_corpus_graph(docs_full)
        fields = {
            "fee_cap": resolve([d[1] for d in docs_full], CAP_FIELD, roles=[d[2] for d in docs_full], doc_ids=[d[0] for d in docs_full], coverage="full", reconcile=True, corpus_graph=cg),
        }
        invs = ()
    else:
        invs = (("le", "monthly_fee", "fee_cap", 0.01),)

    bundle = json.loads(json.dumps(export_corpus_proof(
        docs_full,
        fields,
        corpus_graph=cg,
        tables_reconciliation=tbl_self,
        invariants=invs,
    )))
    return docs_full, bundle, r1


def run_eval() -> int:
    clean_pass = 0
    clean_total = 30
    tamper_caught = 0
    tamper_total = 36
    wall_times: list[float] = []

    clean_bundles = []
    for i in range(clean_total):
        with_drift = (20 <= i < 25)
        with_conflict = (25 <= i < 30)
        docs, bundle, r1 = _make_corpus(i, with_drift_table=with_drift, with_conflict=with_conflict)
        ver = verify_corpus_proof(bundle, docs)
        wall_times.append(ver["wall_ms"])
        want_dec = "NEEDS_REVIEW" if (with_drift or with_conflict) else "VERIFIED"
        if ver["ok"] and bundle["decision"] == want_dec:
            clean_pass += 1
        clean_bundles.append((docs, bundle, r1))

    # 36 tampered bundles (6 per attack family across first 6 clean VERIFIED corpora)
    for k in range(6):
        docs, base_b, _ = clean_bundles[k]

        # Attack 1: Dropped amendment
        ver1 = verify_corpus_proof(base_b, [docs[0], docs[2], docs[3]])
        wall_times.append(ver1["wall_ms"])
        if not ver1["ok"]:
            tamper_caught += 1

        # Attack 2: Reordered docs
        ver2 = verify_corpus_proof(base_b, [docs[0], docs[2], docs[1], docs[3]])
        wall_times.append(ver2["wall_ms"])
        if not ver2["ok"]:
            tamper_caught += 1

        # Attack 3: Swapped exhibit content
        swapped = _html_tbl(
            "<p>SCHEDULE B</p><p>Note 2 - Restatement ($ in millions)</p><p>Maximum Fee Cap: $99,999.00</p>",
            ["Line Item", "2024 (As Restated)"],
            [["Revenue", "$999"]],
        )
        ver3 = verify_corpus_proof(base_b, [docs[0], docs[1], docs[2], ("sched_b.html", swapped, "attachment")])
        wall_times.append(ver3["wall_ms"])
        if not ver3["ok"]:
            tamper_caught += 1

        # Attack 4: Falsified VERIFIED when 1 of 4 docs failed coverage
        b4 = copy.deepcopy(base_b)
        b4["coverage"]["docs"]["amd1.pdf"]["uninspected_pages"] = [1]
        b4["coverage"]["docs"]["amd1.pdf"]["page_states"]["1"] = "UNINSPECTED"
        ver4 = verify_corpus_proof(b4, docs)
        wall_times.append(ver4["wall_ms"])
        if not ver4["ok"]:
            tamper_caught += 1

        # Attack 5: Mutated cross-doc chain value & verbatim
        b5 = copy.deepcopy(base_b)
        if k % 2 == 0:
            b5["fields"]["monthly_fee"]["chain"][0]["value"] = "$7,777.00"
        else:
            b5["fields"]["monthly_fee"]["chain"][1]["verbatim"] = "Monthly Fee: $7,777.00 tampered"
        ver5 = verify_corpus_proof(b5, docs)
        wall_times.append(ver5["wall_ms"])
        if not ver5["ok"]:
            tamper_caught += 1

        # Attack 6: Broken cross-doc invariant OR forged ABSTAIN_CERTIFIED with unresolved gap
        b6 = copy.deepcopy(base_b)
        if k % 2 == 0:
            b6["invariants"] = [["le", "fee_cap", "monthly_fee", 0.01]]
        else:
            b6["corpus_graph"]["unresolved_gaps"].append({
                "kind": "CORPUS_EXTERNAL_GAP",
                "citing_doc_id": "base.pdf",
                "source_node_id": "2",
                "citing_page": 1,
                "citing_verbatim": "Details are set forth in Schedule B.",
                "ref": "Exhibit Z",
                "ref_kind": "exhibit",
                "ref_token": "z",
                "reason": "missing",
            })
        ver6 = verify_corpus_proof(b6, docs)
        wall_times.append(ver6["wall_ms"])
        if not ver6["ok"]:
            tamper_caught += 1

    mean_ms = sum(wall_times) / len(wall_times)
    max_ms = max(wall_times)

    print(f"=== CORPUS_PROOF_REPLAY_SUITE ({clean_total} clean + {tamper_total} tampered, $0 offline) ===")
    print(
        f"  clean={clean_pass}/{clean_total} ({clean_pass/clean_total:.4f}) "
        f"| tamper_catch={tamper_caught}/{tamper_total} ({tamper_caught/tamper_total:.4f}) "
        f"| mean_ms={mean_ms:.2f} | max_ms={max_ms:.2f}"
    )
    ok = clean_pass == clean_total and tamper_caught == tamper_total and mean_ms < 25.0
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_eval())
