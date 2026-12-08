"""Hermetic $0 unit tests for Phase 7 Leg 23: Multi-Doc Cryptographic Corpus Proof Bundles."""
from __future__ import annotations

import copy
import json

from qleric import (
    build_corpus_graph,
    corpus_digest,
    export_corpus_proof,
    parse,
    verify_corpus_proof,
)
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
    "name": "absent_clause",
    "strategy": "local",
    "anchors": ["nonexistent marker"],
    "normalize": r"Nonexistent Marker:\s*(\w+)",
}


def _html_tbl(preamble: str, headers: list[str], rows: list[list[str]]) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = f"<!doctype html><html><body>{preamble}<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></body></html>"
    return parse(html.encode("utf-8"), "html")


def _sample_corpus():
    base = Document(format="PDF", pages=[
        Page(number=1, text=(
            "Master Service Agreement\nDated Jan 10, 2024\n"
            "1. Pricing\nMonthly Fee: $1,000.00\n"
            "2. Cap Reference\nFee cap details are attached in Schedule B."
        )),
        Page(number=2, text="3. General\nStandard operating clauses apply across regions."),
    ])
    amd1 = Document(format="PDF", pages=[
        Page(number=1, text=(
            "FIRST AMENDMENT\nDated Jun 1, 2024\n"
            "1. Pricing\nMonthly Fee: $1,250.00\n"
        )),
    ])
    amd2 = Document(format="PDF", pages=[
        Page(number=1, text=(
            "SECOND AMENDMENT\nDated Nov 1, 2024\n"
            "1. Pricing\nMonthly Fee: $1,500.00\n"
        )),
    ])
    sched_b = _html_tbl(
        "<p>SCHEDULE B</p><p>Note 2 - Restatement ($ in millions)</p><p>Maximum Fee Cap: $2,000.00</p>",
        ["Line Item", "2024 (As Restated)"],
        [["Revenue", "$1,250"]],
    )
    docs = [
        ("base.pdf", base, "base"),
        ("amd1.pdf", amd1, "amend"),
        ("amd2.pdf", amd2, "amend"),
        ("sched_b.html", sched_b, "attachment"),
    ]
    doc_objs = [base, amd1, amd2, sched_b]
    doc_ids = ["base.pdf", "amd1.pdf", "amd2.pdf", "sched_b.html"]
    roles = ["base", "amend", "amend", "attachment"]
    cg = build_corpus_graph(docs)

    fields = {
        "monthly_fee": resolve(
            doc_objs, FEE_FIELD, roles=roles, doc_ids=doc_ids,
            coverage="full", reconcile=True, corpus_graph=cg,
        ),
        "fee_cap": resolve(
            doc_objs, CAP_FIELD, roles=roles, doc_ids=doc_ids,
            coverage="full", reconcile=True, corpus_graph=cg,
        ),
        "absent_clause": resolve(
            doc_objs, ABS_FIELD, roles=roles, doc_ids=doc_ids,
            coverage="full", reconcile=True, corpus_graph=cg,
        ),
    }
    invs = [("le", "monthly_fee", "fee_cap", 0.01)]
    tbl_base = _html_tbl(
        "<p>Summary ($ in millions)</p>",
        ["Line Item", "2024"],
        [["Revenue", "$1,300"]],
    )
    tbls = reconcile_tables([("base.html", tbl_base, "base"), ("sched_b.html", sched_b, "amend")])
    # Use docs matching tbls doc_ids on a separate table check, or attach sched_b single-table check directly
    tbl_single = reconcile_tables([("sched_b.html", sched_b, "amend")])
    bundle = export_corpus_proof(
        docs,
        fields,
        corpus_graph=cg,
        tables_reconciliation=tbl_single,
        invariants=invs,
    )
    return docs, bundle, cg, fields, tbls


class TestCorpusProofBundles:
    def test_clean_export_and_offline_replay_pass(self):
        docs, bundle, _, _, _ = _sample_corpus()
        round_trip = json.loads(json.dumps(bundle))
        assert round_trip["version"] == "2.0"
        assert round_trip["decision"] == "VERIFIED"
        assert len(round_trip["manifest"]) == 4

        ver = verify_corpus_proof(round_trip, docs)
        assert ver["ok"] is True, ver["errors"]
        assert all(ver["checks"].values())
        assert ver["wall_ms"] < 25.0

    def test_tamper_matrix_catches_all_12_vectors(self):
        docs, base_bundle, _, _, _ = _sample_corpus()

        # 1. Dropped amendment from docs
        ver = verify_corpus_proof(base_bundle, [d for d in docs if d[0] != "amd1.pdf"])
        assert ver["ok"] is False and ver["checks"]["manifest"] is False

        # 2. Reordered docs
        ver = verify_corpus_proof(base_bundle, [docs[0], docs[2], docs[1], docs[3]])
        assert ver["ok"] is False and ver["checks"]["manifest"] is False

        # 3. Swapped / mutated exhibit content
        bad_sched = _html_tbl(
            "<p>SCHEDULE B</p><p>Note 2 - Restatement ($ in millions)</p><p>Maximum Fee Cap: $9,000.00</p>",
            ["Line Item", "2024 (As Restated)"],
            [["Revenue", "$1,250"]],
        )
        ver = verify_corpus_proof(base_bundle, [docs[0], docs[1], docs[2], ("sched_b.html", bad_sched, "attachment")])
        assert ver["ok"] is False and ver["checks"]["manifest"] is False

        # 4. Mutated doc role
        ver = verify_corpus_proof(base_bundle, [docs[0], ("amd1.pdf", docs[1][1], "peer"), docs[2], docs[3]])
        assert ver["ok"] is False and ver["checks"]["manifest"] is False

        # 5. Falsified VERIFIED when 1 of 4 docs failed coverage
        b5 = copy.deepcopy(base_bundle)
        b5["coverage"]["docs"]["amd2.pdf"]["budget_exceeded"] = True
        assert verify_corpus_proof(b5, docs)["ok"] is False

        b5b = copy.deepcopy(base_bundle)
        del b5b["coverage"]["docs"]["amd2.pdf"]
        assert verify_corpus_proof(b5b, docs)["ok"] is False

        # 6. Falsified ABSTAIN_CERTIFIED when unresolved CORPUS_EXTERNAL_GAP exists
        b6 = copy.deepcopy(base_bundle)
        b6["corpus_graph"]["unresolved_gaps"].append({
            "kind": "CORPUS_EXTERNAL_GAP",
            "citing_doc_id": "base.pdf",
            "source_node_id": "2",
            "citing_page": 1,
            "citing_verbatim": "Fee cap details are attached in Schedule B.",
            "ref": "Exhibit Z",
            "ref_kind": "exhibit",
            "ref_token": "z",
            "reason": "missing",
        })
        assert verify_corpus_proof(b6, docs)["ok"] is False

        # 7. Mutated cross-doc chain value (earlier amendment mutated while operative kept)
        b7 = copy.deepcopy(base_bundle)
        b7["fields"]["monthly_fee"]["chain"][1]["value"] = "$9,999.00"
        assert verify_corpus_proof(b7, docs)["ok"] is False

        # 8. Mutated cross-doc chain verbatim
        b8 = copy.deepcopy(base_bundle)
        b8["fields"]["monthly_fee"]["chain"][0]["verbatim"] = "Monthly Fee: $999.00 fabricated quote"
        assert verify_corpus_proof(b8, docs)["ok"] is False

        # 9. Mutated operative value against unchanged verbatim
        b9 = copy.deepcopy(base_bundle)
        b9["fields"]["monthly_fee"]["value"] = "$1,999.00"
        assert verify_corpus_proof(b9, docs)["ok"] is False

        # 10. Broken cross-doc invariant while claiming VERIFIED
        b10 = copy.deepcopy(base_bundle)
        b10["invariants"] = [["le", "fee_cap", "monthly_fee", 0.01]]  # $2000 <= $1500 is False!
        assert verify_corpus_proof(b10, docs)["ok"] is False

        # 11. Forged corpus_graph resolved_gaps quote
        b11 = copy.deepcopy(base_bundle)
        b11["corpus_graph"]["resolved_gaps"][0]["target_verbatim"] = "SCHEDULE C NONEXISTENT"
        assert verify_corpus_proof(b11, docs)["ok"] is False

        # 12. Forged UNMOTIVATED_DRIFT table claimed VERIFIED
        b12 = copy.deepcopy(base_bundle)
        b12["tables_reconciliation"]["items"][0]["status"] = "UNMOTIVATED_DRIFT"
        b12["tables_reconciliation"]["items"][0]["grounded"] = False
        b12["tables_reconciliation"]["items"][0]["decision"] = "VERIFIED"
        assert verify_corpus_proof(b12, docs)["ok"] is False

    def test_digest_order_sensitivity(self):
        d1 = corpus_digest([("a.pdf", "base", "111"), ("b.pdf", "amend", "222")])
        d2 = corpus_digest([("b.pdf", "amend", "222"), ("a.pdf", "base", "111")])
        d3 = corpus_digest([("a.pdf", "base", "111"), ("b.pdf", "peer", "222")])
        assert d1 != d2 and d1 != d3 and d2 != d3
