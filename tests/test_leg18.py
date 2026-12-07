"""Leg 18 hermetic tests: override precedence vs co-equal conflict, $0 invariants,
Decision Gates, and portable export_proof / $0 offline verify_proof replay.
"""
from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

import qleric.core as core
from qleric import export_proof, query, verify_proof, verify_result
from qleric.coverage import CERTIFIED_ABSENT
from qleric.documents import Document, Page
from qleric.verify import (
    ABSTAIN_CERTIFIED,
    NEEDS_REVIEW,
    VERIFIED,
    VERIFIED_FAST,
    check_invariants,
    doc_digest,
    reconcile_candidates,
)


class TestLeg18OverrideAndConflict(unittest.TestCase):
    def test_buried_active_override_resolves_deterministically(self):
        pages = [
            Page(
                number=1,
                text=(
                    "Section 2.1 Liability Cap.\n"
                    "Except as adjusted below, the aggregate liability cap is $500,000.\n"
                ),
            ),
            *[
                Page(number=i, text=f"Section {i}.1 Operational Clauses.\nRoutine records for period {i}.")
                for i in range(2, 18)
            ],
            Page(
                number=18,
                text=(
                    "Section 18.4 Special Liability Schedule.\n"
                    "Notwithstanding Section 2.1, the aggregate liability cap is $2,500,000.\n"
                ),
            ),
        ]
        doc = Document(format="TXT", pages=pages)
        field = {
            "name": "cap_amount",
            "strategy": "local",
            "hint": "aggregate liability cap",
            "anchors": ["liability cap", "aggregate liability cap"],
            "normalize": r"(\$[\d,]+(?:\.\d+)?)",
        }
        res = query(doc, [field], deep=False, coverage="full", reconcile=True)
        fc = res["fields"]["cap_amount"]
        self.assertTrue(fc["grounded"])
        self.assertEqual(fc["value"], "$2,500,000")
        self.assertTrue(fc.get("override_resolved"))
        self.assertEqual(fc.get("superseded"), ["$500,000"])
        self.assertEqual(len(fc.get("chain") or []), 2)
        self.assertEqual(fc["decision"], VERIFIED)
        self.assertEqual(res["meta"]["decision"], VERIFIED)

        bundle = export_proof(res, doc)
        v = verify_proof(bundle, doc)
        self.assertTrue(v["ok"], v["errors"])

    def test_deferral_override_subject_to_schedule_resolves(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 3.1 Notice Window.\n"
                        "Subject to Schedule B, either side gives notice at least 30 days ahead.\n"
                    ),
                ),
                Page(
                    number=2,
                    text=(
                        "Schedule B Adjusted Timing.\n"
                        "For institutional accounts, either side gives notice at least 90 days ahead.\n"
                    ),
                ),
            ],
        )
        field = {
            "name": "notice_period",
            "strategy": "local",
            "hint": "notice days",
            "anchors": ["gives notice", "notice at least"],
            "value_first": True,
            "normalize": r"(\b\d+\s+days\b)",
        }
        res = query(doc, [field], deep=False, coverage="full", reconcile=True)
        fc = res["fields"]["notice_period"]
        self.assertTrue(fc["grounded"])
        self.assertEqual(fc["value"], "90 days")
        self.assertTrue(fc.get("override_resolved"))
        self.assertEqual(fc["decision"], VERIFIED)

    def test_global_override_supersedes_earlier_section(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(number=1, text="Section 1.2 Standard Fee.\nThe annual maintenance fee is $10,000.\n"),
                Page(
                    number=2,
                    text=(
                        "Section 9.9 Precedence Rider.\n"
                        "Notwithstanding anything else to the contrary herein, the annual maintenance fee is $18,000.\n"
                    ),
                ),
            ],
        )
        field = {
            "name": "maint_fee",
            "strategy": "local",
            "hint": "annual maintenance fee",
            "anchors": ["annual maintenance fee", "maintenance fee is"],
            "value_first": True,
            "couple": ["maintenance fee"],
            "normalize": r"(\$[\d,]+)",
        }
        res = query(doc, [field], deep=False, coverage="full", reconcile=True)
        fc = res["fields"]["maint_fee"]
        self.assertEqual(fc["value"], "$18,000")
        self.assertTrue(fc["grounded"])
        self.assertEqual(fc["decision"], VERIFIED)

    def test_coequal_conflict_fails_closed_to_needs_review_with_alternatives(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(number=1, text="Section 1.1 Terms.\nThe initial fee cap is $100,000 per year.\n"),
                Page(number=2, text="Section 5.4 Summary.\nThe initial fee cap is $250,000 per year.\n"),
            ],
        )
        field = {
            "name": "fee_cap",
            "strategy": "local",
            "hint": "initial fee cap",
            "anchors": ["initial fee cap", "fee cap is"],
            "value_first": True,
            "couple": ["fee cap"],
            "normalize": r"(\$[\d,]+)",
        }
        res = query(doc, [field], deep=False, coverage="full", reconcile=True)
        fc = res["fields"]["fee_cap"]
        self.assertIsNone(fc["value"])
        self.assertFalse(fc["grounded"])
        self.assertTrue(fc["conflict"])
        self.assertEqual(len(fc["alternatives"]), 2)
        self.assertEqual(fc["decision"], NEEDS_REVIEW)
        self.assertEqual(res["meta"]["decision"], NEEDS_REVIEW)
        self.assertIn("fee_cap", res["meta"]["review"]["conflict_fields"])

        bundle = export_proof(res, doc)
        v = verify_proof(bundle, doc)
        self.assertTrue(v["ok"], v["errors"])

    def test_consistent_equivalent_claims_collapse_without_false_alarm(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(number=1, text="Section 1.1 Main.\nTotal limit equals $1,000,000.\n"),
                Page(number=2, text="Section 4.2 Restatement.\nTotal limit equals $1 million.\n"),
            ],
        )
        field = {"name": "limit", "strategy": "local", "hint": "limit"}
        rec = reconcile_candidates(
            doc,
            field,
            [
                {"value": "$1,000,000", "verbatim": "Total limit equals $1,000,000.", "page_number": 1},
                {"value": "$1 million", "verbatim": "Total limit equals $1 million.", "page_number": 2},
            ],
        )
        self.assertFalse(rec["conflict"])
        self.assertEqual(rec["status"], "consistent")

    def test_mutual_override_cycle_abstains_safely(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(number=1, text="Section 1.1 Alpha.\nNotwithstanding Section 2.1, limit is $100,000.\n"),
                Page(number=2, text="Section 2.1 Beta.\nNotwithstanding Section 1.1, limit is $200,000.\n"),
            ],
        )
        rec = reconcile_candidates(
            doc,
            {"name": "limit"},
            [
                {"value": "$100,000", "verbatim": "Notwithstanding Section 2.1, limit is $100,000.", "page_number": 1},
                {"value": "$200,000", "verbatim": "Notwithstanding Section 1.1, limit is $200,000.", "page_number": 2},
            ],
        )
        self.assertTrue(rec["conflict"])
        self.assertIsNone(rec["value"])
        self.assertEqual(len(rec["alternatives"]), 2)

    def test_coverage_full_reconcile_multi_claim_llm_mock(self):
        pages = [
            Page(number=1, text="Section 2.1 Standard Holdback.\nStandard holdback rate is 10 percent.\n"),
            Page(number=2, text="Section 7.3 Rider.\nNotwithstanding Section 2.1, holdback rate is 15 percent.\n"),
        ]
        doc = Document(format="TXT", pages=pages)
        field = {
            "name": "holdback_rate",
            "strategy": "llm",
            "hint": "holdback percentage rate",
            "retrieve": ["holdback", "rate"],
        }

        def fake_chat(sys_p, usr_p, hint_p, model=None, max_completion=None):
            if "high-recall document scanner" in sys_p:
                return {"hits": {"holdback_rate": ["B1", "B2"]}}
            return {
                "holdback_rate": {
                    "claims": [
                        {"verbatim": "Standard holdback rate is 10 percent.", "value": "10%"},
                        {"verbatim": "Notwithstanding Section 2.1, holdback rate is 15 percent.", "value": "15%"},
                    ]
                }
            }

        with patch.object(core, "chat", side_effect=fake_chat):
            res = query(doc, [field], deep=True, coverage="full", reconcile=True)

        fc = res["fields"]["holdback_rate"]
        self.assertTrue(fc["grounded"])
        self.assertEqual(fc["value"], "15%")
        self.assertTrue(fc["override_resolved"])
        self.assertEqual(fc["decision"], VERIFIED)


class TestLeg18InvariantsAndDecisionGates(unittest.TestCase):
    def test_declarative_invariants_date_sum_ratio_bound_custom(self):
        base = {
            "start_date": {"value": "2026-06-01", "grounded": True},
            "end_date": {"value": "2026-01-15", "grounded": True},  # violation: start > end
            "part_a": {"value": "$400.00", "grounded": True},
            "part_b": {"value": "$300.00", "grounded": True},
            "subtotal": {"value": "$800.00", "grounded": True},  # violation: 400+300 != 800
            "items": {
                "value": [{"desc": "Item 1", "amt": "$200"}, {"desc": "Item 2", "amt": "$600"}],
                "grounded": True,
            },
            "ratio_num": {"value": "$300", "grounded": True},
            "ratio_den": {"value": "$1,000", "grounded": True},
            "pct_cap": {"value": "125%", "grounded": True},  # violation > 100
            "missing_opt": {"value": None, "grounded": False},
        }
        invs = [
            ("le", "start_date", "end_date"),
            ("sum_eq", ["part_a", "part_b"], "subtotal"),
            ("sum_eq", ("table", "items", "amt"), "subtotal"),
            ("ratio_bound", "ratio_num", "ratio_den", 0.0, 0.5),
            ("numeric_bound", "pct_cap", 0.0, 100.0),
            ("le", "missing_opt", "end_date"),  # skipped because ungrounded
            ("custom", "a_lt_b", ["part_a", "part_b"], lambda v: False),
        ]
        viols = check_invariants(base, invs)
        ops = [v["op"] for v in viols]
        self.assertEqual(ops, ["le", "sum_eq", "numeric_bound", "custom"])

    def test_invariant_violation_blocks_verified_gate(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Start Date: January 15, 2026\n"
                        "End Date: December 31, 2025\n"
                        "Item A Cost: $100\n"
                        "Item B Cost: $200\n"
                        "Grand Total: $350\n"
                    ),
                )
            ],
        )
        fields = [
            {"name": "start_date", "strategy": "local", "hint": "start date", "anchors": ["Start Date"], "match_first": True, "normalize": r"Start Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
            {"name": "end_date", "strategy": "local", "hint": "end date", "anchors": ["End Date"], "match_first": True, "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
            {"name": "cost_a", "strategy": "local", "hint": "item a", "anchors": ["Item A Cost"], "match_first": True, "normalize": r"Item A Cost:\s*(\$[\d,]+)"},
            {"name": "cost_b", "strategy": "local", "hint": "item b", "anchors": ["Item B Cost"], "match_first": True, "normalize": r"Item B Cost:\s*(\$[\d,]+)"},
            {"name": "grand_total", "strategy": "local", "hint": "grand total", "anchors": ["Grand Total"], "match_first": True, "normalize": r"Grand Total:\s*(\$[\d,]+)"},
        ]
        invs = [
            ("le", "start_date", "end_date"),
            ("sum_eq", ["cost_a", "cost_b"], "grand_total"),
        ]
        res = query(doc, fields, deep=False, coverage="full", invariants=invs)
        self.assertEqual(res["meta"]["decision"], NEEDS_REVIEW)
        for fn in ("start_date", "end_date", "cost_a", "cost_b", "grand_total"):
            self.assertEqual(res["fields"][fn]["decision"], NEEDS_REVIEW)
        bundle = export_proof(res, doc, invariants=invs)
        v = verify_proof(bundle, doc)
        self.assertTrue(v["ok"], v["errors"])

    def test_decision_gate_matrix_fast_full_and_certified_absent(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 1.1 Present Record.\n"
                        "Reference Number: REF-4481\n"
                    ),
                )
            ],
        )
        f_present = {
            "name": "ref_num",
            "strategy": "local",
            "hint": "reference number",
            "anchors": ["Reference Number"],
            "normalize": r"(REF-\d+)",
        }
        f_absent = {
            "name": "bonus_tier",
            "strategy": "llm",
            "hint": "bonus tier rate",
            "retrieve": ["bonus", "tier"],
        }

        # 1. coverage="fast" -> VERIFIED_FAST for grounded, NEEDS_REVIEW (not ABSTAIN_CERTIFIED) for null
        res_fast = query(doc, [f_present, f_absent], deep=False, coverage="fast")
        self.assertEqual(res_fast["fields"]["ref_num"]["decision"], VERIFIED_FAST)
        self.assertEqual(res_fast["fields"]["bonus_tier"]["decision"], NEEDS_REVIEW)
        self.assertEqual(res_fast["meta"]["decision"], NEEDS_REVIEW)

        # 2. coverage="full" + deep=True with zero hits -> VERIFIED and ABSTAIN_CERTIFIED
        def map_zero(sys_p, usr_p, hint_p, model=None, max_completion=None):
            return {"hits": {}}

        with patch.object(core, "chat", side_effect=map_zero):
            res_full = query(doc, [f_present, f_absent], deep=True, coverage="full")
        self.assertEqual(res_full["fields"]["ref_num"]["decision"], VERIFIED)
        self.assertEqual(res_full["fields"]["bonus_tier"]["abstain_kind"], CERTIFIED_ABSENT)
        self.assertEqual(res_full["fields"]["bonus_tier"]["decision"], ABSTAIN_CERTIFIED)
        self.assertEqual(res_full["meta"]["decision"], VERIFIED)


class TestLeg18ProofExportAndTamperRejection(unittest.TestCase):
    def _clean_doc_and_bundle(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 1.1 Pricing.\n"
                        "Annual Subscription Fee: $1,200.00\n"
                        "Start Date: January 15, 2026\n"
                        "End Date: December 31, 2026\n"
                    ),
                )
            ],
        )
        fields = [
            {"name": "annual_fee", "strategy": "local", "hint": "annual fee", "anchors": ["Annual Subscription Fee"], "match_first": True, "normalize": r"Annual Subscription Fee:\s*(\$[\d,]+(?:\.\d+)?)"},
            {"name": "start_date", "strategy": "local", "hint": "start date", "anchors": ["Start Date"], "match_first": True, "normalize": r"Start Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
            {"name": "end_date", "strategy": "local", "hint": "end date", "anchors": ["End Date"], "match_first": True, "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})"},
        ]
        invs = [("le", "start_date", "end_date"), ("numeric_bound", "annual_fee", 100.0, 5000.0)]
        res = query(doc, fields, deep=False, coverage="full", invariants=invs)
        bundle = json.loads(json.dumps(export_proof(res, doc, invariants=invs)))
        return doc, bundle

    def test_clean_bundle_roundtrips_json_and_verifies_fast(self):
        doc, bundle = self._clean_doc_and_bundle()
        self.assertEqual(bundle["doc_sha256"], doc_digest(doc))
        v = verify_proof(bundle, doc)
        self.assertTrue(v["ok"], v["errors"])
        self.assertLess(v["wall_ms"], 15.0)

    def test_tamper_attacks_100pct_rejected(self):
        doc, base = self._clean_doc_and_bundle()

        # 1. Mutated scalar value while leaving verbatim intact
        b1 = copy.deepcopy(base)
        b1["fields"]["annual_fee"]["value"] = "$9,900.00"
        self.assertFalse(verify_proof(b1, doc)["ok"])

        # 2. Forged verbatim string
        b2 = copy.deepcopy(base)
        b2["fields"]["annual_fee"]["verbatim"] = "Annual Subscription Fee: $9,900.00"
        self.assertFalse(verify_proof(b2, doc)["ok"])

        # 3. Wrong page number
        b3 = copy.deepcopy(base)
        b3["fields"]["annual_fee"]["page_number"] = 9
        self.assertFalse(verify_proof(b3, doc)["ok"])

        # 4. Dropped or mutated document page
        bad_doc = Document(format="TXT", pages=[Page(number=1, text="Modified text on page 1.")])
        self.assertFalse(verify_proof(base, bad_doc)["ok"])

        # 5. Falsified ABSTAIN_CERTIFIED under incomplete coverage
        b5 = copy.deepcopy(base)
        b5["coverage"]["mode"] = "fast"
        b5["fields"]["missing_x"] = {
            "value": None,
            "grounded": False,
            "decision": ABSTAIN_CERTIFIED,
            "abstain_kind": "CERTIFIED_ABSENT",
        }
        self.assertFalse(verify_proof(b5, doc)["ok"])

        # 6. Falsified VERIFIED despite budget_exceeded=True
        b6 = copy.deepcopy(base)
        b6["coverage"]["budget_exceeded"] = True
        self.assertFalse(verify_proof(b6, doc)["ok"])

        # 7. Suppressed invariant failure (mutated end_date before start_date)
        b7 = copy.deepcopy(base)
        b7["fields"]["end_date"]["value"] = "2025-01-01"
        b7["fields"]["end_date"]["verbatim"] = "End Date: December 31, 2026"
        self.assertFalse(verify_proof(b7, doc)["ok"])

        # 8. Corrupted bbox coordinates
        b8 = copy.deepcopy(base)
        b8["fields"]["annual_fee"]["bbox"] = [[500.0, 20.0, 100.0, 40.0]]
        self.assertFalse(verify_proof(b8, doc)["ok"])

    def test_verify_result_direct_helper(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="Cap: $500")])
        synthetic = {
            "fields": {
                "cap": {"value": "$500", "verbatim": "Cap: $500", "page_number": 1, "grounded": True}
            },
            "meta": {"format": "TXT", "pages": 1, "grounding_rate": "1/1"},
        }
        out = verify_result(synthetic, doc, invariants=[("numeric_bound", "cap", 0.0, 200.0)])
        self.assertEqual(out["meta"]["decision"], NEEDS_REVIEW)
        self.assertEqual(out["fields"]["cap"]["decision"], NEEDS_REVIEW)


if __name__ == "__main__":
    unittest.main()
