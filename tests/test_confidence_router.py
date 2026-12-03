"""Confidence-calibrated router & selective abstention unit tests.

Keyless + mocked LLM tests (no network, no CUAD dependency).
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import qleric.core as core
from qleric import query
from qleric.documents import Document, Page, Table
from qleric.packs import CONTRACT_FIELDS


class _Hook2Tuple:
    def compute_single(self, text, results, field, *, is_anchored):
        return ("12/31/2025", "expires on December 31, 2025")

    def sibling_fields(self):
        return []

    def is_metadata_span(self, verbatim):
        return False

    def find_conflict(self, texts, roles):
        return None

    def compute_cross_doc(self, texts, starts, roles):
        return None

    def is_echo(self, value, starts):
        return False


class _Hook3Tuple(_Hook2Tuple):
    def __init__(self, tier: str):
        self.tier = tier

    def compute_single(self, text, results, field, *, is_anchored):
        return ("12/31/2025", "period of twelve months", self.tier)


class TestConfidenceTiering(unittest.TestCase):
    def test_invalid_min_confidence_rejected(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="Hello world.")])
        with self.assertRaises(ValueError):
            query(doc, [{"name": "x", "strategy": "llm", "hint": "test"}],
                  deep=False, min_confidence="medium")  # type: ignore[arg-type]

    def test_high_confidence_across_offline_strategies(self):
        doc = Document(
            format="TXT",
            pages=[Page(number=1, text=(
                "Contact support@example.com for help.\n"
                "Ref no: ABC-123\n"
                "1. Confidentiality.\nThe recipient shall keep information confidential for 5 years.\n"
                "Governing Law:\nThis agreement is governed by the laws of Texas.\n"
                "Pronoun fallback is governed by the laws thereof.\n"
            ))],
            tables=[Table(
                page_number=1,
                headers=["Item", "Amount"],
                rows=[["Consulting fee", "$1,200.00"]],
            )],
        )
        fields = [
            {"name": "email", "strategy": "pii", "pattern": r"[\w.]+@[\w.]+"},
            {"name": "ref", "strategy": "local", "match_first": True,
             "anchors": ["ref no"], "normalize": r"Ref no:\s*([A-Z0-9\-]+)"},
            {"name": "conf", "strategy": "local", "section": True,
             "anchors": ["confidentiality"], "member": r"confidential"},
            {"name": "line_items", "strategy": "table",
             "columns": {"description": ["item"], "amount": ["amount"]}},
            {"name": "law", "strategy": "local",
             "anchors": ["governing law"],
             "headings": ["governing law"],
             "couple": [r"laws\s+of\s+[A-Z][a-z]+"],
             "normalize": r"laws\s+of\s+([A-Z][a-z]+)",
             "value_first": True},
        ]
        res = query(doc, fields, deep=False)
        for f in fields:
            self.assertEqual(res["fields"][f["name"]]["confidence"], "high", f["name"])

    def test_value_first_high_vs_low_and_min_confidence_abstain(self):
        low_doc = Document(format="TXT", pages=[Page(
            number=1,
            text="Notice of meeting sent on March 14, 2022 by courier.",
        )])
        high_doc = Document(format="TXT", pages=[Page(
            number=1,
            text="Notice: termination date scheduled for March 14, 2022 in full.",
        )])
        field = {
            "name": "target_date",
            "strategy": "local",
            "anchors": ["termination date", "maturity"],
            "normalize": r"([A-Za-z]+\s+\d{1,2},\s+\d{4})",
            "value_first": True,
        }
        low_default = query(low_doc, [field], deep=False)
        self.assertEqual(low_default["fields"]["target_date"]["value"], "March 14, 2022")
        self.assertEqual(low_default["fields"]["target_date"]["confidence"], "low")

        low_strict = query(low_doc, [field], deep=False, min_confidence="high")
        self.assertIsNone(low_strict["fields"]["target_date"]["value"])
        self.assertFalse(low_strict["fields"]["target_date"]["grounded"])
        self.assertEqual(low_strict["fields"]["target_date"]["confidence"], "none")

        high_strict = query(high_doc, [field], deep=False, min_confidence="high")
        self.assertEqual(high_strict["fields"]["target_date"]["value"], "March 14, 2022")
        self.assertEqual(high_strict["fields"]["target_date"]["confidence"], "high")

    def test_compute_hook_two_vs_three_tuple_tiers(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text="expires on December 31, 2025.\nperiod of twelve months.",
        )])
        base = {"name": "end_date", "strategy": "local", "anchors": ["expires on"]}
        res_default = query(doc, [{**base, "compute": _Hook2Tuple()}], deep=False)
        self.assertEqual(res_default["fields"]["end_date"]["confidence"], "high")

        res_low = query(doc, [{**base, "compute": _Hook3Tuple("low")}], deep=False)
        self.assertEqual(res_low["fields"]["end_date"]["confidence"], "low")

        res_strict = query(doc, [{**base, "compute": _Hook3Tuple("low")}],
                           deep=False, min_confidence="high")
        self.assertIsNone(res_strict["fields"]["end_date"]["value"])
        self.assertEqual(res_strict["fields"]["end_date"]["confidence"], "none")


class TestSelectiveRouterAndAbstention(unittest.TestCase):
    def test_selective_router_skips_high_escalates_low_and_handles_llm_outcome(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text=(
                "Section 1. Delivery date: January 5, 2021.\n"
                "Section 2. This arrangement ends upon final payment on June 30, 2026.\n"
            ),
        )])
        field = {
            "name": "target_date",
            "strategy": "local",
            "anchors": ["expiration date", "remain in effect"],
            "normalize": r"([A-Za-z]+\s+\d{1,2},\s+\d{4})",
            "value_first": True,
        }
        # Confirm local picks Delivery date as "low"
        loc = query(doc, [field], deep=False)
        self.assertEqual(loc["fields"]["target_date"]["value"], "January 5, 2021")
        self.assertEqual(loc["fields"]["target_date"]["confidence"], "low")

        # 1) Verified LLM hit replaces "low" local candidate and bumps confidence to "high"
        with patch.object(core, "chat", return_value={
            "target_date": {
                "value": "June 30, 2026",
                "verbatim": "This arrangement ends upon final payment on June 30, 2026.",
            }
        }) as m_chat:
            res = query(doc, [field], deep=True, min_confidence="high")
            self.assertEqual(m_chat.call_count, 1)
            self.assertEqual(res["fields"]["target_date"]["value"], "June 30, 2026")
            self.assertEqual(res["fields"]["target_date"]["confidence"], "high")
            self.assertEqual(res["fields"]["target_date"]["source"], "llm-small")

        # 2) LLM abstention preserves "low" under min_confidence="low", abstains under "high"
        with patch.object(core, "chat", return_value={
            "target_date": {"value": None, "verbatim": None}
        }) as m_chat:
            res_low = query(doc, [field], deep=True, min_confidence="low")
            self.assertEqual(m_chat.call_count, 1)  # no micro-retry on explicit null!
            self.assertEqual(res_low["fields"]["target_date"]["value"], "January 5, 2021")
            self.assertEqual(res_low["fields"]["target_date"]["confidence"], "low")

            res_high = query(doc, [field], deep=True, min_confidence="high")
            self.assertIsNone(res_high["fields"]["target_date"]["value"])
            self.assertEqual(res_high["fields"]["target_date"]["confidence"], "none")

        # 3) High-confidence local hit NEVER invokes LLM even when deep=True
        high_doc = Document(format="TXT", pages=[Page(
            number=1,
            text="The Agreement expiration date is June 30, 2026.",
        )])
        with patch.object(core, "chat", side_effect=AssertionError("should not call chat")):
            res_h = query(high_doc, [field], deep=True, min_confidence="high")
            self.assertEqual(res_h["fields"]["target_date"]["value"], "June 30, 2026")
            self.assertEqual(res_h["fields"]["target_date"]["confidence"], "high")
            self.assertEqual(res_h["fields"]["target_date"]["source"], "local")

    def test_null_sentinel_abstains_and_normalize_claim_keeps_computed_scalar(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text="This Agreement commences January 1, 2020 and remains valid for 2 years.",
        )])
        exp_field = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")

        # Scalar computed by LLM ("1/1/2022") differs from verbatim start date ("January 1, 2020"):
        # _normalize_claim tries value first so January 1, 2020 inside verbatim never clobbers 1/1/2022.
        with patch.object(core, "chat", return_value={
            "expiration_date": {
                "value": "1/1/2022",
                "verbatim": "This Agreement commences January 1, 2020 and remains valid for 2 years.",
            }
        }):
            res = query(doc, [exp_field], deep=True, min_confidence="high")
            self.assertEqual(res["fields"]["expiration_date"]["value"], "1/1/2022")
            self.assertTrue(res["fields"]["expiration_date"]["grounded"])

        # Null sentinel ("Not answerable") returned with a quote still abstains cleanly
        q_field = {"name": "q1", "strategy": "llm", "hint": "What is the license fee?"}
        with patch.object(core, "chat", return_value={
            "q1": {
                "value": "Not answerable",
                "verbatim": "This Agreement commences January 1, 2020 and remains valid for 2 years.",
            }
        }) as m_chat:
            res_na = query(doc, [q_field], deep=True, min_confidence="high")
            self.assertEqual(m_chat.call_count, 1)  # no micro-retry
            self.assertIsNone(res_na["fields"]["q1"]["value"])
            self.assertFalse(res_na["fields"]["q1"]["grounded"])
            self.assertEqual(res_na["fields"]["q1"]["confidence"], "none")

    def test_value_first_normalize_rejects_unparsed_template_blank_claim(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text="This Agreement is dated as of ____________________, 202_ between Alpha and Beta.",
        )])
        eff_field = next(f for f in CONTRACT_FIELDS if f["name"] == "effective_date")
        with patch.object(core, "chat", return_value={
            "effective_date": {
                "value": "dated as of ____________________, 202_",
                "verbatim": "This Agreement is dated as of ____________________, 202_ between Alpha and Beta.",
            }
        }):
            res = query(doc, [eff_field], deep=True, min_confidence="high")
            self.assertIsNone(res["fields"]["effective_date"]["value"])
            self.assertFalse(res["fields"]["effective_date"]["grounded"])
            self.assertEqual(res["fields"]["effective_date"]["confidence"], "none")

    def test_borderline_fuzzy_collision_without_stem_is_low_confidence(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text="Signature Date:7/21/17",
        )])
        exp_field = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")
        res_low = query(doc, [exp_field], deep=False)
        self.assertEqual(res_low["fields"]["expiration_date"]["confidence"], "low")
        res_strict = query(doc, [exp_field], deep=False, min_confidence="high")
        self.assertIsNone(res_strict["fields"]["expiration_date"]["value"])
        self.assertEqual(res_strict["fields"]["expiration_date"]["confidence"], "none")


if __name__ == "__main__":
    unittest.main()
