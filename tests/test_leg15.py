"""Unit tests for Phase 4 Leg 15: Span-ID compression, surgical escalation, and opt-in NLI."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from qleric import core, query
from qleric.documents import Document, Page
from qleric.resolve import _llm_nli_comparator, detect_contradictions, resolve
from qleric.retrieval.compress import index_context_spans, resolve_span_item
from qleric.types import validate_fields


class TestSpanCompression(unittest.TestCase):
    def test_index_prose_and_table_spans_preserve_exact_text(self):
        ctx = (
            "[Page 1 | Section 2.1 | Title]\n"
            "First sentence defines the general payment rule for services. "
            "Second sentence establishes that fees shall be paid within thirty days.\n\n---\n\n"
            "[Page 3 Table] Year  Revenue  Net Income | 2024  $1,250  $340"
        )
        indexed, span_map = index_context_spans(ctx)
        self.assertIn("[S1]", indexed)
        self.assertIn("[S2]", indexed)
        self.assertIn("[T1]", indexed)
        self.assertEqual(
            span_map["S1"],
            "First sentence defines the general payment rule for services.",
        )
        self.assertEqual(
            span_map["S2"],
            "Second sentence establishes that fees shall be paid within thirty days.",
        )
        self.assertEqual(span_map["T1"], "Year  Revenue  Net Income")
        self.assertEqual(span_map["T2"], "2024  $1,250  $340")

    def test_resolve_span_item_slicing_and_numeric_misindex_guard(self):
        span_map = {
            "S1": "This commercial arrangement begins on June 1, 2024 and remains in effect for three years.",
            "S2": "All notices must be delivered in writing to the head office.",
            "S3": "No amount may exceed $500,000 in aggregate.",
        }
        # Boundary slice preserves original casing inside span
        sliced = resolve_span_item(
            {"sid": "S1", "a": "june 1, 2024", "z": "three years", "v": "June 1, 2024"},
            span_map,
        )
        self.assertEqual(sliced["verbatim"], "June 1, 2024 and remains in effect for three years")
        self.assertEqual(sliced["value"], "June 1, 2024")

        # Unknown SID returns no resolved verbatim (dropped safely)
        unknown = resolve_span_item({"sid": "S999", "v": "Phantom"}, span_map)
        self.assertIsNone(unknown.get("verbatim"))

        # Numeric value mapped to digitless sentence S2 is rejected by numeric guard
        misindexed = resolve_span_item({"sid": "S2", "v": "$500,000"}, span_map)
        self.assertIsNone(misindexed.get("verbatim"))

        # Same numeric value mapped to S3 (contains digits) succeeds
        valid_num = resolve_span_item({"sid": "S3", "v": "$500,000"}, span_map)
        self.assertEqual(valid_num["verbatim"], span_map["S3"])

    def test_query_compact_vs_legacy_compression_and_exact_grounding(self):
        clause = (
            "Notwithstanding anything to the contrary contained herein, "
            "the aggregate liability of Supplier arising under Section 8.2 "
            "shall not exceed Two Million Dollars ($2,000,000) during any calendar year."
        )
        doc = Document(
            format="TXT",
            pages=[Page(
                number=1,
                text=f"Section 8.2 General Liability Provisions and Standard Limitations Overview.\n{clause}",
            )],
        )
        field = {
            "name": "cap_amount",
            "strategy": "llm",
            "hint": "aggregate liability cap dollar figure or passage",
            "retrieve": ["aggregate liability", "Section 8.2"],
        }

        compact_payload = {"cap_amount": {"sid": "S2", "v": "$2,000,000"}}
        legacy_payload = {"cap_amount": {"verbatim": clause, "value": "$2,000,000"}}
        self.assertLess(
            len(json.dumps(compact_payload)),
            0.5 * len(json.dumps(legacy_payload)),
        )

        with patch.object(core, "chat", return_value=compact_payload) as m_chat:
            res = query(doc, [field], deep=True, compact=True)
            self.assertEqual(m_chat.call_count, 1)
            self.assertIn("[S2]", m_chat.call_args.args[1])

        got = res["fields"]["cap_amount"]
        self.assertTrue(got["grounded"])
        self.assertEqual(got["value"], "$2,000,000")
        self.assertEqual(got["verbatim"], clause)
        self.assertEqual(got["source"], "llm-small")


class TestSurgicalEscalation(unittest.TestCase):
    def test_validate_escalate_modes(self):
        validate_fields([
            {"name": "a", "strategy": "llm", "escalate": True, "escalate_min_score": 25.0},
            {"name": "b", "strategy": "llm", "escalate": "uncertain"},
        ])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "bad", "strategy": "llm", "escalate": "always"}])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "bad2", "strategy": "llm", "escalate_min_score": -1.0}])

    def test_skips_big_tier_on_win_miss_or_empty_evidence(self):
        doc = Document(
            format="TXT",
            pages=[Page(number=1, text="This short document discusses general office supplies only.")],
        )
        field = {
            "name": "cap_limit",
            "strategy": "llm",
            "hint": "indemnity cap dollar limit",
            "retrieve": ["indemnity cap", "liability ceiling"],
            "escalate": True,
        }
        with patch.object(core, "chat", return_value={"cap_limit": None}) as m_chat:
            res = query(doc, [field], deep=True)
            # Only small tier called; big tier skipped due to no retrieval evidence (WIN_MISS)
            self.assertEqual(m_chat.call_count, 1)
            self.assertEqual(res["fields"]["cap_limit"]["value"], None)
            self.assertFalse(res["fields"]["cap_limit"]["grounded"])

    def test_escalate_uncertain_routes_contingent_or_derived_and_preserves_verified_small(self):
        doc = Document(
            format="TXT",
            pages=[Page(
                number=1,
                text=(
                    "Section 4. Standard Commercial Term and Duration Provisions Overview.\n"
                    "This commercial arrangement begins on January 1, 2021 and remains in effect "
                    "unless earlier concluded on December 31, 2024 or extended upon written notice."
                ),
            )],
        )
        field = {
            "name": "end_date",
            "strategy": "llm",
            "hint": "initial end date",
            "retrieve": ["remains in effect", "Term and Duration"],
            "normalize": r"([A-Za-z]+\s+\d{1,2},\s+\d{4})",
            "escalate": "uncertain",
        }
        small_resp = {"end_date": {"sid": "S2", "v": "January 1, 2021"}}
        big_resp = {"end_date": {"sid": "S2", "v": "December 31, 2024"}}

        calls = []

        def fake_chat(sys_p, usr_p, hint_p, model=None):
            calls.append(model)
            return big_resp if model else small_resp

        with patch.object(core, "chat", side_effect=fake_chat):
            res = query(doc, [field], deep=True, compact=True)
            self.assertEqual(len(calls), 2)
            self.assertEqual(res["fields"]["end_date"]["value"], "December 31, 2024")
            self.assertEqual(res["fields"]["end_date"]["source"], "llm-big")
            self.assertTrue(res["fields"]["end_date"]["grounded"])

        # If big tier hallucinates ungrounded text, small tier's verified answer is preserved!
        def fake_chat_bad_big(sys_p, usr_p, hint_p, model=None):
            return {"end_date": {"verbatim": "Fabricated text not in document", "value": "March 1, 2099"}} if model else small_resp

        with patch.object(core, "chat", side_effect=fake_chat_bad_big):
            res_safe = query(doc, [field], deep=True, compact=True)
            self.assertEqual(res_safe["fields"]["end_date"]["value"], "January 1, 2021")
            self.assertEqual(res_safe["fields"]["end_date"]["source"], "llm-small")
            self.assertTrue(res_safe["fields"]["end_date"]["grounded"])


class TestOptInSemanticNLI(unittest.TestCase):
    def test_default_zero_dollar_path_unchanged_and_opt_in_comparator_runs(self):
        field = {
            "name": "marking_rule",
            "strategy": "local",
            "section": True,
            "anchors": ["marked confidential", "protected information"],
            "fallback": lambda t: t.strip(),
            "reassemble": False,
        }
        doc_a = Document(format="TXT", pages=[Page(
            number=1,
            text="All protected information disclosed in writing must be stamped or marked confidential within ten days.",
        )])
        doc_b = Document(format="TXT", pages=[Page(
            number=1,
            text="Protected information shall include technical data regardless of format or absence of stamps.",
        )])

        # Default $0 mode calls nothing and sees neutral polarity -> consistent
        res0 = detect_contradictions([doc_a, doc_b], field, roles=["peer", "peer"])
        self.assertFalse(res0["contradiction"])
        self.assertFalse(res0["abstained"])

        seen_calls = []

        def judge(topic, a, b):
            seen_calls.append((topic, a, b))
            return "contradiction"

        res_sem = detect_contradictions(
            [doc_a, doc_b],
            field,
            roles=["peer", "peer"],
            comparator=judge,
        )
        self.assertEqual(len(seen_calls), 1)
        self.assertTrue(res_sem["contradiction"])
        self.assertTrue(res_sem["abstained"])
        self.assertIsNone(res_sem["value"])
        self.assertIn("semantic-nli", res_sem["mechanisms"])
        self.assertEqual(len(res_sem["alternatives"]), 2)
        self.assertIn("marked confidential", res_sem["alternatives"][0]["verbatim"])

        # resolve(..., detect_contradictions=True, comparator=...) forwards cleanly
        res_res = resolve(
            [doc_a, doc_b],
            field,
            roles=["peer", "peer"],
            detect_contradictions=True,
            comparator=lambda t, a, b: "consistent",
        )
        self.assertFalse(res_res.get("contradiction", False))

    def test_llm_nli_comparator_stance_decomposition(self):
        with patch("qleric.lm.chat", return_value={"a": "yes", "b": "yes", "verdict": "contradiction"}):
            self.assertEqual(_llm_nli_comparator("Topic", "A", "B"), "consistent")
        with patch("qleric.lm.chat", return_value={"a": "yes", "b": "no", "verdict": "consistent"}):
            self.assertEqual(_llm_nli_comparator("Topic", "A", "B"), "contradiction")
        with patch("qleric.lm.chat", return_value={"a": "unclear", "b": "unclear", "verdict": "contradiction"}):
            self.assertEqual(_llm_nli_comparator("Topic", "A", "B"), "contradiction")


if __name__ == "__main__":
    unittest.main()
