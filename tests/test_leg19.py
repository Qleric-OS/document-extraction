"""Leg 19 hermetic tests: stateless declarative SchemaSpec v1 compiler,
type presets, enum in_set invariant, security linting, model-schema adapter,
and end-to-end query_schema + export_proof / verify_proof replay ($0).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qleric.core as core
from qleric import (
    CompiledSchema,
    SchemaError,
    compile_schema,
    export_proof,
    load_schema,
    query_schema,
    verify_proof,
)
from qleric.documents import Document, Page
from qleric.verify import NEEDS_REVIEW, VERIFIED, VERIFIED_FAST


class TestLeg19SchemaCompiler(unittest.TestCase):
    def _sample_schema_dict(self) -> dict:
        return {
            "schema_version": "1.0",
            "domain_id": "lease_abstract.v1",
            "description": "Zero-edit lease abstract",
            "policy": {"coverage": "full", "reconcile": True, "deep": False},
            "fields": [
                {
                    "name": "commencement_date",
                    "type": "date",
                    "anchors": ["Commencement Date"],
                    "match_first": True,
                },
                {
                    "name": "maturity_date",
                    "type": "date",
                    "anchors": ["Maturity Date"],
                    "match_first": True,
                },
                {
                    "name": "base_rent",
                    "type": "money",
                    "anchors": ["Base Rent"],
                    "value_first": True,
                    "couple": ["Base Rent"],
                },
                {
                    "name": "building_tier",
                    "type": "enum",
                    "values": ["Class A", "Class B", "Class C"],
                    "anchors": ["Building Tier"],
                    "match_first": True,
                },
                {
                    "name": "renewal_clause",
                    "type": "clause",
                    "hint": "renewal option notice",
                    "retrieve": ["renewal", "option"],
                },
            ],
            "invariants": [
                ["le", "commencement_date", "maturity_date"],
                ["numeric_bound", "base_rent", 100, 1000000],
            ],
        }

    def test_compile_json_dict_string_and_file_sha_determinism(self):
        raw = self._sample_schema_dict()
        c_dict = compile_schema(raw)
        self.assertIsInstance(c_dict, CompiledSchema)
        c_str = load_schema(json.dumps(raw))
        self.assertEqual(c_dict.schema_sha256, c_str.schema_sha256)
        self.assertIs(load_schema(c_dict), c_dict)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lease.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            c_file = load_schema(p)
        self.assertEqual(c_dict.schema_sha256, c_file.schema_sha256)
        self.assertEqual(c_file.fields[0]["strategy"], "local")
        self.assertEqual(c_file.fields[4]["strategy"], "llm")
        self.assertIn(("in_set", "building_tier", ("Class A", "Class B", "Class C")), c_file.invariants)

    def test_security_and_structural_linting_rejects_bad_schemas(self):
        base = self._sample_schema_dict()

        bad_cases = [
            ("unknown_top", {**base, "extra_top": 123}),
            ("bad_ver", {**base, "schema_version": "9.9"}),
            ("bad_domain", {**base, "domain_id": "bad domain with spaces!"}),
            ("empty_fields", {**base, "fields": []}),
            ("dup_field", {**base, "fields": [base["fields"][0], base["fields"][0]]}),
            ("callable_clean", {**base, "fields": [{**base["fields"][0], "clean": "lambda x: x"}]}),
            ("callable_compute", {**base, "fields": [{**base["fields"][0], "compute": object()}]}),
            ("callable_qualify", {**base, "fields": [{"name": "s", "section": True, "qualify": "fn"}]}),
            ("custom_inv", {**base, "invariants": [["custom", "foo", ["base_rent"], "fn"]]}),
            ("dangling_inv", {**base, "invariants": [["le", "commencement_date", "missing_field"]]}),
            ("bad_regex", {**base, "fields": [{"name": "x", "strategy": "local", "normalize": "[unclosed"}]}),
            ("redos_regex", {**base, "fields": [{"name": "x", "strategy": "local", "normalize": "(a+)+"}]}),
            ("bad_policy", {**base, "policy": {"coverage": "ultra"}}),
            ("empty_enum", {**base, "fields": [{"name": "e", "type": "enum", "values": []}]}),
        ]
        for label, bad in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(SchemaError):
                    compile_schema(bad)

    def test_duck_typed_model_json_schema_compiles(self):
        class FakeModel:
            @classmethod
            def model_json_schema(cls):
                return {
                    "title": "PolicyModel",
                    "description": "Insurance summary",
                    "x-qleric": {
                        "domain_id": "policy_model.v1",
                        "policy": {"coverage": "full", "deep": False},
                        "invariants": [["le", "deductible", "limit"]],
                    },
                    "properties": {
                        "deductible": {
                            "type": "number",
                            "description": "deductible amount",
                            "x-qleric": {"type": "money", "anchors": ["Deductible"], "match_first": True},
                        },
                        "limit": {
                            "type": "number",
                            "description": "policy limit",
                            "x-qleric": {"type": "money", "anchors": ["Limit"], "match_first": True},
                        },
                        "tier": {
                            "enum": ["Silver", "Gold"],
                            "x-qleric": {"anchors": ["Tier"], "match_first": True},
                        },
                    },
                }

        compiled = load_schema(FakeModel)
        self.assertEqual(compiled.domain_id, "policy_model.v1")
        self.assertEqual(len(compiled.fields), 3)
        self.assertIn(("le", "deductible", "limit"), compiled.invariants)
        self.assertIn(("in_set", "tier", ("Silver", "Gold")), compiled.invariants)

    def test_query_schema_end_to_end_override_invariant_enum_and_proof(self):
        schema = {
            "schema_version": "1.0",
            "domain_id": "lease_test.v1",
            "policy": {"coverage": "full", "reconcile": True, "deep": False},
            "fields": [
                {"name": "start_date", "type": "date", "anchors": ["Start Date"], "normalize": r"Start Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
                {"name": "end_date", "type": "date", "anchors": ["End Date"], "normalize": r"End Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", "match_first": True},
                {"name": "base_rent", "type": "money", "anchors": ["monthly rent", "base rent"], "value_first": True, "couple": ["rent"]},
                {"name": "tier", "type": "enum", "values": ["Class A", "Class B"], "anchors": ["Building Tier"], "match_first": True},
            ],
            "invariants": [["le", "start_date", "end_date"]],
        }
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 1.1 Terms.\n"
                        "Start Date: February 1, 2026\n"
                        "End Date: January 31, 2028\n"
                        "Building Tier: Class A\n"
                        "Standard monthly rent is $4,000.00 per month.\n"
                    ),
                ),
                Page(
                    number=2,
                    text=(
                        "Section 9.2 Special Rider.\n"
                        "Notwithstanding Section 1.1, monthly rent is $5,500.00 per month.\n"
                    ),
                ),
            ],
        )
        res = query_schema(doc, schema)
        self.assertEqual(res["meta"]["decision"], VERIFIED)
        self.assertEqual(res["meta"]["schema"]["domain_id"], "lease_test.v1")
        self.assertEqual(res["fields"]["base_rent"]["value"], "$5,500.00")
        self.assertTrue(res["fields"]["base_rent"].get("override_resolved"))
        self.assertEqual(res["fields"]["tier"]["value"], "Class A")

        compiled = load_schema(schema)
        bundle = json.loads(json.dumps(export_proof(res, doc, invariants=compiled.invariants)))
        v = verify_proof(bundle, doc)
        self.assertTrue(v["ok"], v["errors"])

        # Caller override deep=True with mocked chat works over compiled policy
        with patch.object(core, "chat", return_value={"hits": {}}):
            res_fast = query_schema(doc, compiled, coverage="fast", reconcile=False)
        self.assertEqual(res_fast["meta"]["coverage"]["mode"], "fast")
        self.assertEqual(res_fast["fields"]["tier"]["decision"], VERIFIED_FAST)

    def test_enum_in_set_invariant_rejects_unlisted_value_offline_and_replay(self):
        schema = {
            "schema_version": "1.0",
            "domain_id": "triage.v1",
            "policy": {"coverage": "full", "deep": False},
            "fields": [
                {
                    "name": "risk_level",
                    "type": "enum",
                    "values": ["Low", "Medium"],
                    "strategy": "local",
                    "anchors": ["Risk Level"],
                    "normalize": r"Risk Level:\s*([A-Za-z]+)",
                    "match_first": True,
                }
            ],
        }
        doc = Document(format="TXT", pages=[Page(number=1, text="Risk Level: Critical\n")])
        res = query_schema(doc, schema)
        self.assertEqual(res["fields"]["risk_level"]["value"], "Critical")
        self.assertEqual(res["fields"]["risk_level"]["decision"], NEEDS_REVIEW)
        self.assertEqual(res["meta"]["decision"], NEEDS_REVIEW)
        self.assertTrue(res["meta"]["invariant_violations"])
        self.assertEqual(res["meta"]["invariant_violations"][0]["op"], "in_set")

        compiled = load_schema(schema)
        bundle = export_proof(res, doc, invariants=compiled.invariants)
        self.assertTrue(verify_proof(bundle, doc)["ok"])

        # Tampering decision back to VERIFIED fails offline verify_proof via replayed in_set!
        tampered = copy.deepcopy(bundle)
        tampered["decision"] = VERIFIED
        tampered["fields"]["risk_level"]["decision"] = VERIFIED
        del tampered["fields"]["risk_level"]["invariant_violations"]
        tampered["invariant_violations"] = []
        self.assertFalse(verify_proof(tampered, doc)["ok"])


if __name__ == "__main__":
    unittest.main()
