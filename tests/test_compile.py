"""Unit tests for qleric.compile (keyless, deterministic, mocked traces)."""
from __future__ import annotations

import ast
import unittest
from unittest.mock import patch

from qleric import costs, query
from qleric.compile import (
    SeedTrace,
    codegen_pack,
    compile_pack,
    collect_traces,
    infer_shape,
    values_match,
)
from qleric.ingest.types import Document, Page, Table, TextBlock
from qleric.types import validate_fields


def _kv_doc(idx: int, blocks: list[TextBlock]) -> Document:
    text = "\n".join(b.text for b in blocks)
    return Document(format="PDF", pages=[Page(number=1, text=text, blocks=tuple(blocks))])


class TestCompileUnit(unittest.TestCase):
    def test_collect_traces_and_budget_breaker(self):
        docs = [
            Document(format="TXT", pages=[Page(number=1, text=f"Reference No: A-{i}0\nSummary clause alpha.")])
            for i in range(4)
        ]
        schema = [
            {"name": "ref_no", "hint": "reference number"},
            {"name": "summary", "hint": "short open-ended summary"},
        ]

        def fake_chat(system, user, schema_hint="", model=None, **kw):
            # Burn synthetic cost on ledger and return grounded quote from prompt
            costs.record("gpt-6-luna", 1000, 100, prompt_tokens=1000, completion_tokens=100, cost_usd=0.02)
            for ln in user.splitlines():
                if "Reference No:" in ln:
                    val = ln.split("Reference No:", 1)[1].split()[0].strip()
                    return {
                        "ref_no": {"verbatim": f"Reference No: {val}", "value": val},
                        "summary": {"verbatim": "Summary clause alpha.", "value": "Summary clause alpha."},
                    }
            return {}

        prev_len = len(costs.LEDGER)
        try:
            with patch("qleric.core.has_key", return_value=True), patch("qleric.core.chat", side_effect=fake_chat):
                traces, stats = collect_traces(docs, schema, max_cost_usd=0.03)
        finally:
            del costs.LEDGER[prev_len:]

        self.assertTrue(stats["budget_hit"])
        self.assertEqual(stats["docs_processed"], 2)
        self.assertLessEqual(stats["cost_usd"], 0.05)
        self.assertEqual(len(traces["ref_no"]), 2)
        self.assertEqual(traces["ref_no"][0].value, "A-00")

    def test_shape_inference_and_canonical_matching(self):
        self.assertEqual(infer_shape(["$1,250.00", "950.50", "$40.00", "12.00"])[0], "money")
        self.assertEqual(infer_shape(["05/01/2026", "06/15/2026", "12/01/2025", "01/03/2024"])[0], "date")
        self.assertEqual(infer_shape(["2 years", "36 months", "three (3) years", "18 months"])[0], "duration")
        self.assertEqual(infer_shape(["ORD-1024", "A9981", "REF-42B", "X700"])[0], "id_code")

        s_start, pat_start = infer_shape(
            ["01/01/2026", "02/01/2026", "03/01/2026"],
            raw_contexts=["01/01/2026 - 01/31/2026", "02/01/2026 - 02/28/2026", "03/01/2026 - 03/31/2026"],
        )
        s_end, pat_end = infer_shape(
            ["01/31/2026", "02/28/2026", "03/31/2026"],
            raw_contexts=["01/01/2026 - 01/31/2026", "02/01/2026 - 02/28/2026", "03/01/2026 - 03/31/2026"],
        )
        self.assertEqual((s_start, s_end), ("date", "date"))
        self.assertIsNotNone(pat_start)
        self.assertIsNotNone(pat_end)

        shape_pe, pat_pe = infer_shape(
            ["Delaware", "New York", "Massachusetts"],
            verbatims=[
                ("Delaware", "construed under the laws of the State of Delaware without effect"),
                ("New York", "construed under the laws of the State of New York without effect"),
                ("Massachusetts", "construed under the laws of the Commonwealth of Massachusetts"),
            ],
        )
        self.assertEqual(shape_pe, "prefix_entity")
        self.assertIsNotNone(pat_pe)

        self.assertTrue(values_match("May 20, 2014", "2014-05-20", "date"))
        self.assertTrue(values_match("$1,250.00", "1250.00", "money"))
        self.assertTrue(values_match("three (3) years", "3 years", "duration"))
        self.assertTrue(values_match("ORD-1024", "ord1024", "id_code"))

    def test_compile_kv_table_and_prune_noisy_field_to_llm(self):
        docs = []
        kv_traces: list[SeedTrace | None] = []
        tbl_traces: list[SeedTrace | None] = []
        noisy_traces: list[SeedTrace | None] = []

        for i in range(6):
            amt = f"${1000 + i * 50}.00"
            d = _kv_doc(
                i,
                [
                    TextBlock("Order Total:", (10.0, 20.0, 80.0, 32.0)),
                    TextBlock(amt, (100.0, 20.0, 170.0, 32.0)),
                    TextBlock(f"Detailed narrative notes row {i} with free commentary.", (10.0, 60.0, 320.0, 74.0)),
                ],
            )
            d = Document(
                format="PDF",
                pages=d.pages,
                tables=[Table(page_number=1, headers=["Item", "Quantity"], rows=[[f"Widget {i}", f"{i + 2}"]])],
            )
            docs.append(d)
            kv_traces.append(SeedTrace(i, "total_amt", amt, amt, 1, [[100.0, 20.0, 170.0, 32.0]], "llm-small"))
            tbl_traces.append(SeedTrace(i, "qty_val", f"{i + 2}", f"Widget {i} {i + 2}", 1, [], "llm-small"))
            noisy_traces.append(
                SeedTrace(
                    i,
                    "free_note",
                    f"free commentary {i}",
                    f"Detailed narrative notes row {i} with free commentary.",
                    1,
                    [[10.0, 60.0, 320.0, 74.0]],
                    "llm-small",
                )
            )

        schema = [
            {"name": "total_amt", "hint": "grand total dollar amount"},
            {"name": "qty_val", "hint": "quantity integer from schedule"},
            {"name": "free_note", "hint": "freeform narrative commentary"},
        ]
        compiled, report = compile_pack(
            docs,
            schema,
            precollected_traces=(
                {"total_amt": kv_traces, "qty_val": tbl_traces, "free_note": noisy_traces},
                {"cost_usd": 0.004, "docs_processed": 6, "budget_hit": False},
            ),
        )
        validate_fields(compiled)
        by_name = {f["name"]: f for f in compiled}
        self.assertEqual(by_name["total_amt"]["strategy"], "kv")
        self.assertFalse(by_name["total_amt"].get("escalate_miss", True))
        self.assertEqual(by_name["qty_val"]["strategy"], "table")
        self.assertEqual(by_name["free_note"]["strategy"], "llm")
        self.assertTrue(by_name["free_note"].get("retrieve"))
        self.assertEqual(report["compile_cost_usd"], 0.004)

        # Codegen round-trip
        src = codegen_pack(compiled, var_name="TEST_FIELDS")
        ast.parse(src)
        ns: dict = {}
        exec(src, ns)
        validate_fields(ns["TEST_FIELDS"])

        # Runtime execution of the compiled kv field on unseen doc ($0, keyless)
        unseen = _kv_doc(
            99,
            [
                TextBlock("Order Total:", (10.0, 20.0, 80.0, 32.0)),
                TextBlock("$2,500.00", (100.0, 20.0, 175.0, 32.0)),
            ],
        )
        res = query(unseen, [by_name["total_amt"]], None, deep=False, min_confidence="high")
        self.assertEqual(res["fields"]["total_amt"]["value"], "$2,500.00")
        self.assertTrue(res["fields"]["total_amt"]["grounded"])

    def test_compile_local_prose_duration_and_date(self):
        dates = ["March 1, 2021", "April 12, 2022", "June 5, 2023", "August 19, 2024", "October 3, 2025"]
        terms = ["2 years", "36 months", "three (3) years", "18 months", "5 years"]
        docs = []
        d_tr: list[SeedTrace | None] = []
        t_tr: list[SeedTrace | None] = []
        for i, (dt, tm) in enumerate(zip(dates, terms)):
            txt = (
                f"MEMORANDUM OF UNDERSTANDING\n"
                f"This document is dated as of {dt} between Alpha Inc and Beta LLC.\n"
                f"Section 4. Duration. Unless ended earlier, this agreement shall continue in full force for a period of {tm}.\n"
            )
            docs.append(Document(format="TXT", pages=[Page(number=1, text=txt)]))
            d_tr.append(SeedTrace(i, "doc_date", dt, f"This document is dated as of {dt} between Alpha Inc and Beta LLC.", 1, [], "llm-small"))
            t_tr.append(SeedTrace(i, "duration", tm, f"this agreement shall continue in full force for a period of {tm}.", 1, [], "llm-small"))

        schema = [
            {"name": "doc_date", "hint": "signing date of memorandum"},
            {"name": "duration", "hint": "stated length of agreement"},
        ]
        compiled, _ = compile_pack(
            docs,
            schema,
            precollected_traces=(
                {"doc_date": d_tr, "duration": t_tr},
                {"cost_usd": 0.003, "docs_processed": 5, "budget_hit": False},
            ),
        )
        validate_fields(compiled)
        by_name = {f["name"]: f for f in compiled}
        self.assertEqual(by_name["doc_date"]["strategy"], "local")
        self.assertEqual(by_name["duration"]["strategy"], "local")

        unseen = Document(
            format="TXT",
            pages=[Page(
                number=1,
                text=(
                    "MEMORANDUM OF UNDERSTANDING\n"
                    "This document is dated as of December 15, 2026 between Gamma Corp and Delta LP.\n"
                    "Section 4. Duration. This agreement shall continue in full force for a period of 4 years.\n"
                ),
            )],
        )
        res = query(unseen, compiled, None, deep=False, min_confidence="high")
        self.assertEqual(res["fields"]["doc_date"]["value"], "December 15, 2026")
        self.assertEqual(res["fields"]["duration"]["value"], "4 years")

    def test_types_validate_new_keys(self):
        validate_fields([
            {"name": "a", "strategy": "kv", "anchors": ["X"], "nullable": True, "escalate_miss": False, "context_budget": 2400},
            {"name": "b", "strategy": "llm", "hint": "h", "context_budget": 3600},
        ])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "a", "strategy": "kv", "escalate_miss": "no"}])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "a", "strategy": "llm", "context_budget": True}])
        with self.assertRaises(ValueError):
            validate_fields([{"name": "a", "strategy": "llm", "context_budget": 0}])

    def test_big_tier_pricing_and_default_escalation_model(self):
        from qleric import lm

        self.assertAlmostEqual(costs.price("gpt-6-luna", 1_000_000, 1_000_000), 0.60)
        self.assertAlmostEqual(costs.price("gpt-6.2-sol", 1_000_000, 1_000_000), 12.00)
        self.assertAlmostEqual(costs.price("gpt-6.2-astra", 1_000_000, 1_000_000), 48.00)
        self.assertEqual(lm.DEFAULT_BIG_MODEL, "gpt-6.2-sol")


if __name__ == "__main__":
    unittest.main()
