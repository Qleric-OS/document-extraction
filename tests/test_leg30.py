"""Hermetic $0 tests for Leg 30: table aligner, iXBRL tags, correction compiler, coverage expansion, proof evidence."""
from __future__ import annotations

import unittest

from qleric import (
    compile_from_corrections,
    export_corpus_proof,
    parse,
    reconcile_tables,
    verify_corpus_proof,
)
from qleric.coverage import MapBlock, expand_paragraph_window, pull_cross_definition_context
from qleric.documents import Document, Page
from qleric.layout.graph import build_graph
from qleric.tables.align import (
    align_renamed_rows,
    alignment_score,
    extract_fact_tags,
    normalize_stems,
    token_jaccard,
)
from qleric.tables.reconcile import TableCellClaim


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


def _claim(di: int, rk: str, label: str, pk: str, val: float) -> TableCellClaim:
    return TableCellClaim(
        doc_index=di, doc_id=f"d{di}", role="base", page_number=1,
        row_key=rk, row_label=label, row_qualifier="", period_key=pk,
        col_header=pk, col_qualifier="", raw_value=str(val),
        numeric_value=val, scale_multiplier=1.0, scaled_value=val,
        verbatim=f"{label} {val}", bbox=(0.0, 0.0, 1.0, 1.0),
    )


def _cov() -> dict:
    return {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"},
            "budget_exceeded": False, "uninspected_pages": [], "low_quality_scan_pages": [],
            "uninspected_visual_pages": []}


def _html_table(rows: list[tuple[str, str, str]], tags: dict[str, str] | None = None) -> bytes:
    tags = tags or {}
    trs = ["<tr><th>Line item</th><th>2024</th><th>2023</th></tr>"]
    for stub, v24, v23 in rows:
        tag = tags.get(stub)
        cell = f'<ix:nonFraction name="{tag}" unitRef="usd">{v24}</ix:nonFraction>' if tag else v24
        trs.append(f"<tr><td>{stub}</td><td>{cell}</td><td>{v23}</td></tr>")
    return ("<html xmlns:ix=\"http://www.xbrl.org/2013/inlineXBRL\"><body><table>"
            + "".join(trs) + "</table></body></html>").encode()


class TestStemsAndScore(unittest.TestCase):
    def test_stem_fold_and_jaccard(self):
        self.assertEqual(normalize_stems("Total Operating Revenues"), {"total", "operat", "revenue"})
        self.assertEqual(token_jaccard(set(), {"a"}), 0.0)
        self.assertEqual(token_jaccard({"a", "b"}, {"a", "b"}), 1.0)

    def test_legit_rename_scores_high(self):
        s, parts = alignment_score(
            "Total Operating Revenue", "Total Operating Revenues",
            values_a=[1_000_000.0], values_b=[1_000_005.0],
            shared_periods=["2024"], pos_a=0, pos_b=0, span=4)
        self.assertGreaterEqual(s, 0.55)
        self.assertEqual(parts["numeric_tight_frac"], 1.0)
        self.assertEqual(parts["magnitude_frac"], 1.0)

    def test_kill_switch_blocks_divergent_magnitudes(self):
        s, parts = alignment_score(
            "Total Operating Revenue", "Total Operating Leases",
            values_a=[1_000_000_000.0], values_b=[500.0],
            shared_periods=["2024"], pos_a=0, pos_b=0, span=4)
        self.assertEqual(parts["magnitude_frac"], 0.0)
        self.assertEqual(parts["numeric_loose_frac"], 0.0)
        self.assertLess(s, 0.55)

    def test_semantic_boost_needs_numeric_continuity(self):
        s, _ = alignment_score(
            "Revenue", "Leases", values_a=[1e9], values_b=[500.0],
            shared_periods=["2024"], pos_a=0, pos_b=1, span=4,
            semantic_matcher=lambda a, b: 0.9)
        self.assertLess(s, 0.55)
        s2, _ = alignment_score(
            "Revenue", "Sales", values_a=[1000.0], values_b=[1005.0],
            shared_periods=["2024"], pos_a=0, pos_b=1, span=4,
            semantic_matcher=lambda a, b: 0.9)
        self.assertGreaterEqual(s2, 0.55)

    def test_fact_tag_match_capped_on_divergence(self):
        s, parts = alignment_score(
            "Revenue", "Revenue", values_a=[1e9], values_b=[500.0],
            shared_periods=["2024"], tag_a="us-gaap:Revenues", tag_b="us-gaap:Revenues")
        self.assertTrue(parts["fact_tag_match"])
        self.assertLess(s, 0.55)
        s2, _ = alignment_score(
            "Revenue", "Revenue", values_a=[1000.0], values_b=[1001.0],
            shared_periods=["2024"], tag_a="us-gaap:Revenues", tag_b="us-gaap:Revenues")
        self.assertGreaterEqual(s2, 0.95)


class TestAlignRenamedRows(unittest.TestCase):
    def test_rename_linked_with_evidence(self):
        claims = [_claim(0, "total operating revenue", "Total Operating Revenue", "2024", 1_000_000.0),
                  _claim(1, "total operating revenues", "Total Operating Revenues", "2024", 1_000_005.0)]
        alias, ev = align_renamed_rows(claims)
        self.assertEqual(alias, {"total operating revenues": "total operating revenue"})
        e = ev["total operating revenues"]
        for k in ("verbatim_a", "verbatim_b", "doc_a", "doc_b", "methods", "shared_periods"):
            self.assertTrue(e[k], k)

    def test_divergent_pair_abstains(self):
        claims = [_claim(0, "total operating revenue", "Total Operating Revenue", "2024", 1e9),
                  _claim(1, "total operating leases", "Total Operating Leases", "2024", 500.0)]
        self.assertEqual(align_renamed_rows(claims), ({}, {}))

    def test_no_link_without_shared_periods_or_second_doc(self):
        self.assertEqual(align_renamed_rows([_claim(0, "a", "A", "2024", 1.0)]), ({}, {}))
        claims = [_claim(0, "a", "A", "2023", 1.0), _claim(1, "b", "B", "2024", 1.0)]
        self.assertEqual(align_renamed_rows(claims), ({}, {}))


class TestIxbrlFactTags(unittest.TestCase):
    def test_extract_fact_tags_forms(self):
        d = Document(format="TXT", pages=[Page(number=1, text="x")],
                     meta={"fact_tags": {"Total Revenue": "us-gaap:Revenues"}})
        self.assertEqual(extract_fact_tags(d), {"total revenue": "us-gaap:revenues"})
        d = Document(format="TXT", pages=[Page(number=1, text="x")],
                     meta={"fact_tags": [{"label": "Net Sales", "concept": "us-gaap:SalesRevenueNet"}]})
        self.assertEqual(extract_fact_tags(d), {"net sales": "us-gaap:salesrevenuenet"})
        d = Document(format="TXT", pages=[Page(number=1, text="x")],
                     meta={"concept_tags": {"Cash": "us-gaap:Cash"}})
        self.assertEqual(extract_fact_tags(d), {"cash": "us-gaap:cash"})
        self.assertEqual(extract_fact_tags(_doc("x")), {})

    def test_html_ixbrl_flows_into_meta(self):
        doc = parse(_html_table([("Total Operating Revenues", "1,005", "900")],
                                {"Total Operating Revenues": "us-gaap:Revenues"}), "html")
        self.assertIn({"label": "Total Operating Revenues", "tag": "us-gaap:Revenues"},
                      doc.meta.get("fact_tags"))

    def test_reconcile_aligns_renamed_rows_end_to_end(self):
        da = parse(_html_table([("Total Operating Revenue", "1,000", "900")]), "html")
        db = parse(_html_table([("Total Operating Revenues", "1,000", "900")],
                               {"Total Operating Revenues": "us-gaap:Revenues"}), "html")
        r = reconcile_tables({"a": da, "b": db}, align_renamed=True)
        self.assertEqual(r["alias_map"], {"total operating revenues": "total operating revenue"})
        self.assertEqual(r["aligned_count"], 1)
        item = next(i for i in r["items"] if i["period_key"] == "2024")
        self.assertEqual(item["status"], "UNCHANGED")
        self.assertIn("alignment_evidence", item)

    def test_reconcile_aligns_on_magnitude_parity_without_tags(self):
        da = parse(_html_table([("Net sales", "2,000", "1,800")]), "html")
        db = parse(_html_table([("Total net revenues", "2,001", "1,800")]), "html")
        r = reconcile_tables({"a": da, "b": db}, align_renamed=True)
        self.assertEqual(r["alias_map"], {"total net revenues": "net sales"})


class TestCompileFromCorrections(unittest.TestCase):
    def test_hallucinated_correction_on_bad_doc_idx_skipped(self):
        doc = _doc("Service Fee 500")
        specs, rep = compile_from_corrections(
            None, [{"field": "fee", "verbatim": "COMPLETELY HALLUCINATED PHRASE XYZ", "doc_idx": 99}],
            docs=[doc])
        self.assertEqual((rep["corrections_applied"], rep["corrections_skipped_ungrounded"]), (0, 1))
        self.assertTrue(all("hallucinated" not in str(s).lower() for s in specs))

    def test_grounded_correction_applies_and_mines(self):
        doc = _doc("Service Fee 500")
        specs, rep = compile_from_corrections(
            None, [{"field": "fee", "verbatim": "Service Fee 500", "doc_idx": 0}],
            specs=[{"name": "fee", "strategy": "local", "retrieve": []}], docs=[doc])
        self.assertEqual(rep["corrections_applied"], 1)
        self.assertTrue(rep["fields"]["fee"]["added_retrieve"])

    def test_no_docs_stays_lenient_and_unmeasured(self):
        _, rep = compile_from_corrections(None, [{"field": "fee", "verbatim": "anything at all"}])
        self.assertEqual(rep["corrections_applied"], 1)
        self.assertFalse(rep["regressions_measured"])

    def test_regressions_measured_and_hijack_rejected(self):
        doc = _doc("Fee xyzzy Xyzzy 900")
        specs = [{"name": "fee", "strategy": "local"}, {"name": "total", "strategy": "local"}]
        _, rep = compile_from_corrections(
            [{"field": "total", "verbatim": "Xyzzy 900", "doc_idx": 0},
             {"field": "stale", "verbatim": "STALE PHRASE GONE", "doc_idx": 0}],
            [{"field": "fee", "verbatim": "Fee xyzzy", "doc_idx": 0}],
            specs=specs, docs=[doc])
        self.assertEqual(rep["regressions"], 1)
        self.assertTrue(rep["regressions_measured"])
        self.assertIn("xyzzy", rep["fields"]["fee"]["rejected_anchors"])
        self.assertNotIn("xyzzy", [a.lower() for a in rep["fields"]["fee"]["added_anchors"]])

    def test_invalid_specs_raise_and_bad_strategy_normalizes(self):
        with self.assertRaises(ValueError):
            compile_from_corrections(None, [], specs=[{"name": "bad", "strategy": "bogus"}])
        specs, _ = compile_from_corrections(
            None, [{"field": "fee", "verbatim": "Service Fee 500"}],
            specs=[{"name": "fee", "strategy": "bogus"}],
            docs=[_doc("Service Fee 500")])
        self.assertEqual(specs[0]["strategy"], "llm")


class TestParagraphExpansion(unittest.TestCase):
    def test_neighbors_pulled_as_exact_substrings(self):
        doc = _doc("Alpha block.\n\nMiddle block here.\n\nOmega block.")
        flag = [MapBlock(block_id="B1", page_number=1, text="Middle block here.",
                          node_id=None, span_hash="h")]
        index = {1: ["Alpha block.", "Middle block here.", "Omega block."]}
        out = expand_paragraph_window(doc, flag, radius=1, page_block_index=index)
        self.assertEqual(out, ["[Page 1] Alpha block.", "[Page 1] Omega block."])
        for disp in out:
            self.assertIn(disp.split("] ", 1)[1], doc.pages[0].text)

    def test_gates_and_dedup(self):
        doc = _doc("Alpha block.\n\nMiddle block here.\n\nOmega block.")
        flag = [MapBlock(block_id="B1", page_number=1, text="no such block",
                          node_id=None, span_hash="h")]
        index = {1: ["Alpha block.", "Middle block here.", "Omega block."]}
        self.assertEqual(expand_paragraph_window(doc, flag, radius=1, page_block_index=index), [])
        self.assertEqual(expand_paragraph_window(doc, [], radius=1, page_block_index=index), [])
        real = [MapBlock(block_id="B1", page_number=1, text="Middle block here.",
                          node_id=None, span_hash="h")]
        self.assertEqual(expand_paragraph_window(doc, real, radius=0, page_block_index=index), [])
        self.assertEqual(expand_paragraph_window(doc, real, radius=1, max_extra_chars=0,
                                                 page_block_index=index), [])
        out = expand_paragraph_window(doc, real, radius=1, page_block_index=index,
                                      seen_prefixes={"alpha block."})
        self.assertEqual(out, ["[Page 1] Omega block."])

    def test_real_index_path_splits_long_paragraphs(self):
        paras = [f"Paragraph {i} " + ("filler sentence here. " * 14) for i in range(3)]
        doc = _doc("\n\n".join(paras))
        flag = [MapBlock(block_id="B1", page_number=1, text=paras[1], node_id=None, span_hash="h")]
        out = expand_paragraph_window(doc, flag, radius=1)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].endswith(paras[0].strip()) and out[1].endswith(paras[2].strip()))


CHAIN_TXT = "\n".join([
    "Section 1. Definitions.",
    '"Covered Service" means the Metering Service described in Section 2.',
    "Section 2. Metering.",
    '"Metering Service" means usage tracking under the Uptime Warranty.',
    "Section 3. Uptime Warranty.",
    '"Uptime Warranty" means ninety-nine percent uptime per month.',
])


class TestCrossDefinitionPull(unittest.TestCase):
    def test_chain_resolves_with_exact_entries(self):
        doc = _doc(CHAIN_TXT)
        g = build_graph(doc)
        res = pull_cross_definition_context(
            g, ["1"], ['"Covered Service" means the Metering Service'],
            max_chars=3500, extra_turns=2)
        self.assertEqual(set(res["definitions"]),
                         {"Covered Service", "Metering Service", "Uptime Warranty"})
        for _, _, text in res["entries"]:
            sentence = str(text).split("] ", 1)[-1]
            self.assertIn(sentence, doc.pages[0].text)

    def test_turns_and_budget_bounded(self):
        g = build_graph(_doc(CHAIN_TXT))
        one = pull_cross_definition_context(g, ["1"], ['"Covered Service" means x'], extra_turns=0)
        self.assertEqual(one["turns"], 1)
        small = pull_cross_definition_context(
            g, ["1"], ['"Covered Service" means the Metering Service'],
            max_chars=900, extra_turns=2)
        total = sum(len(str(t)) for _, _, t in small["entries"])
        self.assertLessEqual(total, 900)
        self.assertGreaterEqual(small["turns"], 1)


def _aligned_bundle():
    d0 = Document(format="PDF", pages=[Page(number=1, text="Total Operating Revenue 1000")])
    d1 = Document(format="PDF", pages=[Page(number=1, text="Total Operating Revenues 1001")])
    ev = {"alias_row_key": "total operating revenues", "canonical_row_key": "total operating revenue",
          "label_a": "Total Operating Revenue", "label_b": "Total Operating Revenues",
          "verbatim_a": "Total Operating Revenue 1000", "verbatim_b": "Total Operating Revenues 1001",
          "page_a": 1, "page_b": 1, "doc_a": "d0", "doc_b": "d1",
          "shared_periods": ["2024"], "score": 0.95, "methods": ["numeric_tight"]}
    item = {"row_key": "total operating revenue", "period_key": "2024", "status": "UNCHANGED",
            "decision": "VERIFIED", "grounded": True, "value": 1000.0, "raw_value": "1000",
            "doc_id": "d0", "page_number": 1, "verbatim": "Total Operating Revenue 1000",
            "alignment_evidence": dict(ev)}
    recon = {"decision": "VERIFIED", "doc_ids": ["d0", "d1"], "restated_count": 0,
             "unchanged_count": 1, "drift_count": 0, "baseline_mismatch_count": 0,
             "items": [item], "alias_map": {"total operating revenues": "total operating revenue"},
             "aligned_count": 1, "alignment_evidence": {"total operating revenues": dict(ev)}}
    docs = {"d0": d0, "d1": d1}
    bundle = export_corpus_proof(docs, {}, tables_reconciliation=recon,
                                 coverage_by_doc={"d0": _cov(), "d1": _cov()})
    return bundle, docs


class TestCorpusProofAlignmentEvidence(unittest.TestCase):
    def test_legit_aligned_bundle_verifies(self):
        bundle, docs = _aligned_bundle()
        ver = verify_corpus_proof(bundle, docs)
        self.assertTrue(ver["ok"], ver["errors"])

    def test_stripped_per_item_evidence_rejected(self):
        import copy
        for side in ("verbatim_a", "doc_a", "verbatim_b", "doc_b"):
            bundle, docs = _aligned_bundle()
            t = copy.deepcopy(bundle)
            t["tables_reconciliation"]["items"][0]["alignment_evidence"][side] = ""
            self.assertFalse(verify_corpus_proof(t, docs)["ok"], side)

    def test_top_level_evidence_tamper_rejected(self):
        import copy
        bundle, docs = _aligned_bundle()
        t = copy.deepcopy(bundle)
        t["tables_reconciliation"]["alignment_evidence"]["total operating revenues"]["verbatim_a"] = (
            "FABRICATED QUOTE NOT IN DOC")
        self.assertFalse(verify_corpus_proof(t, docs)["ok"])
        t = copy.deepcopy(bundle)
        t["tables_reconciliation"]["alignment_evidence"]["total operating revenues"]["verbatim_b"] = ""
        self.assertFalse(verify_corpus_proof(t, docs)["ok"])


if __name__ == "__main__":
    unittest.main()
