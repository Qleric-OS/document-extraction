"""Unit tests for Phase 4 Leg 13: SpanIndex, lazy reorder parity, BM25+, DenseReranker/RRF, adaptive budgeting."""
from __future__ import annotations

import io
import unittest

import fitz

from qleric import parse, query
from qleric.documents import Document, Page
from qleric.ingest.pdf import check_reorder_lazy_pages
from qleric.layout.sections import find_section, prepare_section_index
from qleric.packs import CONTRACT_FIELDS
from qleric.primitives.period import indefinite_term, stated_end, term_end
from qleric.retrieval import (
    BM25PlusIndex,
    DenseReranker,
    OnnxDenseReranker,
    _targeted_context,
    rerank_candidates,
    rrf_fuse,
)
from qleric.span.index import MASK_DIGIT, SpanIndex, infer_pattern_clauses
from qleric.span.scoring import score
from qleric.span.selection import _score_span_compiled, compile_field


def _make_pdf(pages_spec: list[list[tuple[float, float, str]]]) -> bytes:
    doc = fitz.open()
    for items in pages_spec:
        page = doc.new_page(width=612, height=792)
        for x, y, text in items:
            page.insert_text((x, y), text, fontsize=10)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


class TestSpanIndexParity(unittest.TestCase):
    def test_infer_pattern_clauses_soundness(self):
        # Optional digit + unrestricted branch must stay unconstrained ((0, ()),)
        cl_unbounded = infer_pattern_clauses((r"(?:\d+|[a-z]+)",))
        self.assertEqual(cl_unbounded, ((0, ()),))
        # Disjunction with literal preserves non-digit alternative accurately
        cl_lit = infer_pattern_clauses((r"(?:\d+|unknown)",))
        self.assertIn((0, ("unknown",)), cl_lit)
        cl_dig = infer_pattern_clauses((r"\b\d{4}-\d{2}-\d{2}\b",))
        self.assertNotEqual(cl_dig, ((0, ()),))
        self.assertTrue(any((m & MASK_DIGIT) for m, _ in cl_dig))

    def test_bruteforce_vs_indexed_zero_diff(self):
        # Exercises short labels, fuzzy typo, value_first, headings, couple, resolve, demote
        text = (
            "HEADER PAGE ONE\n"
            "Effective Dtae: March 15, 2024\n"
            "Expiraton Date: 12/31/2026\n"
            "Goverming Law\n"
            "This instrument shall be governed by the laws of the State of Delaware.\n"
            "Registered address: 100 Main Street, 99999\n"
            "Amount due: $45,000.00\n"
            "Contact email: legal@example.org\n"
            "Termination thereof shall follow statutory rules thereunder.\n"
        )
        doc = Document(format="TXT", pages=[Page(number=1, text=text)])
        fields = [
            f for f in CONTRACT_FIELDS
            if f["name"] in ("agreement_date", "effective_date", "expiration_date", "governing_law")
        ]
        # Verify indexed query matches brute-force _score_span_compiled sweep on every span
        res = query(doc, fields, deep=False)
        from qleric import local

        cands = local.candidates(doc.body_text)
        sidx = SpanIndex(cands)
        for f in fields:
            cf = compile_field(f)
            ranked = f.get("tie_break", "doc_order") == "anchor"
            ci, vf_set, c_set, t_set = sidx.candidate_flags(cf, 55.0)
            ci_set = set(ci)
            for idx_i, sp in enumerate(cands):
                if cf["reject_span_re"] and cf["reject_span_re"].search(sp):
                    continue
                s_brute, m_brute, raw_brute = _score_span_compiled(
                    sp, cf, min_threshold=55.0, need_low_raw=ranked,
                )
                if s_brute > 55.0:
                    self.assertIn(idx_i, ci_set, f"Span dropped by index for {f['name']}: {sp!r}")
                    s_idx, m_idx, raw_idx = _score_span_compiled(
                        sp, cf, min_threshold=55.0, need_low_raw=ranked,
                        label_low=sidx.labels_low[idx_i],
                        span_low=sidx.spans_low[idx_i],
                        check_vf=(idx_i in vf_set),
                        check_couple=(bool(cf["couple_res"]) and idx_i in c_set),
                        check_trig=(bool(cf["trig_res"]) and idx_i in t_set),
                    )
                    self.assertAlmostEqual(s_idx, s_brute)
                    self.assertEqual(m_idx, m_brute)
                    self.assertAlmostEqual(raw_idx, raw_brute)
        self.assertTrue(res["fields"]["effective_date"]["grounded"])
        self.assertTrue(res["fields"]["governing_law"]["grounded"])


class TestLazyReorderParity(unittest.TestCase):
    def test_single_column_skips_full_materialization(self):
        raw = _make_pdf([
            [
                (50, 72, "MASTER SERVICES AGREEMENT"),
                (50, 100, "Effective Date: January 10, 2024"),
                (50, 130, "Governing Law: This agreement is governed by the laws of the State of New York."),
            ]
        ])
        de = parse(raw, "pdf", lazy=False)
        dl = parse(raw, "pdf", lazy=True)
        fields = [f for f in CONTRACT_FIELDS if f["name"] in ("effective_date", "governing_law")]
        re_res = query(de, fields, raw, deep=False)
        rl_res = query(dl, fields, raw, deep=False)
        for name in ("effective_date", "governing_law"):
            self.assertEqual(rl_res["fields"][name].get("value"), re_res["fields"][name].get("value"))
            self.assertEqual(rl_res["fields"][name].get("verbatim"), re_res["fields"][name].get("verbatim"))
            self.assertEqual(rl_res["fields"][name].get("page_number"), re_res["fields"][name].get("page_number"))
        self.assertEqual(dl.__dict__.get("_lazy_materialized", set()), set())
        self.assertIn(1, dl.__dict__.get("_lazy_reordered", set()))

    def test_multicolumn_lazy_reorder_triggers_cleanly(self):
        # Two wide columns on page 1 so column reorder changes text order vs raw stream
        left = [
            (40, 80 + i * 16, f"Left line {i}: operational details and payment schedules.")
            for i in range(18)
        ]
        right = [
            (320, 80 + i * 16, txt)
            for i, txt in enumerate(
                ["Effective Date: February 2, 2025"]
                + [f"Right line {j}: additional standard covenants and notices." for j in range(17)]
            )
        ]
        raw = _make_pdf([left + right])
        de = parse(raw, "pdf", lazy=False)
        dl = parse(raw, "pdf", lazy=True)
        fields = [f for f in CONTRACT_FIELDS if f["name"] == "effective_date"]
        re_res = query(de, fields, raw, deep=False)
        rl_res = query(dl, fields, raw, deep=False)
        self.assertEqual(rl_res["fields"]["effective_date"]["value"], re_res["fields"]["effective_date"]["value"])
        self.assertEqual(rl_res["fields"]["effective_date"]["page_number"], re_res["fields"]["effective_date"]["page_number"])
        self.assertFalse(check_reorder_lazy_pages(dl, [1]))


class TestBM25AndHybridReranker(unittest.TestCase):
    def test_small_doc_positive_idf(self):
        # N=1 and df==N boilerplate must keep IDF > 0 and scores > 0
        idx1 = BM25PlusIndex(["Total aggregate sum equals $500,000 under section 7."])
        self.assertGreater(idx1.idf("aggregate"), 0.0)
        sc1 = idx1.score_query(["aggregate", "sum"])
        self.assertGreater(sc1[0][0], 0.0)

        idx2 = BM25PlusIndex([
            "Common header alpha beta",
            "Common header alpha gamma exclusive obligation clause",
        ])
        self.assertGreater(idx2.idf("common"), 0.0)
        self.assertGreater(idx2.idf("exclusive"), idx2.idf("common"))

    def test_operative_clause_outranks_short_stub(self):
        stub = "See exclusiv."
        clause = (
            "Section 9.2 Exclusivity Obligation. Vendor grants exclusive worldwide distribution rights "
            "and agrees not to distribute competing widgets in the Territory during the Term."
        )
        idx = BM25PlusIndex([stub, clause], titles=["", "Section 9.2 Exclusivity Obligation"])
        scores = idx.score_query(["exclusive", "exclusivity obligation", "Territory"])
        self.assertGreater(scores[1][0], scores[0][0])
        self.assertTrue(scores[1][1])  # exact phrase / title anchor flagged

    def test_dense_reranker_protocol_top30_and_pinning(self):
        class AdversarialReranker:
            def __init__(self) -> None:
                self.seen_count = 0

            def score(self, query: str, passages):
                self.seen_count = len(passages)
                # Deliberately score rank-0 exact match lowest
                return [0.01 if i == 0 else float(i + 1) for i in range(len(passages))]

        rr = AdversarialReranker()
        self.assertIsInstance(rr, DenseReranker)
        items = [
            (100.0 - i, "f", f"[Page {i + 1}] passage {i}", i == 0)
            for i in range(55)
        ]
        reranked = rerank_candidates("query anchor", items, rr, max_rerank=30, timeout_ms=150.0)
        self.assertEqual(rr.seen_count, 30)
        self.assertEqual(len(reranked), 55)
        # Rank 0 had exact=True, so RRF pinning keeps passage 0 first despite 0.01 dense score
        self.assertIn("passage 0", reranked[0][2])

        # Also test direct rrf_fuse without exact pin vs with pin
        fused_pinned = rrf_fuse([10.0, 5.0, 2.0], [0.1, 0.9, 0.8], exact_flags=[True, False, False], pin_top1_exact=True)
        self.assertEqual(fused_pinned[0], 0)
        fused_unpinned = rrf_fuse([10.0, 5.0, 2.0], [0.1, 0.9, 0.8], exact_flags=[False, False, False], pin_top1_exact=True)
        self.assertEqual(fused_unpinned[0], 1)

        with self.assertRaises(ImportError):
            OnnxDenseReranker()


class TestAdaptiveBudgeting(unittest.TestCase):
    def test_sharp_field_releases_budget_and_zero_starved(self):
        p1 = "Section 1. Confidentiality Notice.\nAll shared blueprints remain confidential for five years."
        p2 = "Section 2. Liability Ceiling Case A.\nAggregate dollar ceiling equals $100,000 unless waived."
        p3 = "Section 3. Liability Ceiling Case B.\nAggregate dollar ceiling increases to $250,000 for willful breach."
        p4 = "Section 4. Liability Ceiling Case C.\nAggregate dollar ceiling exceptions apply to third party claims."
        p5 = "Section 5. Assignment Consent.\nNeither side may transfer rights without prior consent."
        doc = Document(format="TXT", pages=[
            Page(number=1, text=p1),
            Page(number=2, text=p2),
            Page(number=3, text=p3),
            Page(number=4, text=p4),
            Page(number=5, text=p5),
        ])
        fields = [
            {"name": "f_conf", "strategy": "llm", "retrieve": ["confidentiality notice", "blueprints"]},
            {"name": "f_ceil", "strategy": "llm", "retrieve": ["aggregate dollar ceiling", "liability ceiling"]},
            {"name": "f_assign", "strategy": "llm", "retrieve": ["transfer rights", "prior consent"]},
        ]
        ctx, st = _targeted_context(doc, fields, scorer=score, radius=300, snap=True, budget=1200, fair=True, structural=True)
        self.assertLessEqual(len(ctx), 1250)
        self.assertEqual(sum(1 for f in fields if st["fields"][f["name"]]["sent"] == 0), 0)
        self.assertIn("$100,000", ctx)


class TestPeriodAndSectionParity(unittest.TestCase):
    def test_period_and_section_index_parity(self):
        body = (
            "1. DEFINITIONS\nVarious commercial meanings apply throughout.\n\n"
            "2. TERM\nThe initial term of this agreement shall be three (3) years from the Effective Date.\n\n"
            "3. PAYMENT\nAll invoices are net 30 days.\n"
        )
        res = term_end(body, "01/15/2023")
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "1/15/2026")
        s_res = stated_end("This arrangement shall expire on December 31, 2028 unless extended.", "01/15/2023")
        self.assertIsNotNone(s_res)
        self.assertEqual(s_res[0], "12/31/2028")
        i_res = indefinite_term("The agreement shall continue indefinitely until terminated.")
        self.assertIsNotNone(i_res)
        self.assertEqual(i_res[0], "perpetual")

        f_sec = {"name": "term_sec", "strategy": "local", "section": True, "anchors": ["2. TERM", "TERM"]}
        f_stop = {"name": "pay_sec", "strategy": "local", "section": True, "anchors": ["3. PAYMENT", "PAYMENT"]}
        sidx = prepare_section_index(body)
        direct = find_section(body, f_sec, stop_fields=[f_sec, f_stop], scorer=score)
        indexed = find_section(body, f_sec, stop_fields=[f_sec, f_stop], scorer=score, scan_index=sidx)
        self.assertEqual(indexed, direct)


if __name__ == "__main__":
    unittest.main()
