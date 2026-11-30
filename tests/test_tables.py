"""Table dispatcher pins: header match -> rows as items. No PDFs, no key, no LLM.

Pins the verbatim move (core -> qleric.tables): identical behavior through
synthetic Table/Document objects, plus the stdlib-only import gate.

Run: python -m unittest tests.test_tables -v
"""
from __future__ import annotations

import sys
import unittest

import qleric.core as core
import qleric.tables as T
from qleric.ingest.types import Document, Page, Table
from qleric.tables import _table_items


def doc_with(*tables: Table) -> Document:
    return Document(format="pdf", pages=[Page(number=1, text="body")], tables=list(tables))


FIELD = {"name": "line_items", "columns": ["description", "qty", "price"]}


class TestTableItems(unittest.TestCase):
    def test_rows_become_items(self):
        doc = doc_with(Table(page_number=2, headers=["Description", "Qty", "Price"],
                             rows=[["Widgets", "3", "$9.00"]],
                             cells=[[[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]]]))
        (item,) = _table_items(doc, FIELD)
        self.assertEqual(item["description"], "Widgets")
        self.assertEqual(item["qty"], "3")
        self.assertEqual(item["price"], "$9.00")
        self.assertEqual(item["verbatim"], "Widgets 3 $9.00")
        self.assertEqual(item["bboxes"], [[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]])
        self.assertEqual(item["page_number"], 2)

    def test_bboxes_follow_column_order(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Price"],
                             rows=[["W", "3", "$9"]],
                             cells=[["d", "q", "p"]]))
        (item,) = _table_items(doc, FIELD)
        self.assertEqual(item["bboxes"], ["d", "q", "p"])

    def test_needs_two_column_hits(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Notes"],
                             rows=[["W", "x"]], cells=[[0, 1]]))
        self.assertEqual(_table_items(doc, FIELD), [])

    def test_empty_headers_skipped(self):
        doc = doc_with(Table(page_number=1, headers=[],
                             rows=[["W", "3"]], cells=[[0, 1]]))
        self.assertEqual(_table_items(doc, FIELD), [])

    def test_header_substring_and_case(self):
        doc = doc_with(Table(page_number=1, headers=["ITEM DESCRIPTION", "QTY.", "Unit Price"],
                             rows=[["W", "3", "$9"]], cells=[[0, 1, 2]]))
        (item,) = _table_items(doc, FIELD)
        self.assertEqual((item["description"], item["qty"], item["price"]), ("W", "3", "$9"))

    def test_unmapped_column_dropped(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Notes"],
                             rows=[["W", "3", "n"]], cells=[[0, 1, 2]]))
        (item,) = _table_items(doc, FIELD)
        self.assertNotIn("price", item)
        self.assertEqual(item["verbatim"], "W 3")

    def test_short_row_and_missing_cells(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Price"],
                             rows=[["W"]], cells=[]))
        (item,) = _table_items(doc, FIELD)
        self.assertEqual(item["description"], "W")
        self.assertNotIn("qty", item)
        self.assertEqual(item["bboxes"], [])

    def test_all_empty_row_skipped(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Price"],
                             rows=[["  ", "", "  "]], cells=[[0, 1, 2]]))
        self.assertEqual(_table_items(doc, FIELD), [])
    def test_substring_header_maps(self):
        # "total" is a substring of "Subtotal": maps today. Candidate for a
        # future red pair (subtotal is not the line total); do not "fix"
        # without a filed miss.
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Subtotal"],
                             rows=[["W", "3", "$9"]], cells=[[0, 1, 2]]))
        (item,) = _table_items(doc, {"name": "x", "columns": ["description", "qty", "total"]})
        self.assertEqual(item["total"], "$9")

    def test_no_columns_no_items(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty"],
                             rows=[["W", "3"]], cells=[[0, 1]]))
        self.assertEqual(_table_items(doc, {"name": "x"}), [])

    def test_cells_stripped(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Price"],
                             rows=[["  W  ", "3", "$9"]], cells=[[0, 1, 2]]))
        (item,) = _table_items(doc, FIELD)
        self.assertEqual(item["description"], "W")

    def test_multiple_tables_carry_page(self):
        doc = doc_with(
            Table(page_number=1, headers=["Description", "Qty", "Notes"],
                  rows=[["A", "1", "n"]], cells=[[0, 1, 2]]),
            Table(page_number=4, headers=["Description", "Qty", "Price"],
                  rows=[["B", "2", "$5"]], cells=[[3, 4, 5]]),
        )
        items = _table_items(doc, FIELD)
        self.assertEqual(len(items), 2)
        self.assertEqual([i["page_number"] for i in items], [1, 4])

    def test_no_tables_no_items(self):
        self.assertEqual(_table_items(doc_with(), FIELD), [])

    def test_single_source(self):
        self.assertIs(core._table_items, T._table_items)

    def test_stdlib_only(self):
        import subprocess
        code = ("import sys, qleric.tables; "
                "bad = [m for m in sys.modules if m.split('.')[0] in "
                "{'fitz', 'pymupdf', 'docx', 'PIL', 'tesseract'}]; "
                "print(len(bad)); assert not bad, bad")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
    def test_pack_columns_cover_synonyms(self):
        from qleric.packs import INVOICE_FIELDS
        f = next(f for f in INVOICE_FIELDS if f["name"] == "line_items")
        for c in ["item", "details", "rate", "amt"]:
            self.assertIn(c, f["columns"])

    def test_synonym_headers_map_fully(self):
        cols = ["description", "item", "details", "qty", "quantity",
                "price", "rate", "amount", "amt", "total"]
        doc = doc_with(Table(page_number=1, headers=["Item", "Quantity", "Rate", "Total"],
                             rows=[["W", "2", "$10", "$20"]], cells=[[0, 1, 2, 3]]))
        (item,) = _table_items(doc, {"name": "x", "columns": cols})
        self.assertEqual((item["item"], item["quantity"], item["rate"], item["total"]),
                         ("W", "2", "$10", "$20"))
    def test_collision_veto_skips_table(self):
        # All columns claim header 0 (spanning cell): abstain, not garbage.
        doc = doc_with(Table(page_number=1, headers=["Description Qty Price"],
                             rows=[["W", "2", "$10"]], cells=[[0, 1, 2]]))
        self.assertEqual(_table_items(doc, {"name": "x", "columns": ["description", "qty", "price"]}), [])

    def test_partial_collision_still_skips(self):
        doc = doc_with(Table(page_number=1, headers=["Qty Price", "Notes"],
                             rows=[["2", "n"]], cells=[[0, 1]]))
        self.assertEqual(_table_items(doc, {"name": "x", "columns": ["qty", "price"]}), [])
    def test_footer_row_skipped(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Unit Price", "Amount"],
                             rows=[["Widget A", "2", "$100", "$200"],
                                     ["Subtotal", "", "", "$200"],
                                     ["Tax (8%)", "", "", "$16"],
                                     ["Total Due", "", "", "$216"]],
                             cells=[[0, 1, 2, 3]] * 4))
        items = _table_items(doc, {"name": "x", "columns": ["description", "qty", "price", "amount"]})
        self.assertEqual([i["description"] for i in items], ["Widget A"])

    def test_full_row_with_total_name_kept(self):
        # A real item that happens to be named Total*: full row survives.
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Unit Price", "Amount"],
                             rows=[["Total Body Plan", "1", "$5", "$5"]], cells=[[0, 1, 2, 3]]))
        (item,) = _table_items(doc, {"name": "x", "columns": ["description", "qty", "price", "amount"]})
        self.assertEqual(item["description"], "Total Body Plan")

    def test_sparse_nonfooter_row_kept(self):
        doc = doc_with(Table(page_number=1, headers=["Description", "Qty", "Unit Price", "Amount"],
                             rows=[["Gift note", "", "", ""]], cells=[[0, 1, 2, 3]]))
        (item,) = _table_items(doc, {"name": "x", "columns": ["description", "qty", "price", "amount"]})
        self.assertEqual(item["description"], "Gift note")
    def test_no_label_column_skips_table(self):
        # Terms/decoy table: 2 hits but no item-name column.
        doc = doc_with(Table(page_number=1, headers=["Price Adjustment", "Deposit Total"],
                             rows=[["+2%", "$18"]], cells=[[0, 1]]))
        f = {"name": "x", "columns": ["price", "total"],
             "label_columns": ["description", "item", "details"]}
        self.assertEqual(_table_items(doc, f), [])

    def test_label_via_synonym_keeps_table(self):
        doc = doc_with(Table(page_number=1, headers=["Item", "Rate"],
                             rows=[["W", "$10"]], cells=[[0, 1]]))
        f = {"name": "x", "columns": ["item", "rate"],
             "label_columns": ["description", "item", "details"]}
        (item,) = _table_items(doc, f)
        self.assertEqual(item["item"], "W")

    def test_no_label_key_keeps_old_behavior(self):
        # Fields without label_columns are unaffected by the rule.
        doc = doc_with(Table(page_number=1, headers=["Price Adjustment", "Deposit Total"],
                             rows=[["+2%", "$18"]], cells=[[0, 1]]))
        items = _table_items(doc, {"name": "x", "columns": ["price", "total"]})
        self.assertEqual(len(items), 1)
    def test_pack_covers_units(self):
        from qleric.packs import INVOICE_FIELDS
        f = next(f for f in INVOICE_FIELDS if f["name"] == "line_items")
        self.assertIn("units", f["columns"])
        self.assertIn("units", f["label_columns"])

    def test_pack_covers_article(self):
        from qleric.packs import INVOICE_FIELDS
        f = next(f for f in INVOICE_FIELDS if f["name"] == "line_items")
        self.assertIn("article", f["columns"])
        self.assertIn("article", f["label_columns"])

    def test_article_header_maps_fully(self):
        cols = ["description", "item", "details", "article", "qty", "quantity", "units",
                "price", "rate", "amount", "amt", "total"]
        doc = doc_with(Table(page_number=1, headers=["Article No.", "Qty", "Unit Price", "Total"],
                             rows=[["EG7597", "1", "249,95", "249,95"]], cells=[[0, 1, 2, 3]]))
        f = {"name": "x", "columns": cols,
             "label_columns": ["description", "item", "details", "article", "units"]}
        (item,) = _table_items(doc, f)
        self.assertEqual((item["article"], item["qty"], item["price"], item["total"]),
                         ("EG7597", "1", "249,95", "249,95"))

    def test_units_header_maps_and_labels(self):
        cols = ["description", "item", "details", "qty", "quantity", "units",
                "price", "rate", "amount", "amt", "total"]
        doc = doc_with(Table(page_number=1, headers=["Service", "Units", "Unit price", "Amount"],
                             rows=[["API calls", "52215", "$0.01", "$5.22"]], cells=[[0, 1, 2, 3]]))
        f = {"name": "x", "columns": cols,
             "label_columns": ["description", "item", "details", "units"]}
        (item,) = _table_items(doc, f)
        self.assertEqual((item["units"], item["price"], item["amount"]), ("52215", "$0.01", "$5.22"))
        self.assertNotIn("description", item)

    def test_footer_word_in_unmapped_column_skipped(self):
        # Footer label sits in an unmapped column: row-wide check still catches it.
        doc = doc_with(Table(page_number=1, headers=["Service", "Units", "Unit price", "Amount"],
                             rows=[["API calls", "52215", "$0.01", "$5.22"],
                                     ["Subtotal", "", "", "$5.22"]], cells=[[0, 1, 2, 3]] * 2))
        f = {"name": "x",
             "columns": ["description", "item", "details", "qty", "quantity", "units",
                         "price", "rate", "amount", "amt", "total"],
             "label_columns": ["description", "item", "details", "units"]}
        items = _table_items(doc, f)
        self.assertEqual(len(items), 1)
    def test_nameless_row_with_footer_word_skipped(self):
        # No item-name columns mapped, summary vocabulary in the row: footer.
        doc = doc_with(Table(page_number=1, headers=["Service", "Units", "Unit price", "Amount"],
                             rows=[["", "50", "$0.02", "Tax $1.00"]], cells=[[0, 1, 2, 3]]))
        f = {"name": "x", "columns": ["description", "units", "price", "amount"],
             "label_columns": ["units"]}
        self.assertEqual(_table_items(doc, f), [])

    def test_named_partial_row_with_footer_word_kept(self):
        # A real partial item that happens to mention tax: name + 3 values survive.
        doc = doc_with(Table(page_number=1, headers=["Description", "Units", "Unit price", "Amount"],
                             rows=[["Tax consulting", "1", "", "$5"]], cells=[[0, 1, 2, 3]]))
        f = {"name": "x", "columns": ["description", "units", "price", "amount"],
             "label_columns": ["description", "units"]}
        (item,) = _table_items(doc, f)
        self.assertEqual(item["description"], "Tax consulting")
    def test_golden_boxes_share_row_band(self):
        # Regression: fitz column-major cells were chunked as row-major,
        # scattering every item's boxes across all rows.
        from qleric import parse, query
        from qleric.packs import INVOICE_FIELDS
        lf = [f for f in INVOICE_FIELDS if f["name"] == "line_items"]
        doc = parse(open("samples/golden/invoice_table.pdf", "rb").read(), "pdf")
        items = query(doc, lf, None)["fields"]["line_items"]["value"]
        self.assertEqual(len(items), 2)
        bands = []
        for it in items:
            ys = {round(b[1]) for b in it["bboxes"]}
            self.assertEqual(len(ys), 1, f"item boxes span rows: {it['bboxes']}")
            bands.append(next(iter(ys)))
        self.assertNotEqual(bands[0], bands[1])

    def test_nameless_row_dropped(self):
        # Subheader/footer/address rows carry no item name even when other cells match.
        f = {"name": "x", "columns": ["description", "item", "details", "article", "qty", "price", "amount"],
             "label_columns": ["description", "item", "details", "article"]}
        doc = doc_with(Table(page_number=1, headers=["Article No.", "Qty", "Unit Price", "Total"],
                             rows=[["", "", "(Net)", "GBP"],
                                     ["EG7597", "1", "208,29", "249,95"]], cells=[[0, 1, 2, 3], [0, 1, 2, 3]]))
        items = _table_items(doc, f)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["article"], "EG7597")

    def test_nameless_check_needs_label_column(self):
        # No name columns mapped: old behavior preserved (partial rows kept).
        f = {"name": "x", "columns": ["qty", "price", "amount"]}
        doc = doc_with(Table(page_number=1, headers=["Qty", "Price", "Amount"],
                             rows=[["", "1", "$5"]], cells=[[0, 1, 2]]))
        (item,) = _table_items(doc, f)
        self.assertEqual(item["qty"], "")
        self.assertEqual(item["price"], "1")
        self.assertEqual(item["amount"], "$5")


class TestDomainSplit(unittest.TestCase):
    """Extraction-branches invariant: mechanism packages know no domain.

    Invoice words (and every other pack's vocabulary) live in qleric/packs
    only. If a future edit smuggles a domain synonym into the mechanism to
    fix a table, this test fails and the fix belongs in the pack instead.
    """
    MECH = ["qleric/tables", "qleric/span", "qleric/normalize"]
    DOMAIN_WORDS = ["invoice", "seller", "buyer", "vendor", "receipt",
                    "sku", "paypal", "stripe", "resume", "pii", "contract"]

    def test_no_domain_imports(self):
        import subprocess
        code = ("import sys, qleric.tables, qleric.span; "
                "bad = [m for m in sys.modules if m == 'qleric.packs' "
                "or m.startswith('qleric.packs.')]; "
                "print(len(bad)); assert not bad, bad")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_no_domain_words(self):
        import pathlib
        import re
        pat = re.compile(r"\b(%s)\b" % "|".join(self.DOMAIN_WORDS), re.I)
        root = pathlib.Path(__file__).resolve().parent.parent
        bad = []
        for rel in self.MECH:
            p = root / rel
            files = [p] if p.suffix == ".py" else sorted(p.glob("*.py"))
            for f in files:
                if f.name == "__init__.py":
                    continue
                hits = [(i, ln.strip()) for i, ln in enumerate(f.read_text().splitlines(), 1)
                        if pat.search(ln)]
                bad.extend("%s:%d: %s" % (f.name, i, ln) for i, ln in hits)
        self.assertEqual(bad, [])


class TestHeaderFusion(unittest.TestCase):
    """Leading non-data rows join the header block; values never do."""

    def test_multiline_header_row_fuses(self):
        doc = doc_with(Table(page_number=1, headers=["Payments Due by Period", "Total"],
                             rows=[["Less than 1 year", "Total"],
                                   ["$ 1,362", "$1,726,362"],
                                   ["34,541", "120,791"]],
                             cells=[[0, 0]] * 3))
        items = _table_items(doc, {"name": "line_items", "columns": ["payment", "total"]})
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["payment"], "$ 1,362")

    def test_money_lead_row_never_fuses(self):
        doc = doc_with(Table(page_number=1, headers=["Issued", "(millions)"],
                             rows=[["Opening", "(106) 1,328"],
                                   ["Sold", "5 5"]],
                             cells=[[0, 0]] * 2))
        items = _table_items(doc, {"name": "line_items", "columns": ["issued", "millions"]})
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["issued"], "Opening")

    def test_numeric_token_rule(self):
        from qleric.tables.tables import _is_data_row
        self.assertFalse(_is_data_row(["Less than 1 year", "Total"]))
        self.assertFalse(_is_data_row(["Sep. 30, 2014 (1)"]))
        self.assertTrue(_is_data_row(["Vesting", "1 1"]))
        self.assertTrue(_is_data_row(["Widgets", "6.66"]))
        self.assertTrue(_is_data_row(["Rate", "(3.5)"]))
        self.assertTrue(_is_data_row(["Price", "£115.00"]))
        self.assertTrue(_is_data_row(["Qty", "208,29"]))

    def test_prefer_heads_never_vetoes_working_table(self):
        doc = doc_with(Table(page_number=1, headers=["A x", "B"],
                             rows=[["b word", ""],
                                   ["10", "20"]],
                             cells=[[0, 0]] * 2))
        items = _table_items(doc, {"name": "line_items", "columns": ["x", "b"]})
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["x"], "10")

    def test_ragged_row_stops_fusion(self):
        doc = doc_with(Table(page_number=1, headers=["H1", "H2"],
                             rows=[["only one"],
                                   ["a", "b"]],
                             cells=[[0, 0]] * 2))
        items = _table_items(doc, {"name": "line_items", "columns": ["h1", "h2"]})
        self.assertEqual(len(items), 2)

    def test_dateless_table_keeps_every_row(self):
        doc = doc_with(Table(page_number=1, headers=["Milestone", "Owner"],
                             rows=[["Kickoff", "Ann"],
                                   ["Launch", "Bo"]],
                             cells=[[0, 0]] * 2))
        items = _table_items(doc, {"name": "line_items", "columns": ["milestone", "owner"]})
        self.assertEqual(len(items), 2)

    def test_fragment_row_fuses_only_with_data_below(self):
        kw = {"name": "line_items", "columns": ["volume", "price"]}
        frag = Table(page_number=1, headers=["Volume1 Structural", "Price"],
                     rows=[["Changes", "Geographic Mix"]],
                     cells=[[0, 0]])
        self.assertEqual(len(_table_items(doc_with(frag), kw)), 1)  # guard: untouched
        fused = Table(page_number=1, headers=["Volume1 Structural", "Price"],
                      rows=[["Changes", "Geographic Mix"],
                            ["3", "4"]],
                      cells=[[0, 0]] * 2)
        items = _table_items(doc_with(fused), kw)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["volume"], "3")

    def test_prose_table_never_initiates_from_fused_text(self):
        doc = doc_with(Table(page_number=1, headers=["(i)", "During the Term"],
                             rows=[["(ii)", "A Royalty obligation shall accrue"],
                                   ["(iii)", "Payment is due within 30 days"],
                                   ["(iv)", "Totals $500 on delivery"]],
                             cells=[[0, 0]] * 3))
        items = _table_items(doc, {"name": "line_items",
                                   "columns": ["contract year", "royalty", "payment"]})
        self.assertEqual(items, [])

    def test_short_fused_labels_may_initiate_the_match(self):
        doc = doc_with(Table(page_number=1, headers=["(i)", "Terms"],
                             rows=[["(ii)", "Royalty accrues"],
                                   ["(iii)", "Payment due now"],
                                   ["(iv)", "Cash $500 paid"]],
                             cells=[[0, 0]] * 3))
        items = _table_items(doc, {"name": "line_items",
                                   "columns": ["contract year", "royalty", "payment"]})
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["royalty"], "Cash $500 paid")




if __name__ == "__main__":
    unittest.main()


