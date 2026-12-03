"""Unit tests for merged/spanning cells, compound columns, value-headed rows, and all_columns."""
from __future__ import annotations

import unittest

from qleric.ingest.types import Document, Page, Table
from qleric.tables.segments import expand_spanning_grid
from qleric.tables.tables import _is_value_headed, _table_items


def _doc(*tables: Table) -> Document:
    return Document(format="PDF", pages=[Page(number=1, text="doc")], tables=list(tables))


class TestMergedAndValueHeadedTables(unittest.TestCase):
    def test_expand_spanning_split_vs_group_propagation(self):
        # Case A: missing header verticals in tab_merged -> wide-gap words split cleanly
        data = [["Description Qty / Price Amount", None, None], ["Gadget C", "7 @ $25.50", "$178.50"]]
        rects = [
            (72.0, 150.0, 542.0, 170.0),
            (72.0, 170.0, 302.0, 190.0), (302.0, 170.0, 452.0, 190.0), (452.0, 170.0, 542.0, 190.0),
        ]
        words = [
            (76.0, 153.0, 126.0, 167.0, "Description"),
            (306.0, 153.0, 321.0, 167.0, "Qty"),
            (324.0, 153.0, 327.0, 167.0, "/"),
            (330.0, 153.0, 353.0, 167.0, "Price"),
            (456.0, 153.0, 490.0, 167.0, "Amount"),
        ]
        grid, rgrid = expand_spanning_grid(data, rects, words=words)
        self.assertEqual(grid[0], ["Description", "Qty / Price", "Amount"])
        self.assertEqual(len(rgrid), 2)

        # Case B: true spanning group header + rowspan body label
        data2 = [
            ["Metric", "FY Comparison", None],
            ["Alpha", "10", "20"],
            [None, "11", "22"],
            ["Section B", None, None],
        ]
        rects2 = [
            (0, 0, 100, 20), (100, 0, 300, 20),
            (0, 20, 100, 60), (100, 20, 200, 40), (200, 20, 300, 40),
            (100, 40, 200, 60), (200, 40, 300, 60),
            (0, 60, 300, 80),
        ]
        words2 = [(175, 4, 190, 16, "FY"), (194, 4, 240, 16, "Comparison")]
        grid2, _ = expand_spanning_grid(data2, rects2, words=words2)
        self.assertEqual(grid2[0], ["Metric", "FY Comparison", "FY Comparison"])
        self.assertEqual(grid2[1], ["Alpha", "10", "20"])
        self.assertEqual(grid2[2], ["Alpha", "11", "22"])
        self.assertEqual(grid2[3], ["Section B", "", ""])

    def test_compound_column_split_and_veto_preserved(self):
        field = {
            "name": "line_items",
            "strategy": "table",
            "columns": {
                "description": ["description"],
                "qty": ["qty"],
                "price": ["price"],
                "amount": ["amount"],
            },
            "label_columns": ["description", "qty"],
        }
        doc = _doc(Table(
            page_number=1,
            headers=["Description", "Qty / Price", "Amount"],
            rows=[["Gadget C", "7 @ $25.50", "$178.50"], ["Support D", "5 @ $899.99", "$4,499.95"]],
            cells=[[[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]]] * 2,
        ))
        items = _table_items(doc, field)
        self.assertEqual(len(items), 2)
        self.assertEqual((items[0]["description"], items[0]["qty"], items[0]["price"], items[0]["amount"]),
                         ("Gadget C", "7", "$25.50", "$178.50"))

        # Ambiguous non-compound collision keeps veto=True
        bad_doc = _doc(Table(page_number=1, headers=["Description Qty Price"], rows=[["W", "2", "$10"]]))
        self.assertEqual(_table_items(bad_doc, {"name": "x", "columns": ["description", "qty", "price"]}), [])

    def test_value_headed_promotion_and_unit_caption_guard(self):
        groups = [("label", ["label"]), ("total", ["total"])]
        self.assertFalse(_is_value_headed(["Category", "$ in millions", "(1)"], [["Cash", "$100", "2"]], groups, ["label"]))
        self.assertFalse(_is_value_headed(["Entity", "2020", "2019"], [["Alpha", "$10", "$8"]], groups, ["label"]))
        self.assertTrue(_is_value_headed(["Operational Assistance", "Per Hour", "$89.10"],
                                         [["SmartHands", "Per Hour", "$188.02"]], groups, ["label"]))

        doc = _doc(Table(
            page_number=1,
            headers=["Operational Assistance", "Per Hour", "$89.10"],
            rows=[["SmartHands", "Per Hour", "$188.02"], ["Operational DBA", "Per Hour", "$204.37"]],
            cells=[[[0, 10, 1, 20], [1, 10, 2, 20], [2, 10, 3, 20]]] * 2,
            header_cells=[[0, 0, 1, 10], [1, 0, 2, 10], [2, 0, 3, 10]],
        ))
        items = _table_items(doc, {"name": "line_items", "strategy": "table", "series": True,
                                   "columns": {"label": ["account"], "total": ["total"]}, "label_columns": ["label"]})
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["label"], "Operational Assistance")
        self.assertIn("$89.10", items[0]["verbatim"])

    def test_all_columns_mode(self):
        doc = _doc(Table(
            page_number=1,
            headers=["Method", "Accuracy", "Accuracy"],
            rows=[["Baseline", "75.0%", "74.0%"], ["Ours", "88.2%", "87.9%"]],
            cells=[[[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]]] * 2,
        ))
        items = _table_items(doc, {"name": "line_items", "strategy": "table", "all_columns": True})
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1]["method"], "Ours")
        self.assertEqual(items[1]["accuracy"], "88.2%")
        self.assertEqual(items[1]["accuracy__2"], "87.9%")


if __name__ == "__main__":
    unittest.main()
