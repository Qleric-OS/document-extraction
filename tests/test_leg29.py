"""Hermetic $0 tests for Leg 29: bitemporal resolve_as_of, 5-hop def unrolling, impact diff."""
from __future__ import annotations

import time
import unittest

from qleric import (
    build_corpus_graph,
    build_temporal_index,
    diff_corpus_versions,
    expand_corpus_closure,
    grounding,
    resolve_as_of,
)
from qleric.documents import Document, Page


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


CAP_FIELD = {
    "name": "liability_cap",
    "strategy": "local",
    "anchors": ["liability shall not exceed"],
    "normalize": r"(\$[0-9,.]+)",
}

BASE_TXT = (
    "Master Services Agreement\nDated March 1, 2024\n"
    "1. Purpose\nThis instrument sets core delivery rules.\n"
    "2. Liability Cap\nProvider liability shall not exceed $1,000,000 per event.\n"
    "3. Cover Note\nSection 2 is cited by Section 9.\n"
    "9. Umbrella\nThe ceiling in Section 2 applies to all work."
)
WAIVER_TXT = (
    "Temporary Waiver of Liability Cap\nDated June 1, 2024\n"
    "This waiver runs from June 1, 2024 through August 31, 2024.\n"
    "Provider liability shall not exceed $2,000,000 per event."
)
AMEND_TXT = (
    "Amendment No. 1\nDated October 1, 2024\n"
    "Section 2 is deleted in its entirety and replaced to read as follows.\n"
    "Provider liability shall not exceed $1,500,000 per event."
)


def _room() -> dict[str, Document]:
    return {"base.txt": _doc(BASE_TXT), "waiver.txt": _doc(WAIVER_TXT), "amend1.txt": _doc(AMEND_TXT)}


class TestResolveAsOf(unittest.TestCase):
    def test_point_in_time_chain(self):
        docs = _room()
        cases = [
            ("2024-02-01", None, None),
            ("2024-04-01", "$1,000,000", "base.txt"),
            ("2024-07-01", "$2,000,000", "waiver.txt"),
            ("2024-08-31", "$2,000,000", "waiver.txt"),
            ("2024-09-01", "$1,000,000", "base.txt"),
            ("2024-11-01", "$1,500,000", "amend1.txt"),
        ]
        for as_of, value, doc_id in cases:
            with self.subTest(as_of=as_of):
                r = resolve_as_of(docs, CAP_FIELD, as_of)
                self.assertEqual(r["value"], value)
                self.assertEqual(r["doc_id"], doc_id)
                self.assertEqual(r["cost_usd"], 0.0)
                if value is not None:
                    self.assertTrue(r["grounded"])
                    self.assertIsNotNone(grounding.locate(r["verbatim"], docs[doc_id].pages, exact=True))

    def test_waiver_snap_back_flag(self):
        docs = _room()
        r = resolve_as_of(docs, CAP_FIELD, "2024-09-15")
        self.assertEqual(r["value"], "$1,000,000")
        self.assertTrue(r["snapped_back"])
        r2 = resolve_as_of(docs, CAP_FIELD, "2024-07-15")
        self.assertEqual(r2["value"], "$2,000,000")
        self.assertFalse(r2["snapped_back"])

    def test_temporal_index_windows(self):
        rules = build_temporal_index(_room(), CAP_FIELD)
        self.assertEqual(len(rules), 3)
        by_doc = {r.doc_id: r for r in rules}
        self.assertEqual((by_doc["base.txt"].valid_from, by_doc["base.txt"].valid_to), ("2024-03-01", None))
        self.assertEqual((by_doc["waiver.txt"].valid_from, by_doc["waiver.txt"].valid_to),
                         ("2024-06-01", "2024-08-31"))
        self.assertEqual(by_doc["waiver.txt"].kind, "waiver")
        self.assertEqual(by_doc["amend1.txt"].valid_from, "2024-10-01")

    def test_filed_as_of_hides_late_backdated_filing(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        # Filed March 1 but backdated to January 15.
        late = _doc("Correction Filing\nFiled March 1, 2024\n"
                    "As of January 15, 2024, the restated cap applies.\n"
                    "Provider liability shall not exceed $900,000 per event.")
        docs = {"base.txt": base, "late.txt": late}
        r_now = resolve_as_of(docs, CAP_FIELD, "2024-02-01")
        self.assertEqual(r_now["value"], "$900,000")
        r_then = resolve_as_of(docs, CAP_FIELD, "2024-02-01", filed_as_of="2024-02-01")
        self.assertEqual(r_then["value"], "$1,000,000")

    def test_pure_suspension_and_recovery(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        susp = _doc("Suspension Notice\nDated April 1, 2024\n"
                    "Section 1 is suspended from April 1, 2024 through May 31, 2024.")
        docs = {"base.txt": base, "susp.txt": susp}
        r = resolve_as_of(docs, CAP_FIELD, "2024-04-15")
        self.assertIsNone(r["value"])
        self.assertTrue(r["suspended"])
        r2 = resolve_as_of(docs, CAP_FIELD, "2024-06-15")
        self.assertEqual(r2["value"], "$1,000,000")
        self.assertTrue(r2["snapped_back"])

    def test_caller_cue_extension_point(self):
        from qleric.packs.temporal_cues import TEMPORAL_FROM_CUES, TEMPORAL_TO_CUES
        base = _doc("Master Terms\nEffective Date: March 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        waiver = _doc("Relief Memo\nEffective Date: June 1, 2024\n"
                      "Temporary relief. This waiver expires August 31, 2024.\n"
                      "Provider liability shall not exceed $2,000,000 per event.")
        docs = {"base.txt": base, "waiver.txt": waiver}
        # Neutral cues alone: no Expiry window parsed (open-ended fallback).
        r_plain = resolve_as_of(docs, CAP_FIELD, "2024-09-01")
        self.assertEqual(r_plain["value"], "$2,000,000")
        # Caller-supplied deal-room vocabulary pins the window + snap-back.
        kw = {"from_cues": TEMPORAL_FROM_CUES, "to_cues": TEMPORAL_TO_CUES}
        r_win = resolve_as_of(docs, CAP_FIELD, "2024-07-01", **kw)
        self.assertEqual((r_win["value"], r_win["valid_to"]), ("$2,000,000", "2024-08-31"))
        r_snap = resolve_as_of(docs, CAP_FIELD, "2024-09-01", **kw)
        self.assertEqual(r_snap["value"], "$1,000,000")
        self.assertTrue(r_snap["snapped_back"])

    def test_filed_beats_dated_for_filed_at(self):
        from qleric.temporal import extract_validity
        both = _doc("Late Filing\nDated January 1, 2024. Filed September 1, 2024.\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        vw = extract_validity(both, "both.txt")
        self.assertEqual(vw["filed_at"], "2024-09-01")
        dated_only = _doc("Plain Instrument\nDated January 1, 2024\n"
                          "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        vw2 = extract_validity(dated_only, "dated.txt")
        self.assertEqual(vw2["filed_at"], "2024-01-01")

    def test_snapped_back_ignores_future_filed_rules(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.")
        late_waiver = _doc("Late-Filed Waiver\nFiled September 1, 2024\n"
                           "This waiver runs from March 1, 2024 through May 1, 2024.\n"
                           "Provider liability shall not exceed $2,000,000 per event.")
        docs = {"base.txt": base, "waiver.txt": late_waiver}
        r = resolve_as_of(docs, CAP_FIELD, "2024-06-15", filed_as_of="2024-07-01")
        self.assertEqual(r["value"], "$1,000,000")
        self.assertFalse(r["snapped_back"])
        self.assertNotIn("$2,000,000", r["superseded"])
        r_full = resolve_as_of(docs, CAP_FIELD, "2024-06-15")
        self.assertEqual(r_full["value"], "$1,000,000")
        self.assertTrue(r_full["snapped_back"])

    def test_invalid_calendar_dates_rejected(self):
        from qleric.temporal import normalize_as_of
        with self.assertRaises(ValueError):
            normalize_as_of("2024-02-31")
        with self.assertRaises(ValueError):
            normalize_as_of("2023-02-29")
        with self.assertRaises(ValueError):
            normalize_as_of("February 31, 2024")
        self.assertEqual(normalize_as_of("2024-02-29"), "2024-02-29")

    def test_anti_waiver_boilerplate_does_not_suspend(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "2. Liability Cap\nProvider liability shall not exceed $500,000 per event.")
        addendum = _doc("Addendum\nDated June 1, 2024\n"
                        "Nothing in this Addendum or Section 2 shall be deemed a waiver "
                        "of any right under Section 2.")
        docs = {"base.txt": base, "addendum.txt": addendum}
        r = resolve_as_of(docs, CAP_FIELD, "2024-07-01")
        self.assertEqual(r["value"], "$500,000")
        self.assertFalse(r["suspended"])
        rules = build_temporal_index(docs, CAP_FIELD)
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].doc_id, "base.txt")

    def test_waiver_mention_without_window_stays_amend(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "2. Liability Cap\nProvider liability shall not exceed $500,000 per event.")
        amend = _doc("Amendment No. 1\nDated June 1, 2024\n"
                     "This amendment supersedes any prior waiver letters.\n"
                     "Section 2 is deleted in its entirety and replaced to read as follows.\n"
                     "Provider liability shall not exceed $600,000 per event.")
        docs = {"base.txt": base, "amend1.txt": amend}
        rules = {r.doc_id: r for r in build_temporal_index(docs, CAP_FIELD)}
        self.assertEqual(rules["amend1.txt"].kind, "amend")
        r = resolve_as_of(docs, CAP_FIELD, "2024-07-01")
        self.assertEqual(r["value"], "$600,000")

    def test_shape_b_suspension_with_numbered_header(self):
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $500,000 per event.")
        susp = _doc("Amendment No. 1\nDated April 1, 2024\n"
                    "The parties hereby suspend the operation of Section 1 "
                    "from April 1, 2024 through May 31, 2024.")
        docs = {"base.txt": base, "susp.txt": susp}
        r = resolve_as_of(docs, CAP_FIELD, "2024-04-15")
        self.assertIsNone(r["value"])
        self.assertTrue(r["suspended"])
        r2 = resolve_as_of(docs, CAP_FIELD, "2024-06-15")
        self.assertEqual(r2["value"], "$500,000")

    def test_bad_as_of_raises(self):
        with self.assertRaises(ValueError):
            resolve_as_of(_room(), CAP_FIELD, "not a date at all xyz")


class TestDefUnrolling(unittest.TestCase):
    def _chain_corpus(self):
        base = _doc(
            "Master Agreement\nDated January 5, 2024\n"
            "1. Scope\nWork under the Alpha Protocol follows Section 2.\n"
            "2. Terms\n\"Alpha Protocol\" means the process defined as \"Beta Framework\".\n"
            "3. Nested\n\"Beta Framework\" means the method set out in Schedule A.\n"
        )
        sched = _doc(
            "Schedule A\nMethod Details\n"
            "This schedule applies the \"Gamma Procedure\" for all work.\n"
            "1. Gamma\n\"Gamma Procedure\" means the steps listed under \"Delta Checklist\".\n"
            "2. Delta\n\"Delta Checklist\" means the items in Exhibit B under \"Epsilon Standard\".\n"
        )
        exh = _doc(
            "Exhibit B\nChecklist Items\n"
            "1. Final\n\"Epsilon Standard\" means calibration within 0.01 units.\n"
        )
        return build_corpus_graph({"base.txt": base, "sched_a.pdf": sched, "exhibit_b.pdf": exh})

    def test_five_hop_cross_doc_closure(self):
        cg = self._chain_corpus()
        t0 = time.perf_counter()
        out = expand_corpus_closure(
            cg, "base.txt", ["Section 1", "Section 2"],
            seed_texts=["Work under the Alpha Protocol follows Section 2."],
            max_chars=6000,
        )
        ms = (time.perf_counter() - t0) * 1000
        blob = "\n".join(e[2] for e in out["entries"])
        for marker in ["Beta Framework", "Gamma Procedure", "Delta Checklist", "Epsilon Standard"]:
            self.assertIn(marker, blob)
            self.assertIn(marker, out["definitions"])
        self.assertLess(ms, 25.0)
        # Every definition entry is grounded in its source instrument.
        for item in out["cross_doc_entries"]:
            if item["kind"] != "definition":
                continue
            pages = cg.docs[item["doc_id"]].doc.pages
            self.assertIsNotNone(grounding.locate(item["verbatim"], pages, exact=True), item["verbatim"])
        for kind, label, text in out["entries"]:
            if kind != "definition" or "#" in label:
                continue
            body = text.split("]", 1)[1].strip() if "]" in text else text
            sample = (body[:80].rsplit(" ", 1)[0] if len(body) > 80 else body).strip()
            pages = cg.docs["base.txt"].doc.pages
            self.assertIsNotNone(grounding.locate(sample, pages, exact=False), sample)

    def test_cycle_terminates(self):
        cyc = _doc(
            "Cyclic Doc\n1. A\n\"Zeta Rule\" means the \"Eta Rule\" applied twice.\n"
            "2. B\n\"Eta Rule\" means the \"Zeta Rule\" applied once.\n"
            "3. Seed\nStart from the \"Zeta Rule\" here.\n"
        )
        cg = build_corpus_graph({"cyc.txt": cyc})
        t0 = time.perf_counter()
        out = expand_corpus_closure(cg, "cyc.txt", ["Section 3"],
                                    seed_texts=["Start from the Zeta Rule here."])
        self.assertLess((time.perf_counter() - t0) * 1000, 25.0)
        self.assertEqual(sorted(out["definitions"]), ["Eta Rule", "Zeta Rule"])

    def test_def_depth_one_preserves_legacy(self):
        cg = self._chain_corpus()
        out = expand_corpus_closure(
            cg, "base.txt", ["Section 1", "Section 2"],
            seed_texts=["Work under the Alpha Protocol follows Section 2."],
            max_chars=6000, def_depth=1,
        )
        self.assertIn("Beta Framework", out["definitions"])
        self.assertNotIn("Epsilon Standard", out["definitions"])

    def test_ping_pong_chain_returns_to_base(self):
        base = _doc(
            "Master Agreement\nDated January 5, 2024\n"
            "1. Scope\nWork under the Alpha Term follows standard terms.\n"
            "2. Beta\n\"Beta Term\" means the item defined as \"Gamma Term\".\n"
        )
        s1 = _doc(
            "Schedule 1\nMethod Details\n"
            "1. Alpha\n\"Alpha Term\" means the item defined as \"Beta Term\".\n"
        )
        s2 = _doc(
            "Schedule 2\nChecklist Items\n"
            "1. Gamma\n\"Gamma Term\" means calibration within 0.01 units.\n"
        )
        cg = build_corpus_graph({"base.txt": base, "sched_1.pdf": s1, "sched_2.pdf": s2})
        out = expand_corpus_closure(
            cg, "base.txt", ["Section 1"],
            seed_texts=["Work under the Alpha Term follows standard terms."],
            max_chars=6000,
        )
        self.assertEqual(out["definitions"], ["Alpha Term", "Beta Term", "Gamma Term"])


class TestImpactDiff(unittest.TestCase):
    def test_numeric_polarity_added_deleted(self):
        v1 = _doc("Agreement\n1. Duty\nThe provider shall deliver weekly reports.\n"
                  "2. Cap\nFees shall not exceed $50,000 per quarter.\n"
                  "8. Legacy\nOld clause kept for history.")
        v2 = _doc("Agreement\n1. Duty\nThe provider shall not deliver weekly reports.\n"
                  "2. Cap\nFees shall not exceed $75,000 per quarter.\n"
                  "3. Extra\nThe provider may audit annually.")
        d = diff_corpus_versions({"a.txt": v1}, {"a.txt": v2})
        self.assertEqual(d["false_grounds"], 0)
        self.assertEqual(d["cost_usd"], 0.0)
        mods = {m["section_id"]: m for m in d["modified"]}
        self.assertIn("1", mods)
        self.assertIn("2", mods)
        self.assertEqual([(n["old_raw"], n["new_raw"]) for n in d["numeric_changes"]],
                         [("$50,000", "$75,000")])
        self.assertEqual([(f["section_id"], f["old_polarity"], f["new_polarity"])
                          for f in d["polarity_flips"]],
                         [("1", "positive", "negative")])
        self.assertEqual([a["section_id"] for a in d["added"]], ["3"])
        self.assertEqual([x["section_id"] for x in d["deleted"]], ["8"])
        for n in d["numeric_changes"]:
            self.assertIsNotNone(grounding.locate(n["old_verbatim"], v1.pages, exact=True))
            self.assertIsNotNone(grounding.locate(n["new_verbatim"], v2.pages, exact=True))

    def test_patch_mapped_amendment_and_impacted(self):
        v1 = {"base.txt": _doc(BASE_TXT)}
        d = diff_corpus_versions(v1, _room(), [CAP_FIELD])
        mods = {(m["doc_id"], m["section_id"]): m for m in d["modified"]}
        self.assertIn(("base.txt", "2"), mods)
        self.assertEqual(mods[("base.txt", "2")].get("via_doc_id"), "amend1.txt")
        nums = [(n["old_raw"], n["new_raw"]) for n in d["numeric_changes"]]
        self.assertIn(("$1,000,000", "$1,500,000"), nums)
        fc = {(f["field"], f["old_value"], f["new_value"]) for f in d["field_changes"]}
        self.assertIn(("liability_cap", "$1,000,000", "$1,500,000"), fc)
        # Section 9 cites Section 2 -> downstream impacted.
        imp = {(i["doc_id"], i["section_id"]) for i in d["impacted"]}
        self.assertIn(("base.txt", "9"), imp)

    def test_identical_control_empty(self):
        v = _doc(BASE_TXT)
        d = diff_corpus_versions({"a.txt": v}, {"a.txt": _doc(BASE_TXT)}, [CAP_FIELD])
        self.assertEqual(d["counts"], {"added": 0, "deleted": 0, "modified": 0,
                                       "numeric_changes": 0, "polarity_flips": 0,
                                       "impacted": 0, "field_changes": 0})

    def test_multisentence_sentence2_flip(self):
        v1 = _doc("Agreement\n1. Duties\nParty A shall not assign its rights. "
                  "Party B shall pay within 30 days.\n")
        v2 = _doc("Agreement\n1. Duties\nParty A shall not assign its rights. "
                  "Party B shall not pay within 30 days.\n")
        d = diff_corpus_versions({"a.txt": v1}, {"a.txt": v2})
        self.assertEqual(len(d["polarity_flips"]), 1)
        f = d["polarity_flips"][0]
        self.assertEqual((f["section_id"], f["old_polarity"], f["new_polarity"]),
                         ("1", "positive", "negative"))
        self.assertIn("Party B shall pay", f["old_verbatim"])
        self.assertIn("Party B shall not pay", f["new_verbatim"])

    def test_numeric_insertion_no_positional_fp(self):
        v1 = _doc("Terms\n2. Caps\nThe cap is $500,000 and the deductible is $10,000.\n")
        v2 = _doc("Terms\n2. Caps\nThe fee is $50,000. The cap is $500,000 and the deductible is $10,000.\n")
        d = diff_corpus_versions({"a.txt": v1}, {"a.txt": v2})
        self.assertEqual([(n["change"], n["old_raw"], n["new_raw"]) for n in d["numeric_changes"]],
                         [("added", None, "$50,000")])

    def test_eur_numeric_modified(self):
        v1 = _doc("Terms\n2. Caps\nThe surcharge is €25,000 per quarter.\n")
        v2 = _doc("Terms\n2. Caps\nThe surcharge is €30,000 per quarter.\n")
        d = diff_corpus_versions({"a.txt": v1}, {"a.txt": v2})
        self.assertEqual([(n["change"], n["old_raw"], n["new_raw"]) for n in d["numeric_changes"]],
                         [("modified", "€25,000", "€30,000")])

    def test_patch_deletion_routes_to_deleted(self):
        base = _doc("Agreement\n1. Keep\nThe archive shall retain records.\n"
                    "2. Doomed\nObsolete clause text here.\n")
        amend = _doc("Amendment No. 1\nDated June 1, 2024\n"
                     "Section 2 is deleted in its entirety.\n")
        d = diff_corpus_versions({"base.txt": base}, {"base.txt": base, "amend.txt": amend})
        self.assertEqual([(x["doc_id"], x["section_id"]) for x in d["deleted"]],
                         [("base.txt", "2")])
        self.assertEqual(d["deleted"][0].get("via_doc_id"), "amend.txt")
        self.assertNotIn("2", {m["section_id"] for m in d["modified"]})

    def test_cross_doc_impacts(self):
        base_v1 = _doc("Agreement\n1. Reports\nReports follow Exhibit A format. "
                       "The provider shall deliver weekly reports.\n")
        base_v2 = _doc("Agreement\n1. Reports\nReports follow Exhibit A format. "
                       "The provider shall deliver monthly reports.\n")
        exh = _doc("Exhibit A\nReport Format\nQuarterly tables in PDF format.\n")
        amend = _doc("Amendment No. 1\nDated June 1, 2024\n"
                     "Section 1 is deleted in its entirety and replaced to read as follows.\n"
                     "The provider shall deliver monthly reports.\n")
        v1 = {"base.txt": base_v1, "exhibit_a.txt": exh}
        v2 = {"base.txt": base_v2, "exhibit_a.txt": exh, "amend.txt": amend}
        d = diff_corpus_versions(v1, v2)
        imp = {(i["doc_id"], i["section_id"]) for i in d["impacted"]}
        # Outward attachment follow (changed Section 1 cites Exhibit A) ...
        self.assertTrue(any(did == "exhibit_a.txt" for did, _ in imp), imp)
        # ... and the amending instrument overriding Section 1.
        self.assertTrue(any(did == "amend.txt" for did, _ in imp), imp)
        for i in d["impacted"]:
            self.assertIsNotNone(grounding.locate(i["verbatim"], v2[i["doc_id"]].pages, exact=True))


if __name__ == "__main__":
    unittest.main()
