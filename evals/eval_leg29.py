"""Leg 29 benchmark suite (BITEMPORAL_DEALROOM_SUITE): bitemporal point-in-time
resolve_as_of + 5-hop recursive definition closure + $0 grounded semantic impact diff.

Parts (47 synthetic/eCFR + 4 real SEC amendment chains from Leg 25):
  A. 20 synthetic waiver/amendment/suspension chains x 4-6 as_of queries
  B. 8 eCFR-style multi-date chains + LawInForce-style snapshots + filed_as_of
  C. 8 definition-closure corpora (4-5 hop cross-doc chains + cycle trap)
  D. 8 version-pair impact diffs (numeric/polarity/add/delete/impacted + controls)
  E. 4 real CUAD/EDGAR amendment chains (hand-verified validity bounds +
     grounding/determinism mechanics; skipped if CUAD absent)

Run: python3 -u evals/eval_leg29.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import (  # noqa: E402
    build_temporal_index,
    diff_corpus_versions,
    expand_corpus_closure,
    grounding,
    resolve_as_of,
)
from qleric.corpus import build_corpus_graph as _bcg  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.packs.temporal_cues import TEMPORAL_FROM_CUES, TEMPORAL_TO_CUES  # noqa: E402
from qleric.temporal import extract_validity  # noqa: E402

CUES = {"from_cues": TEMPORAL_FROM_CUES, "to_cues": TEMPORAL_TO_CUES}

CAP_FIELD = {
    "name": "liability_cap",
    "strategy": "local",
    "anchors": ["liability shall not exceed"],
    "normalize": r"(\$[0-9,.]+)",
}
RATE_FIELD = {
    "name": "rebate_rate",
    "strategy": "local",
    "anchors": ["rebate rate is"],
    "normalize": r"([0-9]+(?:\.[0-9]+)?\s*%)",
}

_MONTHS = ["January", "February", "March", "April", "May", "June",
           "July", "August", "September", "October", "November", "December"]


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


def _mdy(iso: str) -> str:
    y, m, d = int(iso[:4]), int(iso[5:7]), int(iso[8:10])
    return f"{_MONTHS[m - 1]} {d}, {y}"


def _cap_sentence(value: str) -> str:
    return f"Provider liability shall not exceed {value} per event."


# ---------------------------------------------------------------------------
# Part A: synthetic waiver/amendment chains
# ---------------------------------------------------------------------------

def _build_part_a(idx: int) -> tuple[dict[str, Document], list[tuple[str, str | None, bool, str | None]]]:
    """Return (docs, queries). Query = (as_of, expected_value, expect_snap, filed_as_of)."""
    mode = idx % 5
    base_cap = f"${500_000 + (idx % 4) * 250_000:,}"
    waiver_cap = "$2,000,000"
    amend_cap = f"${1_250_000 + (idx % 3) * 250_000:,}"
    sec = 2 + (idx % 3)
    fmt_iso = (idx % 2 == 1)

    def hdr(title: str, iso: str) -> str:
        stamp = iso if fmt_iso else _mdy(iso)
        if idx % 7 == 3:
            return f"{title}\nEffective Date: {stamp}\n"
        return f"{title}\nDated {stamp}\n"

    base = _doc(
        hdr("Master Services Agreement", "2024-03-01")
        + "1. Purpose\nThis instrument sets core delivery rules.\n"
        + f"{sec}. Liability Cap\n{_cap_sentence(base_cap)}\n"
    )
    if mode == 0:
        # base + waiver + amend
        to_cue = "Expires " if idx % 3 == 0 else "through "
        waiver = _doc(
            hdr("Temporary Waiver of Liability Cap", "2024-06-01")
            + f"This waiver runs from {_mdy('2024-06-01')} {to_cue}{_mdy('2024-08-31')}.\n"
            + _cap_sentence(waiver_cap) + "\n"
        )
        amend = _doc(
            hdr("Amendment No. 1", "2024-10-01")
            + f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
            + _cap_sentence(amend_cap) + "\n"
        )
        docs = {"base.txt": base, "waiver.txt": waiver, "amend1.txt": amend}
        queries = [
            ("2024-02-01", None, False, None),
            ("2024-04-01", base_cap, False, None),
            ("2024-07-01", waiver_cap, False, None),
            ("2024-09-01", base_cap, True, None),
            ("2024-11-01", amend_cap, False, None),
        ]
    elif mode == 1:
        # base + amend + waiver-after-amend (snap back to AMENDED terms)
        amend = _doc(
            hdr("Amendment No. 1", "2024-05-01")
            + f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
            + _cap_sentence(amend_cap) + "\n"
        )
        waiver = _doc(
            hdr("Temporary Waiver of Liability Cap", "2024-07-01")
            + f"This waiver runs from {_mdy('2024-07-01')} until {_mdy('2024-09-30')}.\n"
            + _cap_sentence(waiver_cap) + "\n"
        )
        docs = {"base.txt": base, "amend1.txt": amend, "waiver.txt": waiver}
        queries = [
            ("2024-04-01", base_cap, False, None),
            ("2024-06-01", amend_cap, False, None),
            ("2024-08-01", waiver_cap, False, None),
            ("2024-10-15", amend_cap, True, None),
        ]
    elif mode == 2:
        # base + two sequential waivers
        w1 = _doc(
            hdr("First Temporary Waiver", "2024-04-01")
            + f"Suspension window from {_mdy('2024-04-01')} through {_mdy('2024-05-31')}.\n"
            + _cap_sentence("$1,750,000") + "\n"
        )
        w2 = _doc(
            hdr("Second Temporary Waiver", "2024-08-01")
            + f"Suspension window from {_mdy('2024-08-01')} through {_mdy('2024-09-30')}.\n"
            + _cap_sentence(waiver_cap) + "\n"
        )
        docs = {"base.txt": base, "waiver1.txt": w1, "waiver2.txt": w2}
        queries = [
            ("2024-03-15", base_cap, False, None),
            ("2024-05-01", "$1,750,000", False, None),
            ("2024-06-15", base_cap, True, None),
            ("2024-09-01", waiver_cap, False, None),
            ("2024-10-15", base_cap, True, None),
        ]
    elif mode == 3:
        # base + pure suspension + amend
        susp = _doc(
            hdr("Suspension Notice", "2024-04-01")
            + f"Section {sec} is suspended from {_mdy('2024-04-01')} through {_mdy('2024-05-31')}.\n"
        )
        amend = _doc(
            hdr("Amendment No. 1", "2024-07-01")
            + f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
            + _cap_sentence(amend_cap) + "\n"
        )
        docs = {"base.txt": base, "susp.txt": susp, "amend1.txt": amend}
        queries = [
            ("2024-03-15", base_cap, False, None),
            ("2024-05-01", None, False, None),
            ("2024-06-01", base_cap, True, None),
            ("2024-08-01", amend_cap, False, None),
        ]
    else:
        # mode 4: undated instruments (order fallback) + dated amend
        base_u = _doc(
            "Master Services Agreement\n"
            "1. Purpose\nThis instrument sets core delivery rules.\n"
            f"{sec}. Liability Cap\n{_cap_sentence(base_cap)}\n"
        )
        sub = idx % 3
        if sub == 0:
            amend_u = _doc(
                "Amendment No. 1\n"
                f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
                + _cap_sentence(amend_cap) + "\n"
            )
            docs = {"base.txt": base_u, "amend1.txt": amend_u}
        elif sub == 1:
            amend_u = _doc(
                "Amendment No. 1\n"
                f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
                + _cap_sentence(amend_cap) + "\n"
            )
            docs = {"base.txt": base, "amend1.txt": amend_u}
        else:
            amend = _doc(
                hdr("Amendment No. 1", "2024-07-01")
                + f"Section {sec} is deleted in its entirety and replaced to read as follows.\n"
                + _cap_sentence(amend_cap) + "\n"
            )
            docs = {"base.txt": base_u, "amend1.txt": amend}
        queries = [
            ("2024-01-01", amend_cap if sub == 0 else base_cap, False, None),
            ("2024-12-31", amend_cap, False, None),
        ]
        if sub == 1:
            # dated base (2024-03-01) + undated amend inherits base bound
            queries = [
                ("2024-01-01", None, False, None),
                ("2024-12-31", amend_cap, False, None),
            ]
    return docs, queries


def _run_part_a() -> dict:
    tot = hit = snap_tot = snap_hit = fg = 0
    t0 = time.perf_counter()
    for idx in range(20):
        docs, queries = _build_part_a(idx)
        rules = build_temporal_index(docs, CAP_FIELD, **CUES)
        for r in rules:
            if r.verbatim and grounding.locate(r.verbatim, docs[r.doc_id].pages, exact=True) is None:
                fg += 1
        for as_of, want, want_snap, filed_as_of in queries:
            tot += 1
            r = resolve_as_of(docs, CAP_FIELD, as_of, filed_as_of=filed_as_of, **CUES)
            if r["value"] == want:
                hit += 1
            else:
                print(f"  A-MISS idx={idx} as_of={as_of} got={r['value']!r} want={want!r} doc={r['doc_id']}")
            if want is not None and r["value"] is not None and r["verbatim"]:
                if grounding.locate(r["verbatim"], docs[r["doc_id"]].pages, exact=True) is None:
                    fg += 1
            if want_snap:
                snap_tot += 1
                if r["value"] == want and r["snapped_back"]:
                    snap_hit += 1
                elif r["value"] != want or not r["snapped_back"]:
                    print(f"  A-SNAP-MISS idx={idx} as_of={as_of} snap={r['snapped_back']}")
    ms = (time.perf_counter() - t0) * 1000
    return {"tot": tot, "hit": hit, "snap_tot": snap_tot, "snap_hit": snap_hit, "fg": fg, "ms": ms}


# ---------------------------------------------------------------------------
# Part B: eCFR-style multi-date chains + snapshots + filed_as_of
# ---------------------------------------------------------------------------

def _build_part_b(idx: int) -> tuple[dict[str, Document], list[tuple[str, str | None, bool, str | None]], dict]:
    sub = idx % 4
    if sub == 0:
        # Annual rule snapshots with through-windows (LawInForce-style).
        s1 = _doc("Rule 12.4 Rate Schedule\nDated January 1, 2022\n"
                  "The rebate rate is 3.0%.\n"
                  "Window from January 1, 2022 through December 31, 2022.\n")
        s2 = _doc("Rule 12.4 Rate Schedule\nDated January 1, 2023\n"
                  "The rebate rate is 3.5%.\n"
                  "Window from January 1, 2023 through December 31, 2023.\n")
        s3 = _doc("Rule 12.4 Rate Schedule\nDated January 1, 2024\n"
                  "The rebate rate is 4.0%.\n")
        docs = {"snap2022.txt": s1, "snap2023.txt": s2, "snap2024.txt": s3}
        queries = [
            ("2022-06-01", "3.0%", False, None),
            ("2023-06-01", "3.5%", False, None),
            ("2024-06-01", "4.0%", False, None),
            ("2021-06-01", None, False, None),
        ]
        return docs, queries, RATE_FIELD
    if sub == 1:
        # Supersession chain with explicit supersedes language.
        v1 = _doc("Fee Circular 7\nDated March 1, 2023\n"
                  "Provider liability shall not exceed $800,000 per event.\n")
        v2 = _doc("Fee Circular 7 Revised\nDated September 1, 2023\n"
                  "This revision supersedes the March 1, 2023 circular in its entirety.\n"
                  "Provider liability shall not exceed $950,000 per event.\n")
        docs = {"v1.txt": v1, "v2.txt": v2}
        queries = [
            ("2023-06-01", "$800,000", False, None),
            ("2023-12-01", "$950,000", False, None),
        ]
        return docs, queries, CAP_FIELD
    if sub == 2:
        # Backdated late filing: filed_as_of replay.
        base = _doc("Base Instrument\nDated January 1, 2024\n"
                    "1. Cap\nProvider liability shall not exceed $1,000,000 per event.\n")
        late = _doc("Correction Filing\nFiled March 1, 2024\n"
                    "As of January 15, 2024, the restated cap applies.\n"
                    "Provider liability shall not exceed $900,000 per event.\n")
        docs = {"base.txt": base, "late.txt": late}
        queries = [
            ("2024-02-01", "$900,000", False, None),
            ("2024-02-01", "$1,000,000", False, "2024-02-01"),
            ("2024-04-01", "$900,000", False, "2024-04-01"),
        ]
        return docs, queries, CAP_FIELD
    # Overlapping waiver + ISO headers + Expiry phrasing.
    base = _doc("Master Terms\nDated 2024-01-10\n"
                "1. Cap\nProvider liability shall not exceed $600,000 per event.\n")
    waiver = _doc("Interim Relief Memo\nDated 2024-05-10\n"
                  "Temporary relief from 2024-05-10. Expiry 2024-07-20.\n"
                  "Provider liability shall not exceed $1,100,000 per event.\n")
    docs = {"base.txt": base, "waiver.txt": waiver}
    queries = [
        ("2024-03-01", "$600,000", False, None),
        ("2024-06-01", "$1,100,000", False, None),
        ("2024-08-01", "$600,000", True, None),
    ]
    return docs, queries, CAP_FIELD


def _run_part_b() -> dict:
    tot = hit = snap_tot = snap_hit = fg = 0
    for idx in range(8):
        docs, queries, fld = _build_part_b(idx)
        for as_of, want, want_snap, filed_as_of in queries:
            tot += 1
            r = resolve_as_of(docs, fld, as_of, filed_as_of=filed_as_of, **CUES)
            if r["value"] == want:
                hit += 1
            else:
                print(f"  B-MISS idx={idx} as_of={as_of} filed={filed_as_of} got={r['value']!r} want={want!r}")
            if want is not None and r["value"] is not None and r["verbatim"]:
                if grounding.locate(r["verbatim"], docs[r["doc_id"]].pages, exact=True) is None:
                    fg += 1
            if want_snap:
                snap_tot += 1
                if r["value"] == want and r["snapped_back"]:
                    snap_hit += 1
    return {"tot": tot, "hit": hit, "snap_tot": snap_tot, "snap_hit": snap_hit, "fg": fg}


# ---------------------------------------------------------------------------
# Part C: 5-hop definition closure
# ---------------------------------------------------------------------------

_CHAIN_TERMS = [
    ("Alpha Protocol", "Beta Framework"),
    ("Beta Framework", "Gamma Procedure"),
    ("Gamma Procedure", "Delta Checklist"),
    ("Delta Checklist", "Epsilon Standard"),
    ("Epsilon Standard", None),
]


def _build_part_c(idx: int) -> tuple[dict[str, Document], list[str], list[str]]:
    if idx == 7:
        cyc = _doc("Cyclic Doc\n1. A\n\"Zeta Rule\" means the \"Eta Rule\" applied twice.\n"
                   "2. B\n\"Eta Rule\" means the \"Zeta Rule\" applied once.\n"
                   "3. Seed\nStart from the \"Zeta Rule\" here.\n")
        return {"cyc.txt": cyc}, ["Section 3"], ["Zeta Rule", "Eta Rule"]
    if idx == 8:
        # Ping-pong: base -> Schedule 1 -> base -> Schedule 2.
        base = _doc("Master Agreement\nDated January 5, 2024\n"
                    "1. Scope\nWork under the Alpha Term follows standard terms.\n"
                    "2. Beta\n\"Beta Term\" means the item defined as \"Gamma Term\".\n")
        s1 = _doc("Schedule 1\nMethod Details\n"
                  "1. Alpha\n\"Alpha Term\" means the item defined as \"Beta Term\".\n")
        s2 = _doc("Schedule 2\nChecklist Items\n"
                  "1. Gamma\n\"Gamma Term\" means calibration within 0.09 units.\n")
        docs = {"base.txt": base, "sched_1.pdf": s1, "sched_2.pdf": s2}
        return docs, ["Section 1"], ["Alpha Term", "Beta Term", "Gamma Term"]
    n_hops = 4 if idx % 3 == 2 else 5
    terms = _CHAIN_TERMS[:n_hops + 1]
    if idx % 2 == 0:
        # Cross-doc: base holds hops 1-2, Schedule A hops 3-4, Exhibit B hop 5.
        base_t = ("Master Agreement\nDated January 5, 2024\n"
                  "1. Scope\nWork under the Alpha Protocol follows Section 2.\n"
                  f"2. Terms\n\"{terms[0][0]}\" means the process defined as \"{terms[0][1]}\".\n"
                  f"3. Nested\n\"{terms[1][0]}\" means the method set out in Schedule A as \"{terms[1][1]}\".\n")
        sched_t = ("Schedule A\nMethod Details\n"
                   f"This schedule applies the \"{terms[2][0]}\" for all work.\n"
                   f"1. Gamma\n\"{terms[2][0]}\" means the steps listed under \"{terms[2][1]}\".\n")
        if n_hops >= 4:
            sched_t += (f"2. Delta\n\"{terms[3][0]}\" means the items in Exhibit B under "
                        f"\"{terms[3][1]}\".\n")
        exh_t = ("Exhibit B\nChecklist Items\n"
                 f"1. Final\n\"{terms[-1][0]}\" means calibration within 0.0{idx + 1} units.\n")
        docs = {"base.txt": _doc(base_t), "sched_a.pdf": _doc(sched_t), "exhibit_b.pdf": _doc(exh_t)}
    else:
        # All-intra single instrument.
        lines = ["Master Agreement\nDated January 5, 2024\n",
                 "1. Scope\nWork under the Alpha Protocol follows Section 2.\n"]
        for i, (t, nxt) in enumerate(terms):
            if nxt is None:
                lines.append(f"{i + 2}. End\n\"{t}\" means calibration within 0.0{idx + 1} units.\n")
            else:
                lines.append(f"{i + 2}. Hop{i}\n\"{t}\" means the item defined as \"{nxt}\".\n")
        docs = {"base.txt": _doc("".join(lines))}
    seeds = ["Section 1", "Section 2"]
    expect = [t for t, _ in terms[1:]]
    return docs, seeds, expect


def _run_part_c() -> dict:
    tot = hit = ug = 0
    max_ms = 0.0
    for idx in range(9):
        docs, seeds, expect = _build_part_c(idx)
        cg = _bcg(docs)
        t0 = time.perf_counter()
        out = expand_corpus_closure(cg, "base.txt" if "base.txt" in docs else "cyc.txt", seeds,
                                    seed_texts=["Work under the Alpha Protocol follows Section 2.",
                                                "Start from the Zeta Rule here.",
                                                "Work under the Alpha Term follows standard terms."],
                                    max_chars=6000)
        ms = (time.perf_counter() - t0) * 1000
        max_ms = max(max_ms, ms)
        blob = "\n".join(e[2] for e in out["entries"])
        for marker in expect:
            tot += 1
            if marker in blob and marker in out["definitions"]:
                hit += 1
            else:
                print(f"  C-MISS idx={idx} marker={marker!r} defs={out['definitions']}")
        for item in out["cross_doc_entries"]:
            if item["kind"] != "definition":
                continue
            if grounding.locate(item["verbatim"], cg.docs[item["doc_id"]].doc.pages, exact=True) is None:
                ug += 1
    return {"tot": tot, "hit": hit, "ug": ug, "max_ms": max_ms}


# ---------------------------------------------------------------------------
# Part D: semantic impact diff
# ---------------------------------------------------------------------------

def _build_part_d(idx: int) -> tuple[dict[str, Document], dict[str, Document], dict]:
    sub = idx % 6
    if sub == 0:
        v1 = _doc("Agreement\n1. Duty\nThe provider shall deliver weekly reports.\n"
                  "2. Cap\nFees shall not exceed $50,000 per quarter.\n"
                  "4. Rate\nThe rebate rate is 2.5%.\n")
        v2 = _doc("Agreement\n1. Duty\nThe provider shall not deliver weekly reports.\n"
                  "2. Cap\nFees shall not exceed $75,000 per quarter.\n"
                  "4. Rate\nThe rebate rate is 3.5%.\n")
        expect = {"numeric": 2, "flips": 1, "added": 0, "deleted": 0, "modified": 3,
                  "fields": [("rebate_rate", "2.5%", "3.5%")]}
        return {"a.txt": v1}, {"a.txt": v2}, expect
    if sub == 1:
        v1 = _doc("Terms\n1. Notice\nNotice shall be given within 30 days.\n"
                  "2. Keep\nThe archive shall retain records.\n"
                  "8. Legacy\nOld clause kept for history.\n")
        v2 = _doc("Terms\n1. Notice\nNotice shall be given within 45 days.\n"
                  "2. Keep\nThe archive shall retain records.\n"
                  "3. Extra\nThe provider may audit annually.\n")
        expect = {"numeric": 1, "flips": 0, "added": 1, "deleted": 1, "modified": 1, "fields": []}
        return {"a.txt": v1}, {"a.txt": v2}, expect
    if sub == 2:
        base = _doc("Master Services Agreement\nDated March 1, 2024\n"
                    "1. Purpose\nThis instrument sets core delivery rules.\n"
                    "2. Liability Cap\nProvider liability shall not exceed $1,000,000 per event.\n"
                    "9. Umbrella\nThe ceiling in Section 2 applies to all work.\n")
        amend = _doc("Amendment No. 1\nDated October 1, 2024\n"
                     "Section 2 is deleted in its entirety and replaced to read as follows.\n"
                     "Provider liability shall not exceed $1,500,000 per event.\n")
        expect = {"numeric": 1, "flips": 0, "added": 0, "deleted": 0, "modified": 1,
                  "impacted": 1, "fields": [("liability_cap", "$1,000,000", "$1,500,000")]}
        return {"base.txt": base}, {"base.txt": base, "amend1.txt": amend}, expect
    if sub == 4:
        # Multi-sentence flip + insertion-safe numerics + EUR pairing.
        v1 = _doc("Agreement\n1. Duties\nParty A shall not assign its rights. "
                  "Party B shall pay within 30 days.\n"
                  "2. Caps\nThe cap is $500,000 and the deductible is $10,000. "
                  "The surcharge is €25,000 per quarter.\n")
        v2 = _doc("Agreement\n1. Duties\nParty A shall not assign its rights. "
                  "Party B shall not pay within 30 days.\n"
                  "2. Caps\nThe fee is $50,000. The cap is $550,000 and the deductible is $10,000. "
                  "The surcharge is €30,000 per quarter.\n")
        expect = {"numeric": 3, "flips": 1, "added": 0, "deleted": 0, "modified": 2, "fields": []}
        return {"a.txt": v1}, {"a.txt": v2}, expect
    if sub == 5:
        # Patch deletion routing + cross-file attachment impact.
        base_v1 = _doc("Agreement\n1. Reports\nReports follow Exhibit A format. "
                       "The provider shall deliver weekly reports.\n"
                       "2. Doomed\nObsolete clause text here.\n")
        base_v2 = _doc("Agreement\n1. Reports\nReports follow Exhibit A format. "
                       "The provider shall deliver monthly reports.\n"
                       "2. Doomed\nObsolete clause text here.\n")
        exh = _doc("Exhibit A\nReport Format\nQuarterly tables in PDF format.\n")
        amend = _doc("Amendment No. 1\nDated June 1, 2024\n"
                     "Section 2 is deleted in its entirety.\n")
        v1 = {"base.txt": base_v1, "exhibit_a.txt": exh}
        v2 = {"base.txt": base_v2, "exhibit_a.txt": exh, "amend.txt": amend}
        expect = {"numeric": 0, "flips": 0, "added": 0, "deleted": 1, "modified": 1,
                  "impacted_min": 1, "fields": []}
        return v1, v2, expect
    # Identical control (whitespace/line-wrap noise only).
    v1 = _doc("Agreement\n1. Duty\nThe provider shall deliver weekly reports.\n"
              "2. Cap\nFees shall not exceed $50,000 per quarter.\n")
    v2 = _doc("Agreement\n1. Duty\nThe  provider  shall deliver weekly reports.\n"
              "2. Cap\nFees shall not exceed $50,000 per quarter.\n")
    expect = {"numeric": 0, "flips": 0, "added": 0, "deleted": 0, "modified": 0, "fields": []}
    return {"a.txt": v1}, {"a.txt": v2}, expect


def _run_part_d() -> dict:
    exp_tot = got_hit = fp = fg = 0
    for idx in range(10):
        m1, m2, expect = _build_part_d(idx)
        fields = [CAP_FIELD, RATE_FIELD] if expect.get("fields") else []
        d = diff_corpus_versions(m1, m2, fields, **CUES)
        checks = [
            ("numeric_changes", expect.get("numeric", 0)),
            ("polarity_flips", expect.get("flips", 0)),
            ("added", expect.get("added", 0)),
            ("deleted", expect.get("deleted", 0)),
            ("modified", expect.get("modified", 0)),
        ]
        imp_min = expect.get("impacted_min", expect.get("impacted"))
        if imp_min is not None:
            checks.append(("impacted_min", imp_min))
        for key, want in checks:
            if key == "impacted_min":
                exp_tot += 1
                if len(d["impacted"]) >= want:
                    got_hit += 1
                else:
                    print(f"  D-MISS idx={idx} impacted={len(d['impacted'])} want>={want}")
                continue
            got = len(d[key])
            exp_tot += max(want, 1) if want == 0 else want
            if want == 0:
                if got == 0:
                    got_hit += 1
                else:
                    fp += got
                    print(f"  D-FP idx={idx} {key}={got} want=0")
            else:
                if got >= want:
                    got_hit += want
                else:
                    got_hit += got
                    print(f"  D-MISS idx={idx} {key}={got} want={want}")
                if got > want:
                    fp += got - want
        for f_name, want_old, want_new in expect.get("fields", []):
            exp_tot += 1
            match = [f for f in d["field_changes"] if f["field"] == f_name]
            if match and match[0]["old_value"] == want_old and match[0]["new_value"] == want_new:
                got_hit += 1
            else:
                print(f"  D-MISS idx={idx} field {f_name}: {match}")
        # Grounding audit on every emitted verbatim.
        for n in d["numeric_changes"]:
            if n["old_verbatim"]:
                for did, doc in m1.items():
                    if grounding.locate(n["old_verbatim"], doc.pages, exact=True):
                        break
                else:
                    fg += 1
            if n["new_verbatim"]:
                for did, doc in m2.items():
                    if grounding.locate(n["new_verbatim"], doc.pages, exact=True):
                        break
                else:
                    fg += 1
        for m in d["modified"]:
            src = m1 if m["doc_id"] in m1 else m2
            if m.get("old_verbatim") and grounding.locate(m["old_verbatim"], src[m["doc_id"]].pages, exact=True) is None:
                fg += 1
            usages = m2.get(m.get("via_doc_id", ""), m2.get(m["doc_id"]))
            if m.get("new_verbatim") and usages is not None and grounding.locate(
                    m["new_verbatim"], usages.pages, exact=True) is None:
                # also try the versioned copy of the same doc
                same = m2.get(m["doc_id"])
                if same is None or grounding.locate(m["new_verbatim"], same.pages, exact=True) is None:
                    fg += 1
    fp_rate = fp / max(exp_tot, 1)
    return {"tot": exp_tot, "hit": got_hit, "fp": fp, "fp_rate": fp_rate, "fg": fg}


# ---------------------------------------------------------------------------
# Part E: real SEC amendment chains (Leg 25 manifest)
# ---------------------------------------------------------------------------

_CHAIN_TRUTH = {
    "FEDERATED_SERVICES": {"base.txt": "2004-01-01", "amend1.txt": "2009-03-30", "amend2.txt": "2016-03-01"},
    "NETGEAR_DISTRIBUTOR": {"base.txt": "1996-03-01", "amend1.txt": "1996-10-01", "amend2.txt": "1996-10-01"},
    "NEONSYSTEMS_DISTRIBUTOR": {"base.txt": None, "amend1.txt": "1999-01-01"},
    "BIOAMBER_DEVELOPMENT": {"base.txt": "2010-04-15", "amend1.txt": "2011-07-05"},
}


def _chunk_txt(full: str, target: int = 3000) -> Document:
    pages: list[Page] = []
    pos, n, pno = 0, len(full), 1
    while pos < n:
        end = min(n, pos + target)
        if end < n:
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(Page(number=pno, text=full[pos:end]))
        pos, pno = end, pno + 1
    return Document(format="TXT", pages=pages or [Page(number=1, text="")])


def _run_part_e() -> dict | None:
    import hashlib
    import json
    import os

    manifest_path = Path("evals/real_filing_audit_manifest.json")
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    try:
        available = manifest_path.is_file() and cuad.is_dir()
    except OSError:
        available = False
    if not available:
        print("Part E (real chains): SKIP (CUAD unavailable)")
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chains = manifest["amendment_chains"]
    date_tot = date_hit = ground_tot = ground_hit = det_tot = det_hit = 0
    for ch in chains:
        items: list[tuple[str, Document, str]] = []
        for dm in ch["docs"]:
            raw = (cuad / dm["rel_path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == dm["sha256"], f"SHA mismatch {dm['rel_path']}"
            items.append((dm["doc_id"], _chunk_txt(raw.decode("utf-8", errors="replace")), dm["role"]))
        docs = {did: d for did, d, _ in items}
        truth = _CHAIN_TRUTH[ch["chain_id"]]
        for did, d in docs.items():
            date_tot += 1
            vw = extract_validity(d, did, **CUES)
            if vw["valid_from"] == truth[did]:
                date_hit += 1
            else:
                print(f"  E-MISS {ch['chain_id']}/{did}: got={vw['valid_from']} want={truth[did]}")
        # Mechanics: index grounding + determinism + self-diff emptiness.
        for fld in (CAP_FIELD, RATE_FIELD):
            for r in build_temporal_index(docs, fld, **CUES):
                ground_tot += 1
                if grounding.locate(r.verbatim, docs[r.doc_id].pages, exact=True):
                    ground_hit += 1
        rev = {did: docs[did] for did in reversed(list(docs))}
        for fld in (CAP_FIELD, RATE_FIELD):
            det_tot += 1
            a = resolve_as_of(docs, fld, "2025-01-01", **CUES)
            b = resolve_as_of(rev, fld, "2025-01-01", **CUES)
            if (a["value"], a["doc_id"]) == (b["value"], b["doc_id"]):
                det_hit += 1
        det_tot += 1
        d0 = diff_corpus_versions(docs, docs, [CAP_FIELD], **CUES)
        if all(v == 0 for v in d0["counts"].values()):
            det_hit += 1
        else:
            print(f"  E-MISS {ch['chain_id']}: self-diff non-empty {d0['counts']}")
        base_only = {items[0][0]: items[0][1]}
        dd = diff_corpus_versions(base_only, docs, [CAP_FIELD], **CUES)
        for m in dd["modified"]:
            ground_tot += 1
            if m.get("old_verbatim") and grounding.locate(
                    m["old_verbatim"], base_only[m["doc_id"]].pages, exact=True):
                ground_hit += 1
        for a in dd["added"]:
            ground_tot += 1
            if grounding.locate(a["verbatim"], docs[a["doc_id"]].pages, exact=True):
                ground_hit += 1
        for n in dd["numeric_changes"]:
            for key, pool in (("old_verbatim", base_only), ("new_verbatim", docs)):
                if not n[key]:
                    continue
                ground_tot += 1
                if any(grounding.locate(n[key], d.pages, exact=True) for d in pool.values()):
                    ground_hit += 1
        for im in dd["impacted"]:
            ground_tot += 1
            if grounding.locate(im["verbatim"], docs[im["doc_id"]].pages, exact=True):
                ground_hit += 1
        print(f"  E {ch['chain_id']}: diff(base->full) counts={dd['counts']}")
    return {"date_tot": date_tot, "date_hit": date_hit, "ground_tot": ground_tot,
            "ground_hit": ground_hit, "det_tot": det_tot, "det_hit": det_hit,
            "n_chains": len(chains)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_suite() -> dict:
    print("BITEMPORAL_DEALROOM_SUITE (Leg 29, $0):")
    a = _run_part_a()
    print(f"  Part A bitemporal chains (n=20): point={a['hit']}/{a['tot']} "
          f"({a['hit'] / max(a['tot'], 1):.4f}) snap={a['snap_hit']}/{a['snap_tot']} fg={a['fg']}")
    b = _run_part_b()
    print(f"  Part B eCFR/snapshots (n=8): point={b['hit']}/{b['tot']} "
          f"({b['hit'] / max(b['tot'], 1):.4f}) snap={b['snap_hit']}/{b['snap_tot']} fg={b['fg']}")
    c = _run_part_c()
    print(f"  Part C def closure (n=9): recall={c['hit']}/{c['tot']} "
          f"({c['hit'] / max(c['tot'], 1):.4f}) ug={c['ug']} max_ms={c['max_ms']:.2f}")
    d = _run_part_d()
    print(f"  Part D impact diff (n=10): recall={d['hit']}/{d['tot']} "
          f"({d['hit'] / max(d['tot'], 1):.4f}) fp={d['fp']} ({d['fp_rate']:.4f}) fg={d['fg']}")
    e = _run_part_e()

    ab_tot, ab_hit = a["tot"] + b["tot"], a["hit"] + b["hit"]
    snap_tot, snap_hit = a["snap_tot"] + b["snap_tot"], a["snap_hit"] + b["snap_hit"]
    gates = {
        "bitemporal_acc": ab_hit / max(ab_tot, 1) >= 0.95,
        "snap_back": snap_tot > 0 and snap_hit == snap_tot,
        "def_recall": c["hit"] / max(c["tot"], 1) >= 0.95,
        "def_fast": c["max_ms"] < 25.0,
        "def_ug": c["ug"] == 0,
        "diff_recall": d["hit"] / max(d["tot"], 1) >= 0.92,
        "diff_fp": d["fp_rate"] <= 0.05,
        "zero_fg": (a["fg"] + b["fg"] + d["fg"]) == 0,
    }
    if e is not None:
        gates["real_dates"] = e["date_hit"] == e["date_tot"] and e["date_tot"] >= 9
        gates["real_ground"] = e["ground_hit"] == e["ground_tot"]
        gates["real_det"] = e["det_hit"] == e["det_tot"]
        print(f"  Part E real chains (n={e['n_chains']}): dates={e['date_hit']}/{e['date_tot']} "
              f"ground={e['ground_hit']}/{e['ground_tot']} det={e['det_hit']}/{e['det_tot']}")
    ok = all(gates.values())
    print(f"GATES: {'PASS' if ok else 'FAIL'} " + " ".join(f"{k}={'1' if v else '0'}" for k, v in gates.items()))
    return {"a": a, "b": b, "c": c, "d": d, "e": e, "gates": gates, "ok": ok}


def main() -> int:
    res = run_suite()
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
