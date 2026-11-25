"""Seeded retrieval corpus: known clauses + decoys, exact gold spans.

24 docs x 3 llm-strategy fields (contract no_solicit_customers, invoice seller,
resume skills) x 4 shapes (clean / paraphrase / decoy / absent). Gold is the
verbatim span or null. Isolation rules (so misses are real, not leaky):
paraphrase docs carry neutral headers (no retrieve keys anywhere);
skills-paraphrase docs bury the toolkit past the 120-word letterhead window.
Decoys carry rival keywords with the wrong meaning. No case-mangling (gold
must match the page byte-for-byte); junk lines only.

Run: python3 evals/generate_retrieve.py  (writes samples/retrieve_corpus/)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import fitz

rng = random.Random(20261125)
OUT = Path("samples/retrieve_corpus")
OUT.mkdir(parents=True, exist_ok=True)

JUNK = ["Thank you for your business!", "*** CONFIDENTIAL ***", "Page 1 of 1",
        "Questions? Call support.", "---", "E&OE"]
# ~150-word recital preamble with zero nsc retrieve keys (no solicit+customer/client
# pairings, no non-solicitation, poach, divert clients, circumvent): buries the
# paraphrased clause past the 120-word letterhead fallback window.
NSC_FILLER = ("This agreement is entered into as of March 3 2026 by and between Alpha Corp, "
              "a Delaware corporation with offices at 100 Market Street, and Beta LLC, a New York "
              "company with offices at 200 Broadway. The parties wish to establish a framework "
              "for cooperation in distribution and marketing. Alpha develops software platforms "
              "for logistics. Beta operates warehouse networks across three states. Together they "
              "plan joint pilots in two regions during the second half of the year. Each party "
              "shall bear its own costs unless otherwise stated in an exhibit. Notices shall be "
              "sent in writing to the addresses above and deemed received after five business days. "
              "This agreement lasts for two years and renews automatically unless either side objects "
              "in writing thirty days before expiry. Governing law is the laws of Texas. Entire "
              "agreement. Counterparts may be executed electronically.")

CO = ["Acme Corp", "Globex Ltd", "Initech", "Umbrella Co", "Hooli", "Stark Industries",
      "Wayne Enterprises", "Massive Dynamic", "Soylent Co", "Tyrell Corp"]


def _with_junk(lines: list[str]) -> list[str]:
    out = list(lines)
    if rng.random() < 0.7:
        out.insert(rng.randrange(len(out) + 1), rng.choice(JUNK))
    return out


def _wrap(ln: str, width: int = 90) -> list[str]:
    words, out, cur = ln.split(), [], ""
    for w in words:
        if len(cur) + 1 + len(w) > width and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out or [ln]


def _pdf(lines: list[str], name: str) -> str:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for ln in lines:
        for w in _wrap(ln):
            page.insert_text((72, y), w, fontsize=11)
            y += 15
    path = str(OUT / name)
    doc.save(path)
    return path


def _row(name: str, field: str, kind: str, lines: list[str], gold: str | None) -> dict:
    return {"pdf": _pdf(_with_junk(lines), name), "field": field,
            "kind": kind, "gold": gold}


NSC_CLEAN = [
    "During the Term and for one year after, neither party shall solicit customers of the other.",
    "Neither party shall solicit, divert or poach clients of the other during the Term.",
]
NSC_PARA = [  # same meaning, zero retrieve keys (no solicit*/poach/divert/circumvent/non-solicitation)
    "Neither party shall approach the other's clientele to win their business during the Term.",
    "For twelve months after termination, neither side may court buyers who purchased from the other in the prior year.",
]
NSC_DECOY = [  # rival keywords, wrong meaning
    "Neither party shall solicit or recruit employees of the other during the Term.",
    "The cafeteria shall not poach eggs after 10am; breakfast ends at nine.",
]
NSC_ABSENT = [
    ["1. TERM", "This agreement lasts for two years.", "2. GOVERNING LAW",
     "This agreement is governed by the laws of Texas."],
    ["1. PAYMENT", "Fees are due within thirty days of invoice.", "2. TERM",
     "The initial term is one year."],
]


def gen_nsc(i: int, kind: str) -> dict:
    # Paraphrases get a neutral header: any retrieve key anywhere in the doc
    # would leak the answer through the header instead of the clause.
    head = ["NON-SOLICITATION AGREEMENT", ""] if kind != "paraphrase" else ["GENERAL AGREEMENT", ""]
    if kind == "clean":
        gold = NSC_CLEAN[i % 2]
        lines = head + [gold, "", "IN WITNESS WHEREOF, the parties sign below."]
    elif kind == "paraphrase":
        gold = NSC_PARA[i % 2]
        lines = head + [NSC_FILLER, "", gold, "", "IN WITNESS WHEREOF, the parties sign below."]
    elif kind == "decoy":
        gold = "Neither party shall solicit or recruit employees of the other during the Term."
        lines = head + [NSC_DECOY[i % 2], "",
                        "The parties agree this covers staff only, not customers.", ""]
        if i % 2 == 1:
            gold = "The cafeteria shall not poach eggs after 10am; breakfast ends at nine."
    else:
        gold = None
        lines = head + NSC_ABSENT[i % 2]
    return _row(f"nsc_{i:03d}.pdf", "no_solicit_customers", kind, lines, gold)


def gen_seller(i: int, kind: str, seller: str, buyer: str) -> dict:
    head = ["INVOICE", ""]
    if kind == "clean":
        gold = f"Sold by: {seller}"
        lines = head + [gold, "123 Market Street", f"Bill To: {buyer}", "Total Due $1,240.00"]
    elif kind == "paraphrase":  # bare letterhead, no labels (hint's fallback path)
        gold = seller.upper()
        lines = [gold, "123 Market Street", "", "INVOICE", f"Bill To: {buyer}", "Total Due $1,240.00"]
    elif kind == "decoy":  # rival-keyword boilerplate + real seller elsewhere
        gold = f"Remit to: {seller}, PO Box 9"
        lines = head + ["Invoice from our supplier portal - do not reply",
                        "Source: GLOBEX LTD, 10-K, 6/30/2026", f"Bill To: {buyer}", gold,
                        "Total Due $1,240.00"]
    else:
        gold = None
        lines = head + ["Item A .......... $500.00", "Item B .......... $740.00",
                        "Total Due $1,240.00"]
    return _row(f"slr_{i:03d}.pdf", "seller", kind, lines, gold)


SKILLS_CLEAN = ["Python, Rust, Postgres", "TypeScript, Go, AWS, Figma"]
# ~160-word preamble with zero hint-keywords (skill/list/comma/separated/values
# all absent): pushes the toolkit past the 120-word letterhead fallback window.
FILLER = ("Experience Acme Corp 2020 to 2024 Senior Engineer led a team of six "
          "engineers shipped checkout rewrite twice mentored junior staff ran incident "
          "reviews drove migration from monolith towards services presented roadmap "
          "updates quarterly partnered with design product support handled on-call "
          "rotations improved latency budgets wrote design docs reviewed peer proposals "
          "ran postmortems tuned alerts cut pager noise half mentored interns twice "
          "shipped dark launches ran load tests before holidays kept error budgets green "
          "all year presented twice to leadership joined architecture councils evaluated "
          "vendors negotiated renewals ran hiring loops calibrated levels wrote rubrics "
          "ran training sessions documented runbooks automated deploys cut release time "
    "half again on weekends read papers tinkered with side projects")
SKILLS_PARA = [  # synonyms the hint-words miss
    "Technical toolbox: ML systems, k8s orchestration, columnar stores",
    "Daily drivers: typed frontends, containers, managed Postgres",
]
SKILLS_DECOY = [
    "Interests: salsa dancing, chess, skilled woodworking",
    "Objective: seeking roles that reward skilled communicators",
]


def gen_skills(i: int, kind: str, name: str) -> dict:
    head = [name.upper(), "Senior Engineer", ""]
    if kind == "clean":
        gold = SKILLS_CLEAN[i % 2]
        lines = head + ["Skills", gold, "", "Experience", "Acme Corp 2020-2024"]
    elif kind == "paraphrase":
        gold = SKILLS_PARA[i % 2]
        lines = head + [FILLER, "", "Toolkit", gold, "", "Experience", "Acme Corp 2020-2024"]
    elif kind == "decoy":
        gold = SKILLS_DECOY[i % 2]
        lines = head + ["Skills", "Python, Rust", "", "Interests" if i % 2 == 0 else "Objective",
                        gold, "", "Experience", "Acme Corp 2020-2024"]
        if i % 2 == 0:
            gold = "Python, Rust"
    else:
        gold = None
        lines = head + ["Experience", "Acme Corp 2020-2024", "", "Education", "State University"]
    return _row(f"skl_{i:03d}.pdf", "skills", kind, lines, gold)


def main() -> None:
    rows = []
    kinds = (["clean"] * 2 + ["paraphrase"] * 2 + ["decoy"] * 2 + ["absent"] * 2)
    for i, kind in enumerate(kinds):
        rows.append(gen_nsc(i, kind))
    pairs = rng.sample([(s, b) for s in CO for b in CO if b != s], 8)
    for i, kind in enumerate(kinds):
        rows.append(gen_seller(i, kind, *pairs[i]))
    names = ["Jane Doe", "John Smith", "Amara Okafor", "Priya Sharma",
             "Carlos Ruiz", "Mei Chen", "Omar Haddad", "Sofia Rossi"]
    for i, kind in enumerate(kinds):
        rows.append(gen_skills(i, kind, names[i]))
    with open(OUT / "retrieve_corpus.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {OUT}/retrieve_corpus.jsonl")


if __name__ == "__main__":
    main()
