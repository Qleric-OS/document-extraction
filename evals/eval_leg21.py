"""Leg 21 benchmark suite (CORPUS_GAP_SUITE): cross-doc attachment resolution & closure at $0.

Run: python3 -u evals/eval_leg21.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz

from qleric import grounding
from qleric.corpus import build_corpus_graph, expand_corpus_closure
from qleric.documents import Document, Page, parse
from qleric.layout.graph import expand_dependency_closure

_KINDS = ("Schedule", "Exhibit", "Appendix", "Annex", "Addendum")
_TOKENS = ("A", "B", "C", "D", "1", "2", "10.1", "10.2", "I", "II")


def _filler_pages(prefix: str, n_pages: int = 8) -> list[str]:
    out: list[str] = []
    for p in range(n_pages):
        sec_n = 10 + p
        out.append(
            f"{sec_n}. Standard Operations Block {p + 1}\n"
            f"All operational obligations in {prefix} cycle {p + 1} follow documented protocols "
            f"without implicit modifications or extraneous side commitments."
        )
    return out


def _build_corpus_case(idx: int) -> dict:
    """Build one diverse multi-doc corpus with positive cross-refs & adversarial traps."""
    k1 = _KINDS[idx % len(_KINDS)]
    t1 = _TOKENS[idx % len(_TOKENS)]
    k2 = _KINDS[(idx + 2) % len(_KINDS)]
    t2 = _TOKENS[(idx + 3) % len(_TOKENS)]
    k_miss = _KINDS[(idx + 1) % len(_KINDS)]
    t_miss = _TOKENS[(idx + 5) % len(_TOKENS)]
    k_trap_kind = "Exhibit" if k_miss != "Exhibit" else "Schedule"

    # Expected truth tokens for Base
    mode = idx % 5
    # mode 0: heading + missing + kind-mismatch trap + 2-hop cross closure + section patch
    # mode 1: filename-only match + contradictory-filename trap
    # mode 2: peer-embedded attachment (page 2 of binder) + prose/TOC-only distractor
    # mode 3: superseded attachment (old + amended) + ambiguous duplicate trap
    # mode 4: subtitle-disambiguated duplicate + genuinely missing attachment

    expected_resolved: set[tuple[str, str, str]] = set()  # (ref_kind, ref_tok, tgt_doc_id)
    expected_unresolved: set[tuple[str, str]] = set()
    closure_expect: list[dict] = []

    sec2_body = f"2. Cross Reference Clause\nDetailed rate provisions are incorporated in Section 9."
    sec4_body = "4. Payment Schedule\nInitial balance is settled quarterly in arrears."
    sec9_body = f"9. Incorporated Fee Terms\nFee rates and caps are set out in {k1} {t1}."
    if mode == 4:
        sec9_body = f"9. Incorporated Fee Terms\nFee rates and caps are set out in {k1} {t1} (Pricing)."

    extra_cite = (
        f"5. Additional References\n"
        f"Technical details appear in {k2} {t2}.\n"
        f"Legacy audit details reside in {k_miss} {t_miss} (not provided)."
    )
    if mode == 3:
        extra_cite += f"\nOptional rider appears in {k2} {t2} (ambiguity check)."

    base_p1 = "\n\n".join([
        "Master Operations Agreement\nDated March 1, 2025",
        "1. Purpose\nThis agreement sets core delivery rules.",
        sec2_body,
        sec4_body,
        extra_cite,
        sec9_body,
    ])
    base_doc = Document(
        format="PDF",
        pages=[Page(number=i + 1, text=txt) for i, txt in enumerate([base_p1, *_filler_pages(f"case{idx}", 8)])],
    )

    docs: dict[str, Document] = {"base.pdf": base_doc}
    expected_unresolved.add((k_miss.lower(), t_miss.lower()))

    marker_fee = f"UNIQUE_FEE_MARKER_{idx}_9450"
    if mode == 0:
        # Heading-matched k1 t1 + section patch on Section 4 + wrong-kind distractor for k_miss t_miss
        s1_id = f"doc_{k1.lower()}_{idx}.pdf"
        docs[s1_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k1.upper()} {t1}\nRate Tier: {marker_fee} USD per quarter."
        ))])
        expected_resolved.add((k1.lower(), t1.lower(), s1_id))

        # Section-targeted patch on Section 4
        patch_marker = f"PATCHED_NET_{idx}_60"
        amd_doc = Document(format="PDF", pages=[Page(number=1, text=(
            "Amendment No. 1\nDated August 15, 2025\n"
            f"Section 4 is deleted in its entirety and replaced to read: Payment settled within {patch_marker} days."
        ))])
        docs["amendment_1.pdf"] = amd_doc

        # Second resolved attachment
        s2_id = f"doc_{k2.lower()}_{idx}.pdf"
        docs[s2_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k2.upper()} {t2}\nTechnical SLA uptime threshold 99.98%."
        ))])
        expected_resolved.add((k2.lower(), t2.lower(), s2_id))

        # Kind-mismatch distractor for missing (k_miss, t_miss)
        docs["trap_wrong_kind.pdf"] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k_trap_kind.upper()} {t_miss}\nWrong kind document; must never resolve {k_miss} {t_miss}."
        ))])

        closure_expect.append({
            "seeds": ["Section 2", "Section 4"],
            "query_terms": ["fee", "tier", "payment"],
            "substrings": [marker_fee, patch_marker],
        })

    elif mode == 1:
        # Filename-only matched k1 t1 (no attachment header line on page 1) + contradictory filename trap for missing k_miss t_miss
        s1_id = f"{k1}_{t1}.pdf"
        docs[s1_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"Fee schedule tiers and limits: {marker_fee} annual allocation.\nApplies to all regions."
        ))])
        expected_resolved.add((k1.lower(), t1.lower(), s1_id))

        s2_id = f"{k2}_{t2}.pdf"
        docs[s2_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k2.upper()} {t2}\nStandard technical compliance rules."
        ))])
        expected_resolved.add((k2.lower(), t2.lower(), s2_id))

        # Contradictory filename trap: file named for missing k_miss t_miss, but heading is Appendix Z-9
        docs[f"{k_miss}_{t_miss}.pdf"] = Document(format="PDF", pages=[Page(number=1, text=(
            "APPENDIX Z-9\nActual content belongs to Appendix Z-9."
        ))])

        closure_expect.append({
            "seeds": ["Section 2"],
            "query_terms": ["fee", "allocation"],
            "substrings": [marker_fee],
        })

    elif mode == 2:
        # Embedded on page 2 of binder + TOC/prose distractor for missing k_miss t_miss
        binder_id = "master_attachments.pdf"
        docs[binder_id] = Document(format="PDF", pages=[
            Page(number=1, text="1. Index of Schedules\nGeneral filing cover page."),
            Page(number=2, text=f"{k1.upper()} {t1}\nEmbedded Tier Rate: {marker_fee} per month."),
        ])
        expected_resolved.add((k1.lower(), t1.lower(), binder_id))

        s2_id = f"peer_{k2}_{t2}.pdf"
        docs[s2_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k2.upper()} {t2}\nTechnical protocol specification."
        ))])
        expected_resolved.add((k2.lower(), t2.lower(), s2_id))

        # Prose + TOC distractor mentioning k_miss t_miss
        docs["distractor_memo.pdf"] = Document(format="PDF", pages=[Page(number=1, text=(
            f"Table of Contents\n{k_miss} {t_miss} .......... 9\n\n"
            f"1. Commentary\nSee {k_miss} {t_miss} once prepared by counsel."
        ))])

        closure_expect.append({
            "seeds": ["Section 2"],
            "query_terms": ["tier", "rate"],
            "substrings": [marker_fee],
        })

    elif mode == 3:
        # Superseded attachment k1 t1 + indistinguishable duplicate k2 t2 (must fail closed!)
        old_id = f"old_{k1}_{t1}.pdf"
        new_id = f"restated_{k1}_{t1}.pdf"
        docs[old_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k1.upper()} {t1}\nDated March 1, 2025\nDeprecated rate: $500."
        ))])
        docs[new_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"AMENDED AND RESTATED {k1.upper()} {t1}\nDated September 1, 2025\n"
            f"Superseding fee rate: {marker_fee} per month."
        ))])
        expected_resolved.add((k1.lower(), t1.lower(), new_id))

        # Ambiguous duplicate for k2 t2 -> must remain unresolved
        docs["dup_a.pdf"] = Document(format="PDF", pages=[Page(number=1, text=f"{k2.upper()} {t2}\nDraft A.")])
        docs["dup_b.pdf"] = Document(format="PDF", pages=[Page(number=1, text=f"{k2.upper()} {t2}\nDraft B.")])
        expected_unresolved.add((k2.lower(), t2.lower()))

        closure_expect.append({
            "seeds": ["Section 2"],
            "query_terms": ["superseding", "fee"],
            "substrings": [marker_fee],
        })

    else:
        # mode 4: subtitle-disambiguated duplicate (Pricing vs Security)
        p_id = f"price_{k1}_{t1}.pdf"
        s_id = f"sec_{k1}_{t1}.pdf"
        docs[p_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k1.upper()} {t1}\n(Pricing)\nApproved Fee Table: {marker_fee}."
        ))])
        docs[s_id] = Document(format="PDF", pages=[Page(number=1, text=(
            f"{k1.upper()} {t1}\n(Security)\nHardware enclave key rotation every 90 days."
        ))])
        expected_resolved.add((k1.lower(), t1.lower(), p_id))

        s2_id = f"supp_{k2}_{t2}.pdf"
        docs[s2_id] = Document(format="PDF", pages=[Page(number=1, text=f"{k2.upper()} {t2}\nTechnical baseline.")])
        expected_resolved.add((k2.lower(), t2.lower(), s2_id))

        closure_expect.append({
            "seeds": ["Section 2"],
            "query_terms": ["fee", "pricing"],
            "substrings": [marker_fee],
        })

    return {
        "idx": idx,
        "mode": mode,
        "docs": docs,
        "expected_resolved": expected_resolved,
        "expected_unresolved": expected_unresolved,
        "closure_expect": closure_expect,
    }


def _real_pdf_ingest_smoke() -> tuple[bool, int]:
    """Quick end-to-end check starting from real fitz PDF bytes + parse()."""
    def _pdf_bytes(text: str) -> bytes:
        d = fitz.open()
        p = d.new_page()
        y = 60
        for ln in text.splitlines():
            p.insert_text((50, y), ln, fontsize=11)
            y += 18
        b = d.tobytes()
        d.close()
        return b

    base_b = _pdf_bytes(
        "1. Terms\nFee levels appear in Schedule B.\n"
        "2. Missing Appendix\nAudit appears in Appendix Z."
    )
    sched_b = _pdf_bytes("SCHEDULE B\nReal PDF Fee: $4,200/month.")
    cg = build_corpus_graph({
        "base.pdf": parse(base_b, "pdf"),
        "schedule_b.pdf": parse(sched_b, "pdf"),
    })
    fg = 0
    for g in cg.resolved_gaps:
        if not grounding.locate(g.target_verbatim, cg.docs[g.target_doc_id].doc.pages, exact=True):
            fg += 1
    out = expand_dependency_closure(cg.docs["base.pdf"].graph, ["Section 1"], corpus_graph=cg, doc_id="base.pdf")
    blob = "\n".join(x["text"] for x in out["cross_doc_entries"])
    ok = (
        len(cg.resolved_by_doc["base.pdf"]) == 1
        and len(cg.unresolved_by_doc["base.pdf"]) == 1
        and "$4,200/month" in blob
    )
    return ok, fg


def run_eval() -> int:
    n_cases = 48
    cases = [_build_corpus_case(i) for i in range(n_cases)]

    tp = fp = fn = 0
    neg_total = 0
    neg_false_res = 0
    closure_hits = 0
    closure_total = 0
    fg = 0
    total_ms = 0.0

    for c in cases:
        t0 = time.perf_counter()
        cg = build_corpus_graph(c["docs"], use_cache=False)
        for cex in c["closure_expect"]:
            out = expand_corpus_closure(
                cg,
                "base.pdf",
                cex["seeds"],
                query_terms=cex["query_terms"],
                max_chars=4500,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += dt_ms

        actual_res = {(g.ref_kind, g.ref_token, g.target_doc_id) for g in cg.resolved_by_doc["base.pdf"]}
        actual_res_pairs = {(g.ref_kind, g.ref_token) for g in cg.resolved_by_doc["base.pdf"]}
        exp_res = c["expected_resolved"]
        exp_unres = c["expected_unresolved"]

        tp += len(actual_res & exp_res)
        fp += len(actual_res - exp_res)
        fn += len(exp_res - actual_res)

        neg_total += len(exp_unres)
        neg_false_res += len(actual_res_pairs & exp_unres)

        # Cross-doc closure recall
        blob = "\n".join(item["text"] for item in out["cross_doc_entries"])
        for sub in cex["substrings"]:
            closure_total += 1
            if sub in blob:
                closure_hits += 1

        # Zero false-grounding audit over every single emitted verbatim
        for g in cg.resolved_gaps:
            if not grounding.locate(g.citing_verbatim, cg.docs[g.citing_doc_id].doc.pages, exact=True):
                fg += 1
            if not grounding.locate(g.target_verbatim, cg.docs[g.target_doc_id].doc.pages, exact=True):
                fg += 1
        for g in cg.unresolved_gaps:
            if not grounding.locate(g.citing_verbatim, cg.docs[g.citing_doc_id].doc.pages, exact=True):
                fg += 1
        for ov in cg.cross_doc_overrides:
            if not grounding.locate(ov.source_verbatim, cg.docs[ov.source_doc_id].doc.pages, exact=True):
                fg += 1
        for item in out["cross_doc_entries"]:
            if not grounding.locate(item["verbatim"], cg.docs[item["doc_id"]].doc.pages, exact=True):
                fg += 1

    pdf_ok, pdf_fg = _real_pdf_ingest_smoke()
    fg += pdf_fg

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    false_res_rate = (neg_false_res / neg_total) if neg_total else 0.0
    closure_rec = closure_hits / closure_total if closure_total else 0.0
    mean_ms = total_ms / n_cases

    print(f"=== CORPUS_GAP_SUITE (n={n_cases} corpora, $0) ===")
    print(
        f"  gap_res: TP={tp} FP={fp} FN={fn} P={prec:.4f} R={rec:.4f} F1={f1:.4f} "
        f"| false_res={neg_false_res}/{neg_total} ({false_res_rate:.4f})"
    )
    print(
        f"  closure_recall={closure_hits}/{closure_total} ({closure_rec:.4f}) "
        f"| fg={fg} | mean_ms={mean_ms:.2f} | pdf_smoke={pdf_ok}"
    )

    ok = (
        f1 >= 0.95
        and false_res_rate <= 0.03
        and closure_rec >= 0.95
        and fg == 0
        and mean_ms < 40.0
        and pdf_ok
    )
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_eval())
