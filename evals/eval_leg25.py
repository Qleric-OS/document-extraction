"""Leg 25 evaluation harness — Revisit-Notes Closers (§§13, 14, 18):
  1. --ocr: English ONNX RapidOcrEngine + pixel-x0 scanned table hierarchy (SCANNED_FIN_HIERARCHY, SCANNED_PUBTABLES, SROIE, HOSTILE_OCR_LOCK).
  2. --dense: CPU ONNX OnnxDenseReranker empirical benchmark on --long-docs and MMLongBench-Doc.
  3. --real-filings: Curated real SEC filing audit benchmark (n=32 >= 50pp filings + n=4 real SEC amendment chains, Phase 5-7 accuracy & $0 offline proof replay).

Usage:
  python3 -u evals/eval_leg25.py --real-filings
  /tmp/leg25_venv/bin/python -u evals/eval_leg25.py --ocr --priced --max-cost 0.04
  /tmp/leg25_venv/bin/python -u evals/eval_leg25.py --dense
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.bench_retrieval import run_long_docs  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _ensure_mm_parquet, _load_dotenv  # noqa: E402
from evals.eval_leg12 import eval_hostile_and_ocr_lock  # noqa: E402
from evals.eval_leg14 import (  # noqa: E402
    eval_scanned_fin_hierarchy,
    eval_scanned_pubtables,
    eval_sroie_onnx,
)
from qleric import (  # noqa: E402
    build_corpus_graph,
    export_corpus_proof,
    export_proof,
    grounding,
    parse,
    query,
    verify_corpus_proof,
    verify_proof,
)
from qleric.documents import Document, Page  # noqa: E402
from qleric.ingest.ocr import TesseractOcrEngine  # noqa: E402
from qleric.ingest.ocr_onnx import RapidOcrEngine  # noqa: E402
from qleric.layout.graph import _canon_bare, _canon_nid, build_graph, expand_dependency_closure  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402
from qleric.resolve import resolve  # noqa: E402
from qleric.retrieval import _targeted_context  # noqa: E402
from qleric.span.scoring import score as span_score  # noqa: E402
from qleric.verify import ABSTAIN_CERTIFIED, VERIFIED  # noqa: E402

MANIFEST_PATH = Path("evals/real_filing_audit_manifest.json")
MM_DIR = Path(os.getenv("MMLONGBENCH_DIR", "/tmp/mmlongbench"))
_PAGE_RE = re.compile(r"\[Page\s+(\d+)\]")


def _chunk_txt_clean(full: str, target: int = 3000) -> Document:
    pages: list[Page] = []
    pos = 0
    n = len(full)
    pno = 1
    while pos < n:
        end = min(n, pos + target)
        if end < n:
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(Page(number=pno, text=full[pos:end]))
        pos = end
        pno += 1
    return Document(format="TXT", pages=pages or [Page(number=1, text="")])


def eval_ocr_suite(*, priced: bool, sroie_n: int, tables_n: int, max_cost: float, det_limit: int) -> dict:
    eval_hostile_and_ocr_lock()
    onnx_eng = RapidOcrEngine(lang="en", det_limit_side_len=det_limit, use_angle_cls=False)
    print(f"RapidOcrEngine: name={onnx_eng.name} available={onnx_eng.is_available()}")
    eng = onnx_eng if onnx_eng.is_available() else TesseractOcrEngine()
    fin = eval_scanned_fin_hierarchy(eng)
    pub = eval_scanned_pubtables(eng, n=tables_n)
    sroie = None
    if onnx_eng.is_available() and sroie_n > 0:
        sroie = eval_sroie_onnx(onnx_eng, priced=priced, n=sroie_n, max_cost=max_cost)
    elif sroie_n > 0:
        print("SROIE (ONNX): SKIP (rapidocr unavailable in current Python env)")
    return {"engine": eng.name, "fin_hierarchy": fin, "pubtables": pub, "sroie": sroie}


def _eval_mmlongbench_side_by_side(reranker) -> dict | None:
    try:
        import pandas as pd
    except ImportError:
        print("MMLongBench-Doc (Dense): SKIP (pandas unavailable)")
        return None
    docs_dir = MM_DIR / "documents"
    if not docs_dir.is_dir() or not any(docs_dir.iterdir()):
        print("MMLongBench-Doc (Dense): SKIP (/tmp/mmlongbench/documents empty)")
        return None
    pq = MM_DIR / "train.parquet"
    if not pq.is_file():
        try:
            pq = _ensure_mm_parquet()
        except Exception as exc:
            print(f"MMLongBench-Doc (Dense): SKIP (parquet download failed: {exc})")
            return None

    df = pd.read_parquet(pq)
    avail = set(os.listdir(docs_dir))
    sub = df[
        df["doc_id"].isin(avail)
        & df["evidence_sources"].apply(lambda x: "text" in str(x) or "table" in str(x) or "layout" in str(x))
    ].head(75)
    if sub.empty:
        print("MMLongBench-Doc (Dense): SKIP (no matching cached docs)")
        return None

    doc_cache: dict[str, object] = {}
    base_pg = dense_pg = pg_den = base_ans = dense_ans = ans_den = n_eval = 0
    for _, row in sub.iterrows():
        pdf_p = docs_dir / str(row["doc_id"])
        if row["doc_id"] not in doc_cache:
            try:
                doc_cache[row["doc_id"]] = parse(pdf_p.read_bytes(), "pdf")
            except Exception:
                doc_cache[row["doc_id"]] = None
        doc = doc_cache[row["doc_id"]]
        if doc is None:
            continue
        q = str(row["question"])
        keys = [w.strip("?.,:;\"'()[]") for w in q.split() if len(w.strip("?.,:;\"'()[]")) >= 4]
        probe = {"name": "q", "strategy": "llm", "hint": q, "retrieve": keys[:8] or [q]}
        ctx_b, _ = _targeted_context(doc, [probe], scorer=span_score, radius=300, snap=True, budget=10500, fair=True, structural=True)
        ctx_d, _ = _targeted_context(doc, [probe], scorer=span_score, radius=300, snap=True, budget=10500, fair=True, structural=True, reranker=reranker)
        n_eval += 1
        ev_pages = row.get("evidence_pages")
        if hasattr(ev_pages, "tolist"):
            ev_pages = ev_pages.tolist()
        elif isinstance(ev_pages, str):
            try:
                ev_pages = json.loads(ev_pages)
            except Exception:
                ev_pages = []
        if ev_pages:
            ev_set = {int(p) for p in ev_pages}
            pg_den += 1
            if ev_set & {int(m) for m in _PAGE_RE.findall(ctx_b)}:
                base_pg += 1
            if ev_set & {int(m) for m in _PAGE_RE.findall(ctx_d)}:
                dense_pg += 1
        ans = str(row.get("answer") or "").strip()
        if ans and ans.lower() not in ("not answerable", "unanswerable", "none") and len(ans) <= 80:
            ans_den += 1
            alow = " ".join(ans.lower().split())
            if alow in " ".join(ctx_b.lower().split()):
                base_ans += 1
            if alow in " ".join(ctx_d.lower().split()):
                dense_ans += 1

    print(
        f"MMLongBench-Doc (BM25+ vs Dense, n={n_eval}): "
        f"page_rec {base_pg}/{pg_den}->{dense_pg}/{pg_den} ({(dense_pg-base_pg)/max(pg_den,1)*100:+.1f} pts), "
        f"ans_rec {base_ans}/{ans_den}->{dense_ans}/{ans_den}"
    )
    return {"n": n_eval, "base_pg": base_pg, "dense_pg": dense_pg, "pg_den": pg_den, "base_ans": base_ans, "dense_ans": dense_ans, "ans_den": ans_den}


def eval_dense_suite(model_name: str) -> dict:
    from qleric.retrieval.hybrid import OnnxDenseReranker

    print("=== Long-Docs Baseline (BM25+, budget=12000) ===")
    base_12k = run_long_docs(reranker=None, budget=12000)
    print(f"Baseline mean retrieval ms/doc: {base_12k['mean_retr_ms']:.1f}ms")

    print(f"\n=== Long-Docs + OnnxDenseReranker ({model_name}, budget=12000) ===")
    rr = OnnxDenseReranker(model_name=model_name)
    dense_12k = run_long_docs(reranker=rr, budget=12000)
    print(f"Dense mean retrieval ms/doc: {dense_12k['mean_retr_ms']:.1f}ms")

    mm = _eval_mmlongbench_side_by_side(rr)
    return {"base_12k": base_12k, "dense_12k": dense_12k, "mmlongbench": mm}


def eval_real_filings_suite() -> dict | None:
    if not MANIFEST_PATH.is_file():
        print(f"REAL_FILING_AUDIT_SUITE: SKIP ({MANIFEST_PATH} missing)")
        return None
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    if not cuad.is_dir():
        print(f"REAL_FILING_AUDIT_SUITE: SKIP ({cuad} not found)")
        return None

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    filings = manifest["long_filings"]
    chains = manifest["amendment_chains"]

    scalar_fields = [f for f in CONTRACT_FIELDS if f["name"] in ("agreement_date", "effective_date", "governing_law")]

    ov_page_ok = ov_page_tot = 0
    gap_page_ok = gap_page_tot = 0
    closure_hit = closure_tot = 0
    closure_ug = 0
    proof_clean = proof_tamper = proof_tot = 0
    fgs = false_certs = 0
    total_pages = 0
    t0 = time.perf_counter()

    for rec in filings:
        fpath = cuad / rec["rel_path"]
        raw = fpath.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec["sha256"], f"SHA mismatch on {rec['rel_path']}"
        doc = parse(raw, "pdf") if rec["format"] == "pdf" else _chunk_txt_clean(raw.decode("utf-8", errors="replace"))
        total_pages += len(doc.pages)

        g = build_graph(doc)
        # 1. Exact single-page verification of every extracted override & external gap
        for edges in g.incoming_overrides.values():
            for e in edges:
                ov_page_tot += 1
                if 1 <= e.page_number <= len(doc.pages) and grounding.locate(e.verbatim, [doc.pages[e.page_number - 1]], exact=True):
                    ov_page_ok += 1
        for eg in g.external_gaps:
            gap_page_tot += 1
            if 1 <= eg.citing_page <= len(doc.pages) and grounding.locate(eg.citing_verbatim, [doc.pages[eg.citing_page - 1]], exact=True):
                gap_page_ok += 1

        # 2. Override closure recall against labeled override edges
        for ov in rec.get("overrides") or []:
            closure_tot += 1
            t_nid = ov["target_id"]
            s_nid = ov["source_id"]
            cl = expand_dependency_closure(
                g,
                [t_nid],
                max_chars=12000,
                max_depth=2,
            )
            pulled_ids = {_canon_nid(cid) for _, cid, _ in cl["entries"]} | {_canon_bare(cid) for _, cid, _ in cl["entries"]}
            if _canon_nid(s_nid) in pulled_ids or _canon_bare(s_nid) in pulled_ids:
                closure_hit += 1
            for _, cid, ctxt in cl["entries"]:
                body = ctxt.split("]", 1)[1].strip() if "]" in ctxt else ctxt
                sample = (body[:80].rsplit(" ", 1)[0] if len(body) > 80 else body).strip()
                if sample and grounding.locate(sample, doc.pages, exact=False) is None and not g.nodes_by_canon.get(_canon_nid(cid)):
                    closure_ug += 1

        # 3. Phase 5 coverage="full" + verify_result + export_proof + offline replay + tamper
        res = query(doc, scalar_fields, None, deep=False, coverage="full", reconcile=True)
        for fn, ent in (res.get("fields") or {}).items():
            if ent.get("value") is not None and not _check_exact_grounded(ent, doc):
                fgs += 1
        dec = res["meta"]["decision"]
        if dec in (VERIFIED, ABSTAIN_CERTIFIED) and res["meta"]["coverage"]["coverage_ratio"] < 1.0:
            false_certs += 1

        proof = export_proof(res, doc)
        v_clean = verify_proof(proof, doc)
        proof_tot += 1
        if v_clean["ok"]:
            proof_clean += 1
        tampered = copy.deepcopy(proof)
        tampered["doc_sha256"] = "0" * 64
        v_tamp = verify_proof(tampered, doc)
        if not v_tamp["ok"]:
            proof_tamper += 1

    # 4. Real Phase 7 Multi-Doc Amendment Chains (full non-LLM CONTRACT_FIELDS: local + section + period)
    chain_fields = [f for f in CONTRACT_FIELDS if f.get("strategy") in ("local", "compute", "period")]
    chain_clean = chain_tamper = chain_tot = 0
    for ch in chains:
        items = []
        for dm in ch["docs"]:
            fp = cuad / dm["rel_path"]
            raw = fp.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == dm["sha256"], f"Chain SHA mismatch on {dm['rel_path']}"
            d = _chunk_txt_clean(raw.decode("utf-8", errors="replace"))
            items.append((dm["doc_id"], d, dm["role"]))

        cg = build_corpus_graph(items)
        doc_objs = [d for _, d, _ in items]
        doc_ids = [did for did, _, _ in items]
        roles = [r for _, _, r in items]
        res_map = {
            f["name"]: resolve(
                doc_objs,
                f,
                coverage="full",
                reconcile=True,
                doc_ids=doc_ids,
                corpus_graph=cg,
                roles=roles,
                date_fields=chain_fields,
            )
            for f in chain_fields
        }
        for fn, ent in res_map.items():
            if ent.get("value") is not None and ent.get("doc_id"):
                tdoc = dict(zip(doc_ids, doc_objs))[ent["doc_id"]]
                chk = dict(ent)
                if not chk.get("verbatim") and chk.get("chain"):
                    chk["verbatim"] = chk["chain"][-1].get("verbatim")
                if not _check_exact_grounded(chk, tdoc):
                    fgs += 1

        bundle = export_corpus_proof(items, res_map, corpus_graph=cg)
        ver = verify_corpus_proof(bundle, docs=items)
        chain_tot += 1
        if ver["ok"]:
            chain_clean += 1
        tamp = copy.deepcopy(bundle)
        tamp["corpus_sha256"] = "f" * 64
        tamp_val = copy.deepcopy(bundle)
        for _fn_t, _rec_t in (tamp_val.get("fields") or {}).items():
            if isinstance(_rec_t, dict) and _rec_t.get("grounded") and _rec_t.get("value") and not _rec_t.get("computed"):
                _rec_t["value"] = f"{_rec_t['value']} TAMPERED 999"
                break
        if (not verify_corpus_proof(tamp, docs=items)["ok"]) and (not verify_corpus_proof(tamp_val, docs=items)["ok"]):
            chain_tamper += 1

    elapsed = time.perf_counter() - t0
    mean_pp = total_pages / max(len(filings), 1)
    print(
        f"REAL_FILING_AUDIT_SUITE (n={len(filings)}, mean={mean_pp:.1f}pp, total={total_pages}pp, chains={chain_tot}, $0, {elapsed:.2f}s):\n"
        f"  page_grounding: overrides={ov_page_ok}/{ov_page_tot} gaps={gap_page_ok}/{gap_page_tot}\n"
        f"  override_closure={closure_hit}/{closure_tot} ({closure_hit/max(closure_tot,1):.4f}) ug={closure_ug}\n"
        f"  proof_replay: single_clean={proof_clean}/{proof_tot} single_tamper={proof_tamper}/{proof_tot} | "
        f"chain_clean={chain_clean}/{chain_tot} chain_tamper={chain_tamper}/{chain_tot}\n"
        f"  fg={fgs} false_cert={false_certs}"
    )
    return {
        "n": len(filings),
        "mean_pp": mean_pp,
        "ov_page_ok": ov_page_ok,
        "ov_page_tot": ov_page_tot,
        "gap_page_ok": gap_page_ok,
        "gap_page_tot": gap_page_tot,
        "closure_hit": closure_hit,
        "closure_tot": closure_tot,
        "proof_clean": proof_clean,
        "proof_tamper": proof_tamper,
        "proof_tot": proof_tot,
        "chain_clean": chain_clean,
        "chain_tamper": chain_tamper,
        "chain_tot": chain_tot,
        "fg": fgs,
        "false_cert": false_certs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--real-filings", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--priced", action="store_true")
    ap.add_argument("--sroie-n", type=int, default=50)
    ap.add_argument("--tables-n", type=int, default=50)
    ap.add_argument("--max-cost", type=float, default=0.04)
    ap.add_argument("--det-limit", type=int, default=960)
    ap.add_argument("--dense-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    args = ap.parse_args()

    if not (args.ocr or args.dense or args.real_filings or args.all):
        args.ocr = True
        args.real_filings = True

    if args.priced:
        _load_dotenv()

    if args.all or args.ocr:
        eval_ocr_suite(
            priced=args.priced,
            sroie_n=args.sroie_n,
            tables_n=args.tables_n,
            max_cost=args.max_cost,
            det_limit=args.det_limit,
        )
    if args.all or args.dense:
        eval_dense_suite(args.dense_model)
    if args.all or args.real_filings:
        eval_real_filings_suite()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
