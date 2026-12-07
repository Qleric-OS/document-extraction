"""Leg 14 evaluation harness: RapidOcrEngine (SROIE, scanned Kleister Charity) & scanned table hierarchy."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from evals.eval_leg12 import (  # noqa: E402
    _HEADERS,
    SROIE_PARQUET,
    _fetch_kleister_scanned,
    _match_sroie,
    _norm_money,
    eval_hostile_and_ocr_lock,
)
from qleric import costs, parse, query, tables_to_json  # noqa: E402
from qleric.ingest.errors import LowQualityScan, NoTextLayer  # noqa: E402
from qleric.ingest.ocr_onnx import RapidOcrEngine  # noqa: E402

KLEISTER_LEG14_CACHE = Path("/tmp/kleister_charity_leg14")
PUB_CACHE = Path("/tmp/pubtables1m")


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _check_ungrounded(tj: dict) -> int:
    bad = 0
    for r in tj.get("rows") or []:
        vals = r.get("values") or {}
        bbs = r.get("bboxes") or {}
        for k, v in vals.items():
            if v and len(bbs.get(k) or []) != 4:
                bad += 1
    return bad


def eval_sroie_onnx(engine: RapidOcrEngine, *, priced: bool, n: int = 50, seed: int = 7, max_cost: float = 0.03) -> dict | None:
    if not SROIE_PARQUET.is_file():
        print("SROIE (ONNX): SKIP (/tmp/sroie/test.parquet not found)")
        return None
    import pandas as pd

    df = pd.read_parquet(SROIE_PARQUET)
    idxs = random.Random(seed).sample(range(len(df)), min(n, len(df)))
    fields = [
        {"name": "company", "strategy": "llm", "hint": "Merchant or company name printed on receipt header"},
        {"name": "date", "strategy": "llm", "hint": "Transaction or receipt date as printed"},
        {"name": "address", "strategy": "llm", "hint": "Full merchant street address printed on receipt"},
        {"name": "total", "strategy": "llm", "hint": "Final total amount payable / net total figure"},
    ]
    keys = ("company", "date", "address", "total")

    base_cost = costs.total()["cost_usd"]
    prev_model = os.environ.get("MODEL")
    tp = fp = fn = abstain = fgs = processed = 0
    ocr_ms_sum = 0.0
    try:
        if priced:
            os.environ["MODEL"] = "gpt-6-luna"
        for i in idxs:
            row = df.iloc[i]
            img_bytes = row["image"]["bytes"]
            truth = dict(row["entities"])
            t0 = time.perf_counter()
            try:
                doc = parse(img_bytes, "jpg", ocr_engine=engine)
            except (LowQualityScan, NoTextLayer):
                abstain += 1
                fn += sum(1 for k in keys if truth.get(k))
                continue
            ocr_ms_sum += (time.perf_counter() - t0) * 1000.0
            processed += 1

            if priced and (costs.total()["cost_usd"] - base_cost) >= max_cost:
                print(f"SROIE (ONNX): max_cost ${max_cost:.2f} reached at n={processed}")
                break
            res = query(doc, fields, None, deep=priced)["fields"]
            for k in keys:
                tval = truth.get(k)
                entry = res.get(k) or {}
                pval = entry.get("value")
                if pval is not None and entry.get("grounded"):
                    if not _check_exact_grounded(entry, doc):
                        fgs += 1
                    if _match_sroie(k, pval, tval):
                        tp += 1
                    else:
                        fp += 1
                        if tval:
                            fn += 1
                elif tval:
                    fn += 1
    finally:
        if prev_model is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev_model

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    spent = costs.total()["cost_usd"] - base_cost
    print(
        f"SROIE (ONNX, n={len(idxs)}, processed={processed}, low_qual_abstain={abstain}): "
        f"P={p:.4f} R={r:.4f} F1={f1:.4f} (tp={tp} fp={fp} fn={fn}) "
        f"fg={fgs} avg_ocr_ms={ocr_ms_sum/max(processed,1):.0f}ms cost=${spent:.5f} (${spent/max(len(idxs),1):.5f}/doc)"
    )
    return {
        "n": len(idxs), "processed": processed, "abstain": abstain,
        "p": p, "r": r, "f1": f1, "fg": fgs,
        "avg_ms": ocr_ms_sum / max(processed, 1), "cost": spent,
    }


def _fetch_kleister_full_scans(n: int = 30) -> list[tuple[str, bytes, dict[str, str]]]:
    """Fetch Kleister Charity PDFs with adaptive up to 14-page scans (recovering pages 7-14 financial statements)."""
    import fitz

    KLEISTER_LEG14_CACHE.mkdir(parents=True, exist_ok=True)
    # Reuse metadata & truths from Leg 12 cache helper first
    from evals.eval_leg12 import KLEISTER_CACHE

    samples = _fetch_kleister_scanned(n=n)
    exp_p = KLEISTER_CACHE / "expected.tsv"
    inp_p = KLEISTER_CACHE / "in.tsv"
    if not (exp_p.is_file() and inp_p.is_file()):
        return samples
    exp_lines = exp_p.read_text().splitlines()
    inp_lines = inp_p.read_text().splitlines()
    truth_by_fn: dict[str, dict[str, str]] = {}
    for idx, inp_ln in enumerate(inp_lines):
        if idx >= len(exp_lines):
            break
        fn = inp_ln.split("\t")[0]
        truth: dict[str, str] = {}
        for tok in exp_lines[idx].split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                truth[k] = v.replace("_", " ")
        truth_by_fn[fn] = truth

    out_samples: list[tuple[str, bytes, dict[str, str]]] = []
    for fn, leg12_bytes, truth in samples:
        cache_pdf = KLEISTER_LEG14_CACHE / fn
        if not cache_pdf.is_file():
            try:
                sym = urllib.request.urlopen(
                    urllib.request.Request(f"https://raw.githubusercontent.com/applicaai/kleister-charity/master/documents/{fn}", headers=_HEADERS),
                    timeout=10,
                ).read().decode().strip()
                key = sym.split("/")[-1]
                raw_pdf = urllib.request.urlopen(
                    urllib.request.Request(f"https://applica-public.s3-eu-west-1.amazonaws.com/kleister-charity-git-annex/{key}", headers=_HEADERS),
                    timeout=25,
                ).read()
                src = fitz.open(stream=raw_pdf, filetype="pdf")
                dst = fitz.open()
                for pg in src[:14]:
                    pix = pg.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY)
                    np_pg = dst.new_page(width=pg.rect.width, height=pg.rect.height)
                    np_pg.insert_image(np_pg.rect, pixmap=pix)
                cache_pdf.write_bytes(dst.tobytes())
                dst.close()
                src.close()
            except Exception:
                cache_pdf.write_bytes(leg12_bytes)
        out_samples.append((fn, cache_pdf.read_bytes(), truth_by_fn.get(fn, truth)))
    return out_samples


def eval_kleister_onnx(engine: RapidOcrEngine, *, priced: bool, n: int = 30, max_cost: float = 0.03) -> dict | None:
    samples = _fetch_kleister_full_scans(n=n)
    if not samples:
        print("KLEISTER_CHARITY (ONNX): SKIP (no samples)")
        return None

    fields = [
        {"name": "charity_name", "strategy": "llm", "hint": "Registered UK charity name on the report"},
        {"name": "charity_number", "strategy": "llm", "hint": "Registered charity number (digits)"},
        {"name": "income", "strategy": "llm", "hint": "Total annual incoming resources / income in GBP for latest year"},
        {"name": "spending", "strategy": "llm", "hint": "Total annual resources expended / expenditure in GBP for latest year"},
    ]
    key_map = [
        ("charity_name", "charity_name"),
        ("charity_number", "charity_number"),
        ("income", "income_annually_in_british_pounds"),
        ("spending", "spending_annually_in_british_pounds"),
    ]
    base_cost = costs.total()["cost_usd"]
    prev_model = os.environ.get("MODEL")
    tp = fp = fn = abstain = fgs = 0
    ocr_ms_sum = 0.0
    try:
        if priced:
            os.environ["MODEL"] = "gpt-6-luna"
        for _fn_name, pdf_bytes, truth in samples:
            t0 = time.perf_counter()
            try:
                doc = parse(pdf_bytes, "pdf", ocr_engine=engine, ocr_max_pages=10)
            except (LowQualityScan, NoTextLayer):
                abstain += 1
                fn += sum(1 for _, tk in key_map if truth.get(tk))
                continue
            ocr_ms_sum += (time.perf_counter() - t0) * 1000.0
            if priced and (costs.total()["cost_usd"] - base_cost) >= max_cost:
                print(f"KLEISTER_CHARITY (ONNX): max_cost ${max_cost:.2f} reached")
                break
            res = query(doc, fields, None, deep=priced)["fields"]
            for fk, tk in key_map:
                tval = truth.get(tk)
                entry = res.get(fk) or {}
                pval = entry.get("value")
                if pval is not None and entry.get("grounded"):
                    if not _check_exact_grounded(entry, doc):
                        fgs += 1
                    ok = (
                        _norm_money(pval) == _norm_money(tval)
                        if fk in ("income", "spending", "charity_number")
                        else _match_sroie("company", pval, tval)
                    )
                    if ok:
                        tp += 1
                    else:
                        fp += 1
                        if tval:
                            fn += 1
                elif tval:
                    fn += 1
    finally:
        if prev_model is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev_model

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    spent = costs.total()["cost_usd"] - base_cost
    print(
        f"KLEISTER_CHARITY (ONNX, n={len(samples)}, abstain={abstain}): "
        f"P={p:.4f} R={r:.4f} F1={f1:.4f} (tp={tp} fp={fp} fn={fn}) "
        f"fg={fgs} avg_ms={ocr_ms_sum/max(len(samples),1):.0f}ms cost=${spent:.5f} (${spent/max(len(samples),1):.5f}/doc)"
    )
    return {"n": len(samples), "abstain": abstain, "p": p, "r": r, "f1": f1, "fg": fgs, "cost": spent}


def eval_scanned_pubtables(engine: RapidOcrEngine, *, n: int = 50) -> dict | None:
    """Rasterize born-digital PubTables-1M pages into PNGs and score OCR table hierarchy ($0)."""
    import fitz

    sample_file = PUB_CACHE / "sample_100_s7.json"
    pdf_dir = PUB_CACHE / "pages_100_s7"
    if not (sample_file.is_file() and pdf_dir.is_dir()):
        print("SCANNED_PUBTABLES: SKIP (/tmp/pubtables1m not found)")
        return None
    samples = json.load(sample_file.open())
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    hdr_hit = hdr_tot = proj_hit = proj_tot = ug = n_tables = parsed_docs = 0
    t_total = 0.0

    for t_ann, pdf_p in list(zip(samples, pdfs))[:n]:
        src = fitz.open(pdf_p)
        pix = src[0].get_pixmap(matrix=fitz.Matrix(2.2, 2.2), colorspace=fitz.csRGB)
        png_bytes = pix.tobytes("png")
        src.close()
        del pix

        t0 = time.perf_counter()
        try:
            doc = parse(png_bytes, "png", ocr_engine=engine)
        except (LowQualityScan, NoTextLayer):
            continue
        tjs = tables_to_json(doc)
        t_total += time.perf_counter() - t0
        parsed_docs += 1
        if not tjs:
            cells = t_ann.get("cells") or []
            hrows = sorted({r for c in cells if c.get("is_column_header") for r in c.get("row_nums", [])})
            if len(hrows) >= 2:
                ncol = max((cc for c in cells for cc in c.get("column_nums", [])), default=-1) + 1
                hdr_tot += max(ncol, 0)
            continue

        n_tables += len(tjs)
        for tj in tjs:
            ug += _check_ungrounded(tj)
        tj = tjs[0]

        cells = t_ann.get("cells") or []
        hrows = sorted({r for c in cells if c.get("is_column_header") for r in c.get("row_nums", [])})
        ncol = max((cc for c in cells for cc in c.get("column_nums", [])), default=-1) + 1
        if len(hrows) >= 2 and ncol > 0:
            pred_col_paths = [" ".join(_norm(p) for p in cp) for cp in tj.get("column_paths") or []]
            for j in range(ncol):
                segs = []
                for hr in hrows:
                    txts = [
                        _norm(c.get("pdf_text_content") or "")
                        for c in cells
                        if c.get("is_column_header") and hr in c.get("row_nums", []) and j in c.get("column_nums", [])
                    ]
                    seg = " ".join(t for t in txts if t).strip()
                    if seg and (not segs or segs[-1] != seg):
                        segs.append(seg)
                tp_str = " ".join(segs)
                if not tp_str:
                    continue
                hdr_tot += 1
                if tp_str in pred_col_paths or any(tp_str in pp or pp in tp_str for pp in pred_col_paths if pp):
                    hdr_hit += 1

        proj_rows = sorted(
            {
                (min(c["row_nums"]), _norm(c.get("pdf_text_content") or ""))
                for c in cells
                if c.get("is_projected_row_header") and c.get("row_nums") and (c.get("pdf_text_content") or "").strip()
            }
        )
        if proj_rows:
            col0_by_r: dict[int, str] = {}
            for c in cells:
                if not c.get("is_column_header") and 0 in c.get("column_nums", []) and c.get("row_nums"):
                    r0 = min(c["row_nums"])
                    txt = _norm(c.get("pdf_text_content") or "")
                    if txt:
                        col0_by_r[r0] = txt
            proj_r_nums = [r for r, _ in proj_rows]
            pred_rows = tj.get("rows") or []
            pred_paths_by_lbl: dict[str, list[list[str]]] = {}
            for pr in pred_rows:
                pred_paths_by_lbl.setdefault(_norm(pr["label"]), []).append([_norm(x) for x in pr["row_path"]])
            for idx_p, (pr_idx, pr_txt) in enumerate(proj_rows):
                next_pr = proj_r_nums[idx_p + 1] if idx_p + 1 < len(proj_r_nums) else 10**9
                for r_num, child_txt in sorted(col0_by_r.items()):
                    if pr_idx < r_num < next_pr and child_txt != pr_txt:
                        proj_tot += 1
                        cand_paths = pred_paths_by_lbl.get(child_txt, [])
                        if any(any(pr_txt in x or x in pr_txt for x in path[:-1]) for path in cand_paths):
                            proj_hit += 1

    hdr_acc = hdr_hit / max(hdr_tot, 1)
    proj_acc = proj_hit / max(proj_tot, 1)
    comb = (hdr_hit + proj_hit) / max(hdr_tot + proj_tot, 1)
    ms = t_total / max(parsed_docs, 1) * 1000.0
    print(
        f"SCANNED_PUBTABLES (ONNX, n={n}, tables={n_tables}): multi_hdr={hdr_hit}/{hdr_tot}={hdr_acc:.4f} "
        f"proj_row_parent={proj_hit}/{proj_tot}={proj_acc:.4f} combined={comb:.4f} ug={ug} ms/page={ms:.0f} cost=$0"
    )
    return {"hdr_acc": hdr_acc, "proj_acc": proj_acc, "comb": comb, "ug": ug, "ms": ms}


def eval_scanned_fin_hierarchy(engine: RapidOcrEngine) -> dict | None:
    """Rasterize samples/multipage_tables hierarchy PDFs to PNGs and score scanned table JSON ($0)."""
    import fitz

    manifest = Path("samples/multipage_tables/manifest.jsonl")
    if not manifest.is_file():
        print("SCANNED_FIN_HIERARCHY: SKIP (manifest missing)")
        return None
    recs = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
    recs = [r for r in recs if r.get("kind") == "hierarchy"]
    hdr_hit = hdr_tot = row_hit = row_tot = unit_tp = unit_fn = ug = n_tables = 0
    t_total = 0.0
    for rec in recs:
        src = fitz.open(rec["pdf"])
        pix = src[0].get_pixmap(matrix=fitz.Matrix(2.2, 2.2), colorspace=fitz.csRGB)
        png_bytes = pix.tobytes("png")
        src.close()
        del pix
        t0 = time.perf_counter()
        try:
            doc = parse(png_bytes, "png", ocr_engine=engine)
        except (LowQualityScan, NoTextLayer):
            doc = None
        tjs = tables_to_json(doc) if doc is not None else []
        t_total += time.perf_counter() - t0
        n_tables += len(tjs)
        for tj in tjs:
            ug += _check_ungrounded(tj)

        pred_paths = [" ".join(_norm(x) for x in cp) for tj in tjs for cp in (tj.get("column_paths") or [])]
        for ec in rec.get("expected_column_paths") or []:
            hdr_tot += 1
            en = _norm(" ".join(ec))
            if en in pred_paths or any(en in pp or pp in en for pp in pred_paths if pp):
                hdr_hit += 1

        by_lbl = {
            _norm(r["label"]): [_norm(x) for x in r["row_path"]]
            for tj in tjs for r in (tj.get("rows") or [])
        }
        for lbl, exp_rp in (rec.get("expected_row_paths") or {}).items():
            row_tot += 1
            exp_norm = [_norm(x) for x in exp_rp]
            got_rp = by_lbl.get(_norm(lbl)) or []
            if got_rp == exp_norm or (len(exp_norm) >= 2 and len(got_rp) >= 2 and exp_norm[-2] in got_rp[:-1]):
                row_hit += 1

        exp_u = rec.get("expected_unit")
        if exp_u is not None:
            pred_u = tjs[0]["scale_unit"] if tjs else None
            if pred_u is not None and pred_u.get("unit") == exp_u.get("unit"):
                unit_tp += 1
            else:
                unit_fn += 1

    comb = (hdr_hit + row_hit) / max(hdr_tot + row_tot, 1)
    ms = t_total / max(len(recs), 1) * 1000.0
    print(
        f"SCANNED_FIN_HIERARCHY (ONNX, docs={len(recs)}, tables={n_tables}): "
        f"hdr={hdr_hit}/{hdr_tot}={hdr_hit/max(hdr_tot,1):.4f} "
        f"row_parent={row_hit}/{row_tot}={row_hit/max(row_tot,1):.4f} combined={comb:.4f} "
        f"unit_R={unit_tp}/{unit_tp+unit_fn} ug={ug} ms/doc={ms:.0f} cost=$0"
    )
    return {"hdr": hdr_hit / max(hdr_tot, 1), "row": row_hit / max(row_tot, 1), "comb": comb, "ug": ug}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true")
    ap.add_argument("--sroie-n", type=int, default=50)
    ap.add_argument("--kleister-n", type=int, default=30)
    ap.add_argument("--tables-n", type=int, default=50)
    ap.add_argument("--max-cost", type=float, default=0.04)
    args = ap.parse_args()

    if args.priced:
        _load_dotenv()

    eval_hostile_and_ocr_lock()
    eng = RapidOcrEngine()
    print(f"RapidOcrEngine: name={eng.name} available={eng.is_available()}")
    if not eng.is_available():
        print("ONNX OCR benchmarks SKIPPED (rapidocr-onnxruntime not installed in this Python env).")
        return 0

    if args.sroie_n > 0:
        eval_sroie_onnx(eng, priced=args.priced, n=args.sroie_n, max_cost=args.max_cost)
    if args.kleister_n > 0:
        eval_kleister_onnx(eng, priced=args.priced, n=args.kleister_n, max_cost=args.max_cost)
    if args.tables_n > 0:
        eval_scanned_pubtables(eng, n=args.tables_n)
    eval_scanned_fin_hierarchy(eng)
    print("COMFINTAB_ENGLISH: SKIP (upstream dataset gated behind manual Baidu/Drive archive links in hikopensource/DAVAR-Lab-OCR)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
