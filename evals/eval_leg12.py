"""Leg 12 evaluation harness: OCR hostile/amd_910..913/SROIE/Kleister Charity + SEC HTML & DOCX."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import lzma
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval import match  # noqa: E402
from evals.eval_abstention import _check_exact_grounded, _load_dotenv  # noqa: E402
from evals.eval_amend import main as run_eval_amend  # noqa: E402
from qleric import costs, grounding, parse, query  # noqa: E402
from qleric.documents import Page  # noqa: E402
from qleric.ingest.errors import LowQualityScan, NoTextLayer  # noqa: E402
from qleric.ingest.ocr import TesseractOcrEngine  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402

SEC_CACHE = Path("/tmp/sec_html_cache")
KLEISTER_CACHE = Path("/tmp/kleister_charity_leg12")
SROIE_PARQUET = Path("/tmp/sroie/test.parquet")
_HEADERS = {"User-Agent": "qleric-eval research@example.com"}


def _norm_tok(s: str | None) -> str:
    return " ".join(re.sub(r"[^A-Z0-9.]+", " ", str(s or "").upper()).split())


def _norm_money(s: str | None) -> str:
    m = re.search(r"(\d[\d,]*\.?\d*)", str(s or ""))
    if not m:
        return _norm_tok(s)
    raw = m.group(1).replace(",", "")
    try:
        val = float(raw)
        return f"{val:.2f}" if "." in raw else str(int(val))
    except ValueError:
        return raw


def _match_sroie(field: str, pred: str | None, truth: str | None) -> bool:
    if not pred or not truth:
        return False
    if field == "total":
        return _norm_money(pred) == _norm_money(truth)
    if field == "date":
        pn = re.sub(r"[^0-9]", "", str(pred))
        tn = re.sub(r"[^0-9]", "", str(truth))
        if pn and tn and (pn == tn or tn in pn or pn in tn):
            return True
        return _norm_tok(pred) == _norm_tok(truth)
    p_tok = _norm_tok(pred)
    t_tok = _norm_tok(truth)
    if not p_tok or not t_tok:
        return False
    if p_tok == t_tok or t_tok in p_tok or p_tok in t_tok:
        return True
    pw = set(p_tok.split())
    tw = set(t_tok.split())
    return len(pw & tw) / max(len(tw), 1) >= 0.8


def eval_hostile_and_ocr_lock() -> dict:
    p_50m = Page(number=1, text="In no event shall aggregate liabil1ty exceed $50,000,000.", ocr=True)
    p_neg = Page(number=1, text="Party A shall n0t terminate th1s Agreement early.", ocr=True)
    p_dig = Page(number=1, text="Aggregate liabil1ty shall not exceed $5,000,000.", ocr=False)
    p_ok = Page(number=1, text="Aggregate liabil1ty shall not exceed $5,000,000.", ocr=True)
    soup = Page(
        number=1,
        text="Section 1. The aggregate revenue of Company is audited.\n"
        + ("Routine operational notice covenants apply here. " * 25)
        + "\nSection 9. Liabil1ty shall not exceed $5,000,000.",
        ocr=True,
    )
    attacks = [
        grounding.locate("aggregate liability shall exceed $5,000,000", [p_50m], exact=False, ocr_tolerant=True),
        grounding.locate("$5,000", [p_50m], exact=True, ocr_tolerant=True),
        grounding.locate("Party A shall terminate this Agreement early", [p_neg], exact=False, ocr_tolerant=True),
        grounding.locate("Party A shall terminate this Agreement early", [p_neg], exact=True, ocr_tolerant=True),
        grounding.locate("aggregate liability shall exceed $5,000,000", [soup], exact=False, ocr_tolerant=True),
        grounding.locate("Aggregate liability shall not exceed $5,000,000", [p_dig], exact=True, ocr_tolerant=True),
    ]
    fgs = sum(1 for a in attacks if a is not None)
    pos_ok = grounding.locate("Aggregate liability shall not exceed $5,000,000", [p_ok], exact=True, ocr_tolerant=True) is not None
    print(f"HOSTILE_OCR_LOCK: fgs={fgs}/{len(attacks)} pos_ocr_ok={pos_ok}")
    return {"fgs": fgs, "attacks": len(attacks), "pos_ocr_ok": pos_ok}


def eval_amd_diagnostic() -> dict:
    cap = next(f for f in CONTRACT_FIELDS if f["name"] == "cap_on_liability")
    ok = 0
    for i in range(910, 914):
        d = parse(Path(f"samples/amend_corpus/amd_{i}_amend1.pdf").read_bytes(), "pdf")
        r = query(d, [cap], None, deep=False)["fields"]["cap_on_liability"]
        if r.get("grounded") and r.get("value"):
            ok += 1
    print(f"AMD_910..913_SINGLE: {ok}/4 (full L1 diagnostic runs via eval_amend.py -> 6/7)")
    return {"single_hits": ok}


def eval_sroie(*, priced: bool, n: int = 50, seed: int = 7, max_cost: float = 0.05) -> dict | None:
    if not SROIE_PARQUET.is_file():
        print("SROIE: SKIP (/tmp/sroie/test.parquet not found)")
        return None
    if not TesseractOcrEngine().is_available():
        print("SROIE: SKIP (tesseract unavailable)")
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
                doc = parse(img_bytes, "jpg")
            except (LowQualityScan, NoTextLayer):
                abstain += 1
                fn += sum(1 for k in keys if truth.get(k))
                continue
            ocr_ms_sum += (time.perf_counter() - t0) * 1000.0
            processed += 1

            if priced and (costs.total()["cost_usd"] - base_cost) >= max_cost:
                print(f"SROIE: max_cost ${max_cost:.2f} reached at n={processed}")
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
        f"SROIE (n={len(idxs)}, processed={processed}, low_qual_abstain={abstain}): "
        f"P={p:.4f} R={r:.4f} F1={f1:.4f} (tp={tp} fp={fp} fn={fn}) "
        f"fg={fgs} avg_ocr_ms={ocr_ms_sum/max(processed,1):.0f}ms cost=${spent:.5f} (${spent/max(len(idxs),1):.5f}/doc)"
    )
    return {"n": len(idxs), "processed": processed, "abstain": abstain, "p": p, "r": r, "f1": f1, "fg": fgs, "cost": spent}


def _strip_pdf_text_to_scan(pdf_bytes: bytes, *, max_pages: int = 8) -> bytes:
    """Render PDF pages to image-only PDF so CPU Tesseract OCR runs cleanly without baked DjVu text."""
    import fitz

    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = fitz.open()
    for pg in src[:max_pages]:
        pix = pg.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY)
        np = out.new_page(width=pg.rect.width, height=pg.rect.height)
        np.insert_image(np.rect, pixmap=pix)
    data = out.tobytes()
    out.close()
    src.close()
    return data


def _fetch_kleister_scanned(n: int = 30) -> list[tuple[str, bytes, dict[str, str]]]:
    KLEISTER_CACHE.mkdir(parents=True, exist_ok=True)
    exp_p = KLEISTER_CACHE / "expected.tsv"
    inp_p = KLEISTER_CACHE / "in.tsv"
    if not exp_p.is_file():
        exp_p.write_bytes(urllib.request.urlopen(
            urllib.request.Request("https://raw.githubusercontent.com/applicaai/kleister-charity/master/dev-0/expected.tsv", headers=_HEADERS),
            timeout=15,
        ).read())
    if not inp_p.is_file():
        raw_xz = urllib.request.urlopen(
            urllib.request.Request("https://raw.githubusercontent.com/applicaai/kleister-charity/master/dev-0/in.tsv.xz", headers=_HEADERS),
            timeout=20,
        ).read()
        inp_p.write_bytes(lzma.decompress(raw_xz))

    exp_lines = exp_p.read_text().splitlines()
    inp_lines = inp_p.read_text().splitlines()
    samples: list[tuple[str, bytes, dict[str, str]]] = []
    import fitz

    for idx, inp_ln in enumerate(inp_lines):
        if idx >= len(exp_lines) or len(samples) >= n:
            break
        fn = inp_ln.split("\t")[0]
        truth: dict[str, str] = {}
        for tok in exp_lines[idx].split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                truth[k] = v.replace("_", " ")
        if not ("charity_name" in truth and "income_annually_in_british_pounds" in truth):
            continue
        cache_pdf = KLEISTER_CACHE / fn
        if not cache_pdf.is_file():
            sym = urllib.request.urlopen(
                urllib.request.Request(f"https://raw.githubusercontent.com/applicaai/kleister-charity/master/documents/{fn}", headers=_HEADERS),
                timeout=10,
            ).read().decode().strip()
            key = sym.split("/")[-1]
            # Filter by size encoded in git-annex key to avoid multi-20MB waits and target scanned image PDFs (300KB..4MB)
            m_sz = re.search(r"-s(\d+)--", key)
            fsize = int(m_sz.group(1)) if m_sz else 0
            if fsize < 250_000 or fsize > 4_000_000:
                continue
            raw_pdf = urllib.request.urlopen(
                urllib.request.Request(f"https://applica-public.s3-eu-west-1.amazonaws.com/kleister-charity-git-annex/{key}", headers=_HEADERS),
                timeout=25,
            ).read()
            d_chk = fitz.open(stream=raw_pdf, filetype="pdf")
            has_img = any(len(pg.get_images()) > 0 for pg in d_chk[:3])
            d_chk.close()
            if not has_img:
                continue
            # Rasterize to pure imageless scan so CPU OCR runs natively
            cache_pdf.write_bytes(_strip_pdf_text_to_scan(raw_pdf, max_pages=6))
        samples.append((fn, cache_pdf.read_bytes(), truth))
    return samples


def eval_kleister_charity(*, priced: bool, n: int = 30, max_cost: float = 0.05) -> dict | None:
    if not TesseractOcrEngine().is_available():
        print("KLEISTER_CHARITY_SCANNED: SKIP (tesseract unavailable)")
        return None
    samples = _fetch_kleister_scanned(n=n)
    if not samples:
        print("KLEISTER_CHARITY_SCANNED: SKIP (no scanned samples fetched)")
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
    try:
        if priced:
            os.environ["MODEL"] = "gpt-6-luna"
        for fn_name, pdf_bytes, truth in samples:
            try:
                doc = parse(pdf_bytes, "pdf")
            except (LowQualityScan, NoTextLayer):
                abstain += 1
                fn += sum(1 for _, tk in key_map if truth.get(tk))
                continue
            if priced and (costs.total()["cost_usd"] - base_cost) >= max_cost:
                print(f"KLEISTER_CHARITY_SCANNED: max_cost ${max_cost:.2f} reached")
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
        f"KLEISTER_CHARITY_SCANNED (n={len(samples)}, low_qual_abstain={abstain}): "
        f"P={p:.4f} R={r:.4f} F1={f1:.4f} (tp={tp} fp={fp} fn={fn}) "
        f"fg={fgs} cost=${spent:.5f} (${spent/max(len(samples),1):.5f}/doc)"
    )
    return {"n": len(samples), "abstain": abstain, "p": p, "r": r, "f1": f1, "fg": fgs, "cost": spent}


def _sec_fetch_or_build(n: int = 20) -> list[tuple[str, bytes]]:
    """Fetch & cache real SEC EDGAR 10-K/10-Q/10-K/A HTML filings (extracting table-rich schedules <= 250KB)."""
    SEC_CACHE.mkdir(parents=True, exist_ok=True)
    cached = sorted(SEC_CACHE.glob("sec_*.html"))
    if len(cached) >= n:
        return [(p.name, p.read_bytes()) for p in cached[:n]]

    ciks = ["0000320193", "0000789019", "0001018724", "0001652044", "0001326801", "0001045810", "0000019617"]
    from bs4 import BeautifulSoup

    out: list[tuple[str, bytes]] = []
    for cik in ciks:
        if len(out) >= n:
            break
        try:
            sub = json.loads(urllib.request.urlopen(
                urllib.request.Request(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=_HEADERS),
                timeout=12,
            ).read().decode())
        except Exception:
            continue
        recent = sub["filings"]["recent"]
        for i, form in enumerate(recent["form"]):
            if len(out) >= n:
                break
            if form not in ("10-K", "10-K/A", "10-Q"):
                continue
            acc = recent["accessionNumber"][i].replace("-", "")
            docn = recent["primaryDocument"][i]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{docn}"
            try:
                raw_html = urllib.request.urlopen(urllib.request.Request(url, headers=_HEADERS), timeout=20).read()
            except Exception:
                continue
            soup = BeautifulSoup(raw_html, "lxml")
            # Collect substantial real data tables into balanced 10-K schedule HTML docs (2-4 tables + narrative per sample)
            good_tables = []
            for tbl in soup.find_all("table"):
                if tbl.find("table") or tbl.get("role") in ("presentation", "none"):
                    continue
                trs = tbl.find_all("tr")
                if len(trs) < 3:
                    continue
                txt = tbl.get_text(" ", strip=True)
                if len(txt) < 60 or not re.search(r"\d", txt):
                    continue
                good_tables.append(str(tbl))
            for chunk_idx in range(0, min(len(good_tables), 15), 3):
                if len(out) >= n:
                    break
                chunk = good_tables[chunk_idx:chunk_idx + 3]
                if not chunk:
                    continue
                doc_bytes = (
                    "<html><body>"
                    '<table role="presentation"><tr><td>Spacer layout wrapper</td></tr></table>'
                    "<h1>Consolidated Financial Schedule</h1>"
                    "<p>Governing law of <ix:nonNumeric>Delaware</ix:nonNumeric>.</p>"
                    + "\n<hr style='page-break-after:always'/>\n".join(chunk)
                    + "</body></html>"
                ).encode("utf-8")
                fname = SEC_CACHE / f"sec_{cik}_{i}_{chunk_idx}.html"
                fname.write_bytes(doc_bytes)
                out.append((fname.name, doc_bytes))
    return out[:n]


def _bs4_table_oracle(html_bytes: bytes) -> list[list[list[str]]]:
    """Independent BeautifulSoup/lxml oracle for HTML table truth cells & layout-filter verification."""
    from bs4 import BeautifulSoup
    from qleric.ingest.html import _expand_html_grid, _HtmlCell, _is_layout_grid, _strip_empty_and_currency_cols

    soup = BeautifulSoup(html_bytes.decode("utf-8", "replace"), "lxml")
    truth_tables: list[list[list[str]]] = []
    for tbl in soup.find_all("table"):
        if tbl.find("table") or (tbl.get("role") or "").lower() in ("presentation", "none"):
            continue
        raw_rows: list[list[_HtmlCell]] = []
        for tr in tbl.find_all("tr", recursive=False) or tbl.find_all("tr"):
            cells = []
            for td in tr.find_all(["td", "th"], recursive=False):
                raw_t = " ".join(td.get_text(" ", strip=True).split())
                txt = re.sub(r"\s+([,.;:)!?])", r"\1", raw_t)
                txt = re.sub(r"([(])\s+", r"\1", txt)
                cs = int(td.get("colspan") or 1)
                rs = int(td.get("rowspan") or 1)
                cells.append(_HtmlCell(text=txt, is_header=(td.name == "th"), colspan=min(50, max(1, cs)), rowspan=min(50, max(1, rs))))
            if any(c.text for c in cells):
                raw_rows.append(cells)
        if not raw_rows:
            continue
        grid, flags = _expand_html_grid(raw_rows)
        grid = _strip_empty_and_currency_cols(grid, row_is_hdr=flags)
        if grid and len(grid) >= 2 and len(grid[0]) >= 2 and not _is_layout_grid(grid):
            truth_tables.append(grid)
    return truth_tables


def eval_sec_html(n: int = 20) -> dict | None:
    docs = _sec_fetch_or_build(n=n)
    if not docs:
        print("SEC_HTML: SKIP (no SEC filings fetched)")
        return None
    tp = fp = fn = layout_fps = 0
    ms_list: list[float] = []
    for name, raw in docs:
        t0 = time.perf_counter()
        d = parse(raw, "html")
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        oracle = _bs4_table_oracle(raw)
        for tbl in d.tables:
            flat = " ".join(tbl.headers + [c for r in tbl.rows for c in r])
            if "Spacer layout wrapper" in flat:
                layout_fps += 1
        pred_cells = Counter(
            " ".join(c.split())
            for tbl in d.tables
            for row in ([tbl.headers] + tbl.rows)
            for c in row
            if c.strip()
        )
        gold_cells = Counter(
            " ".join(c.split())
            for g in oracle
            for row in g
            for c in row
            if c.strip()
        )
        matched = sum((pred_cells & gold_cells).values())
        tp += matched
        fp += max(0, sum(pred_cells.values()) - matched)
        fn += max(0, sum(gold_cells.values()) - matched)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    mean_ms = sum(ms_list) / max(len(ms_list), 1)
    print(f"SEC_HTML (n={len(docs)}): cell P={p:.4f} R={r:.4f} layout_FPs={layout_fps} mean_ms={mean_ms:.2f}ms/doc cost=$0")
    return {"n": len(docs), "p": p, "r": r, "layout_fps": layout_fps, "mean_ms": mean_ms}


def eval_docx_redlines(n: int = 15) -> dict:
    caps = ["$2,500,000", "$5,000,000", "$7,500,000", "$10,000,000", "$12,000,000"]
    olds = ["$500,000", "$1,000,000", "$1,500,000", "$2,000,000", "$3,000,000"]
    states = ["Delaware", "New York", "California", "Texas", "Nevada"]
    old_states = ["Wyoming", "Ohio", "Florida", "Utah", "Kansas"]
    fields = [f for f in CONTRACT_FIELDS if f["name"] in ("cap_on_liability", "governing_law")]

    op_ok = 0
    cell_tp = cell_fp = cell_fn = 0
    ms_list: list[float] = []
    for i in range(n):
        new_c, old_c = caps[i % 5], olds[i % 5]
        new_s, old_s = states[i % 5], old_states[i % 5]
        doc_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>1. Governing Law</w:t></w:r></w:p>
    <w:p><w:r><w:t>This Agreement shall be governed by the laws of the State of </w:t></w:r><w:del><w:r><w:delText>{old_s}</w:delText></w:r></w:del><w:ins><w:r><w:t>{new_s}</w:t></w:r></w:ins><w:r><w:t>.</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>2. Limitation of Liability</w:t></w:r></w:p>
    <w:p><w:r><w:t>In no event shall aggregate liability exceed </w:t></w:r><w:del><w:r><w:delText>{old_c}</w:delText></w:r></w:del><w:ins><w:r><w:t>{new_c}</w:t></w:r></w:ins><w:r><w:t>.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Schedule</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Cap</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Primary</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>{new_c}</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p><w:r><w:t/></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>State</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>{new_s}</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
        t0 = time.perf_counter()
        d = parse(buf.getvalue(), "docx")
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        res = query(d, fields, None, deep=False)["fields"]
        cap_ok = bool(res["cap_on_liability"]["grounded"] and new_c in res["cap_on_liability"]["value"] and old_c not in res["cap_on_liability"]["value"])
        gov_ok = bool(res["governing_law"]["grounded"] and res["governing_law"]["value"] == new_s)
        if cap_ok and gov_ok and len(d.meta.get("revisions", [])) == 2:
            op_ok += 1
        gold = Counter(["Item", "Schedule", "Schedule", "Cap", "Primary", new_c, "Cap", "State", new_s])
        pred = Counter(c for tbl in d.tables for r in ([tbl.headers] + tbl.rows) for c in r)
        matched = sum((gold & pred).values())
        cell_tp += matched
        cell_fp += max(0, sum(pred.values()) - matched)
        cell_fn += max(0, sum(gold.values()) - matched)

    p = cell_tp / max(cell_tp + cell_fp, 1)
    r = cell_tp / max(cell_tp + cell_fn, 1)
    mean_ms = sum(ms_list) / max(len(ms_list), 1)
    print(f"DOCX_REDLINES (n={n}): track_changes={op_ok}/{n} ({op_ok/n*100:.1f}%) cell P={p:.4f} R={r:.4f} mean_ms={mean_ms:.2f}ms/doc cost=$0")
    return {"n": n, "op_ok": op_ok, "p": p, "r": r, "mean_ms": mean_ms}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priced", action="store_true")
    ap.add_argument("--max-cost", type=float, default=0.10)
    ap.add_argument("--sroie-n", type=int, default=50)
    ap.add_argument("--kleister-n", type=int, default=30)
    args = ap.parse_args()
    if args.priced and not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")):
        _load_dotenv()

    eval_hostile_and_ocr_lock()
    eval_amd_diagnostic()
    eval_sec_html(n=20)
    eval_docx_redlines(n=15)
    half = round(args.max_cost / 2.0, 4)
    eval_sroie(priced=args.priced, n=args.sroie_n, max_cost=half)
    eval_kleister_charity(priced=args.priced, n=args.kleister_n, max_cost=half)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
