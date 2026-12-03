"""Financial-table benchmark: static financial pack on a seeded n=100 FinTabNet.c split.

Cell-level recall/precision over money/numeric body cells, plus invoice
control (0 claims), grounding (0 ungrounded), and dispatcher timing.

Data layout (override with FIN_DATA):
  $FIN_DATA/pdf/FinTabNet.c-PDF_Annotations/<ID>_tables.json  (truth)
  $FIN_DATA/pages100/<ID>.pdf                                 (synth PDFs)

Usage:
  PYTHONPATH=. python3 evals/score_fintab.py --build   # seed split + synth PDFs
  PYTHONPATH=. python3 evals/score_fintab.py           # score; exit 0 when the target is met

Target: >=85% cell recall and >=98%
cell precision with 0 false grounds at $0 and <5ms/table dispatch;
invoice pack claims 0/100; 30-doc corpus + 4 goldens pass separately.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, query  # noqa: E402
from qleric.ingest.types import Document  # noqa: E402
from qleric.packs import FINANCIAL_FIELDS, INVOICE_FIELDS  # noqa: E402
from qleric.tables import _table_items  # noqa: E402

FIN = next(f for f in FINANCIAL_FIELDS if f["name"] == "line_items")
INV = next(f for f in INVOICE_FIELDS if f["name"] == "line_items")

DATA = Path(os.environ.get("FIN_DATA", "/tmp/fintabnet"))
SRC = DATA / "pdf" / "FinTabNet.c-PDF_Annotations"
PAGES = DATA / "pages100"
SPLIT = Path("evals/fintab100.txt")
SEED = 20261130
N = 100

MONEY = re.compile(r"[$%£€¥]|\d{1,3}(,\d{3})+(\.\d+)?|\d,\d{2}(?!\d)"
                    r"|\b(?:USD|EUR|GBP)\s*[\d,]+")
NUM = re.compile(r"^\(?[\d.]+\)?$")
YEAR = re.compile(r"\b((?:19|20)\d{4}|\d{4})\b")


def is_money_cell(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if MONEY.search(t):
        return True
    if NUM.match(t):
        return True
    bare = re.sub(r"\([^()]*\)", "", t)
    toks = [x for x in re.split(r"\s+", bare) if NUM.match(x)]
    return len(toks) >= 2


def norm_val(t: str) -> str:
    return re.sub(r"[\s$,]", "", t or "")


def toks(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (t or "").lower()))


def year_tok(t: str) -> str | None:
    ys = YEAR.findall(t or "")
    return ys[0] if ys else None


def truth_cells(path: Path):
    """Per table: [(row_label, col_header, text)] for money body cells."""
    tables = json.load(open(path))
    out = []
    for t in tables:
        hdr_rows = {r for c in t["cells"] for r in c.get("row_nums", []) if c.get("is_column_header")}
        col_head: dict[int, list[str]] = {}
        for c in t["cells"]:
            if not c.get("is_column_header"):
                continue
            for j in c.get("column_nums", []):
                col_head.setdefault(j, []).append(c.get("pdf_text_content") or "")
        rows: dict[int, dict[int, str]] = {}
        for c in t["cells"]:
            if c.get("is_column_header"):
                continue
            txt = (c.get("pdf_text_content") or "").strip()
            if not txt:
                continue
            for r in c.get("row_nums", []):
                for j in c.get("column_nums", []):
                    rows.setdefault(r, {})[j] = txt
        tcells = []
        for r, cols in sorted(rows.items()):
            if r in hdr_rows:
                continue
            label = cols.get(min(cols), "") if cols else ""
            for j, txt in sorted(cols.items()):
                if is_money_cell(txt):
                    tcells.append((label, " ".join(col_head.get(j, [])), txt))
        out.append(tcells)
    return out


def score_table(all_truth, all_items):
    """Greedy bipartite match on (value, label overlap, year token).

    Truth and items pool at page level: table order is a parse artifact,
    not an identity. Label overlap gates every match so pooled scoring
    cannot launder a wrong-row value into a hit.
    """
    claimed = []
    for it in all_items:
        lab = it.get("label", "")
        for k, v in it.items():
            if k in ("label", "verbatim", "bboxes", "page_number") or not v:
                continue
            if is_money_cell(v):
                claimed.append({"label": lab, "key": k, "value": v, "used": False})
    denom = [t for t in all_truth if toks(t[0])]
    hits = 0
    for lab, col, txt in denom:
        want, lt, yt = norm_val(txt), toks(lab), year_tok(col)
        best = None
        for c in claimed:
            if c["used"] or norm_val(c["value"]) != want:
                continue
            if not (toks(c["label"]) & lt):
                continue
            cy = year_tok(c["key"])
            if yt and cy and yt != cy:
                continue
            if best is None or (yt and cy and yt == cy):
                best = c
                if yt and cy and yt == cy:
                    break
        if best is not None:
            best["used"] = True
            hits += 1
    fp = sum(1 for c in claimed if not c["used"])
    return hits, len(denom), len(claimed), fp


def build() -> None:
    from evals.score_fintab_build import render  # local import: synth renderer
    ids = sorted(p.stem.replace("_tables", "") for p in SRC.glob("*_tables.json"))
    rng = random.Random(SEED)
    sample = sorted(rng.sample(ids, min(N, len(ids))))
    SPLIT.write_text("\n".join(sample) + "\n")
    PAGES.mkdir(parents=True, exist_ok=True)
    for i in sample:
        tables = json.load(open(SRC / f"{i}_tables.json"))
        render(tables, str(PAGES / f"{i}.pdf"))
    print(f"wrote split {SPLIT} ({len(sample)} ids) + {len(sample)} PDFs -> {PAGES}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        build()
        return 0
    sample = [ln.strip() for ln in open(SPLIT) if ln.strip()]
    tot_t = tot_c = tot_hit = tot_fp = tot_tables = 0
    inv_claims = ungrounded = 0
    t_all = t_parse = 0.0
    for i in sample:
        tables_truth = truth_cells(SRC / f"{i}_tables.json")
        t0 = time.perf_counter()
        raw = open(PAGES / f"{i}.pdf", "rb").read()
        t_parse += time.perf_counter() - t0
        doc = parse(raw, "pdf")
        res = query(doc, [FIN], pdf_data=raw)
        node = res["fields"]["line_items"]
        if (node.get("value") or []) and not node.get("grounded"):
            ungrounded += 1
        inv_claims += len(_table_items(doc, INV))
        all_items, dt = [], 0.0
        for t in doc.tables:
            sub = Document(format="pdf", pages=doc.pages, tables=[t])
            s = time.perf_counter()
            all_items.extend(_table_items(sub, FIN))
            dt += time.perf_counter() - s
        t_all += dt
        tot_tables += len(doc.tables)
        pooled_truth = [cell for tt in tables_truth for cell in tt]
        h, tt, tc, fp = score_table(pooled_truth, all_items)
        tot_hit += h
        tot_t += tt
        tot_c += tc
        tot_fp += fp
    rec = tot_hit / tot_t if tot_t else 0.0
    prec = (tot_c - tot_fp) / tot_c if tot_c else 1.0
    ms = t_all / tot_tables * 1000 if tot_tables else 0.0
    print(f"tables={tot_tables} truth_cells={tot_t} claimed_cells={tot_c}")
    print(f"recall={tot_hit}/{tot_t}={rec:.3f} precision={tot_c - tot_fp}/{tot_c}={prec:.4f}")
    print(f"invoice_claims={inv_claims} ungrounded={ungrounded}")
    print(f"dispatch={ms:.2f}ms/table parse={t_parse / len(sample) * 1000:.0f}ms/page")
    ok = rec >= 0.85 and prec >= 0.98 and ungrounded == 0 and inv_claims == 0 and ms < 5.0
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
