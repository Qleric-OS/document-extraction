"""VRDU ad-buy-form (DeepForm) benchmark for strategy='kv' at $0.

Caches dataset.jsonl.gz, meta.json, and sampled born-digital PDFs under
/tmp/vrdu/ad-buy-form/. Evaluates unrepeated form fields via strategy='kv'
with official type-aware matching (DateMatch, PriceMatch, NumericalStringMatch,
GeneralStringMatch, AddressMatch), micro/macro F1, latency, and false grounds.

Usage:
  python3 evals/eval_vrdu.py [--n 50] [--seed 7]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path
import random
import re
import socket
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import grounding, parse, query  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

CACHE = Path("/tmp/vrdu/ad-buy-form")
BASE_URL = "https://raw.githubusercontent.com/google-research-datasets/vrdu/main/ad-buy-form/main"

_DATE_SPAN = r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
_DATE_RE = re.compile(_DATE_SPAN)
_MONEY_VAL_RE = re.compile(r"(\$?\s*[\d,]+\.\d{2})\b")

def _clean_tv_addr(val: str | None) -> str | None:
    if not val:
        return None
    lines = [ln.strip() for ln in val.splitlines() if ln.strip()]
    if len(lines) >= 2:
        l0, l1 = lines[0], lines[1]
        if not any(ch.isdigit() for ch in l0) and not re.match(r"(?i)^p\.?o\.?\s*box\b", l0):
            if l1[:1].isdigit() or re.match(r"(?i)^p\.?o\.?\s*box\b", l1):
                lines = lines[1:]
    return "\n".join(lines) or None


# Static domain pack for VRDU ad-buy forms (mechanism stays 100% domain-free)
VRDU_ADBUY_FIELDS: list[dict] = [
    {
        "name": "advertiser",
        "strategy": "kv",
        "anchors": ["Advertiser", "Advertiser Name", "Client", "Sponsor"],
        "directions": ["inline", "right", "below"],
        "reject": r"^(?:code|id|ref|external id|number)$",
    },
    {
        "name": "agency",
        "strategy": "kv",
        "anchors": ["Agency", "Agency Name", "Buying Agency"],
        "directions": ["inline", "right", "below"],
        "reject": r"^(?:com|comm|commission|fee|id|ref|external id|\d+%)$",
    },
    {
        "name": "contract_num",
        "strategy": "kv",
        "anchors": [
            "Order / Rev", "Contract / Revision", "Contract #", "Contract No",
            "Order #", "Order Number", "Contract Number", "Contract ID", "Contract",
        ],
        "directions": ["right", "below", "inline"],
        "normalize": r"^\s*([A-Z0-9-]*\d[A-Za-z0-9-]*)",
    },
    {
        "name": "flight_from",
        "strategy": "kv",
        "anchors": ["Flight Dates", "Order Flight", "Contract Dates", "Broadcast Dates", "Flight", "Start Date", "Period"],
        "directions": ["right", "below", "inline"],
        "normalize": rf"^\s*({_DATE_SPAN})",
    },
    {
        "name": "flight_to",
        "strategy": "kv",
        "anchors": ["Flight Dates", "Order Flight", "Contract Dates", "Broadcast Dates", "Flight", "End Date", "Period"],
        "directions": ["right", "below", "inline"],
        "normalize": rf"(?:-\s*|to\s+|^\s*)({_DATE_SPAN})\s*$",
    },
    {
        "name": "gross_amount",
        "strategy": "kv",
        "anchors": ["Total $", "Grand Total", "Gross Total", "Order Total", "Total Gross", "Totals", "Gross Amount", "Total"],
        "directions": ["inline", "right", "below"],
        "normalize": r"(\$?\s*[\d,]+\.\d{2})\b",
    },
    {
        "name": "product",
        "strategy": "kv",
        "anchors": ["Product Desc", "Product Description", "Product", "Campaign"],
        "directions": ["inline", "right", "below"],
        "reject": r"^(?:code|id)$",
    },
    {
        "name": "property",
        "strategy": "kv",
        "anchors": ["Property", "Station", "Call Letters", "Market / Station", "Remit To", "Remit Address"],
        "directions": ["inline", "right", "below"],
        "reject": r"(?i)^(?:market\s*:|changes as of|po\s+box|\d+\s+[a-z])",
    },
    {
        "name": "tv_address",
        "strategy": "kv",
        "anchors": ["Remit Address", "Billing Address", "Station Address", "Remit To", "Remittance Address", "Send Payment To"],
        "directions": ["below", "inline", "right"],
        "multiline": True,
        "max_lines": 4,
        "clean": _clean_tv_addr,
    },
]


def _download(url: str, dest: Path, timeout: int = 25) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qleric-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
        while True:
            b = resp.read(65536)
            if not b:
                break
            f.write(b)
    part.replace(dest)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _parse_date(s: str) -> tuple[int, int, int] | None:
    s = (s or "").strip()
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$", s)
    if m:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000 if yr < 70 else 1900
        return (yr, mo, dy)
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return (dt.year, dt.month, dt.day)
        except ValueError:
            pass
    return None


def _parse_price(s: str) -> float | None:
    cleaned = re.sub(r"[^0-9.\-]", "", s or "")
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def _match_value(pred: str, gts: list[str], func: str) -> bool:
    for gt in gts:
        if func == "DateMatch":
            pd, gd = _parse_date(pred), _parse_date(gt)
            if pd and gd and pd == gd:
                return True
        elif func == "PriceMatch":
            pp, gp = _parse_price(pred), _parse_price(gt)
            if pp is not None and gp is not None and abs(pp - gp) <= 0.01:
                return True
        elif func == "NumericalStringMatch":
            if re.sub(r"[^A-Za-z0-9]", "", pred).lower() == re.sub(r"[^A-Za-z0-9]", "", gt).lower():
                return True
        elif func == "AddressMatch":
            if re.sub(r"[^a-z0-9]+", " ", pred.lower()).strip() == re.sub(r"[^a-z0-9]+", " ", gt.lower()).strip():
                return True
        if _norm_ws(pred) == _norm_ws(gt):
            return True
    return False


def main() -> int:
    socket.setdefaulttimeout(25)
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    validate_fields(VRDU_ADBUY_FIELDS)
    _download(f"{BASE_URL}/dataset.jsonl.gz", CACHE / "dataset.jsonl.gz")
    _download(f"{BASE_URL}/meta.json", CACHE / "meta.json")
    meta = json.loads((CACHE / "meta.json").read_text())
    match_funcs = meta["entity_name_to_match_func"]
    target_keys = [f["name"] for f in VRDU_ADBUY_FIELDS]

    recs = [json.loads(ln) for ln in gzip.open(CACHE / "dataset.jsonl.gz", "rt")]
    rng = random.Random(args.seed)
    order = list(recs)
    rng.shuffle(order)

    pdfs_dir = CACHE / "pdfs"
    per_field = {k: {"tp": 0, "fp": 0, "fn": 0} for k in target_keys}
    docs_eval = 0
    false_grounds = 0
    t_query = 0.0

    for rec in order:
        if docs_eval >= args.n:
            break
        fn = rec["filename"]
        pdf_path = pdfs_dir / fn
        if not pdf_path.exists():
            try:
                _download(f"{BASE_URL}/pdfs/{urllib.parse.quote(fn)}", pdf_path)
            except Exception:
                continue
        raw = pdf_path.read_bytes()
        try:
            doc = parse(raw, "pdf")
        except Exception:
            continue
        if not any(p.blocks for p in doc.pages) or any(p.ocr for p in doc.pages):
            continue

        gt_map: dict[str, list[str]] = {}
        for k, vals in rec["annotations"]:
            if isinstance(k, str) and k in per_field:
                gt_map[k] = [x[0].strip() for x in vals if x and isinstance(x[0], str) and x[0].strip()]

        t0 = time.perf_counter()
        res = query(doc, VRDU_ADBUY_FIELDS, pdf_data=raw, deep=False)
        t_query += time.perf_counter() - t0
        docs_eval += 1

        fields_out = res["fields"]
        for k in target_keys:
            r = fields_out.get(k) or {}
            pred = r.get("value")
            if pred is not None:
                vstr = r.get("verbatim") or ""
                lines = [ln for ln in vstr.splitlines() if ln.strip()]
                loc_ok = bool(vstr) and (
                    bool(grounding.locate(vstr, doc.pages))
                    or (len(lines) > 1 and all(grounding.locate(ln, doc.pages) for ln in lines))
                )
                if not r.get("grounded") or not loc_ok:
                    false_grounds += 1
            gts = gt_map.get(k, [])
            if pred is None and not gts:
                continue
            if pred is not None and gts and _match_value(str(pred), gts, match_funcs.get(k, "GeneralStringMatch")):
                per_field[k]["tp"] += 1
            elif pred is not None:
                per_field[k]["fp"] += 1
            elif gts:
                per_field[k]["fn"] += 1

    tp_tot = sum(s["tp"] for s in per_field.values())
    fp_tot = sum(s["fp"] for s in per_field.values())
    fn_tot = sum(s["fn"] for s in per_field.values())
    micro_p = tp_tot / max(tp_tot + fp_tot, 1)
    micro_r = tp_tot / max(tp_tot + fn_tot, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9)
    f1s = []
    for k, s in per_field.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        f1s.append(f1)
        print(f"  {k:<14} tp={s['tp']:>2} fp={s['fp']:>2} fn={s['fn']:>2} P={p:.3f} R={r:.3f} F1={f1:.3f}")
    macro_f1 = sum(f1s) / max(len(f1s), 1)
    ms_doc = t_query / max(docs_eval, 1) * 1000
    print(f"VRDU_ADBUY (n={docs_eval}): micro_F1={micro_f1:.4f} (P={micro_p:.3f} R={micro_r:.3f}) "
          f"macro_F1={macro_f1:.4f} fg={false_grounds} query={ms_doc:.1f}ms/doc cost=$0")
    ok = docs_eval >= args.n and round(micro_f1, 4) >= 0.8362 and false_grounds == 0 and ms_doc < 50.0
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
