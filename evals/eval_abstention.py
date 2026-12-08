"""Cross-domain unanswerable abstention benchmark.

Evaluates honest abstention (>= 90%) and 0.00 false grounds across two external
public benchmarks (cached locally in /tmp):
  1. Kleister NDA dev-0 (`effective_date`, `jurisdiction` -> `governing_law`,
     `term` -> `expiration_date` absent labels)
  2. MMLongBench-Doc (`answer == "Not answerable"`, born-digital PDFs only)

Usage:
  python3 evals/eval_abstention.py [--mm-n 25] [--max-cost 0.05] [--keyless]
"""
from __future__ import annotations

import argparse
import lzma
import os
import random
import socket
import sys
import urllib.parse
import urllib.request
from pathlib import Path

socket.setdefaulttimeout(20)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals._private.vqa_adapter import question_fields  # noqa: E402
from qleric import costs, grounding, parse, query  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.packs import CONTRACT_FIELDS  # noqa: E402

KLEISTER_DIR = Path(os.getenv("KLEISTER_DIR", "/tmp/kleister_nda"))
MM_DIR = Path(os.getenv("MM_DIR", "/tmp/mmlongbench"))
_KLEISTER_BASE = "https://raw.githubusercontent.com/applicaai/kleister-nda/master/dev-0"
_MM_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main"


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _ensure_kleister() -> tuple[list[str], list[str]]:
    KLEISTER_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("expected.tsv", "in.tsv.xz"):
        dest = KLEISTER_DIR / name
        if not dest.exists():
            urllib.request.urlretrieve(f"{_KLEISTER_BASE}/{name}", dest)
    exp_lines = (KLEISTER_DIR / "expected.tsv").read_text(encoding="utf-8").splitlines()
    in_lines = lzma.open(KLEISTER_DIR / "in.tsv.xz", "rt", encoding="utf-8").read().splitlines()
    return exp_lines, in_lines


def _ensure_mm_parquet() -> Path:
    MM_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = MM_DIR / "train.parquet"
    if not pq_path.exists():
        urllib.request.urlretrieve(f"{_MM_BASE}/data/train-00000-of-00001.parquet", pq_path)
    return pq_path


def _check_exact_grounded(res_entry: dict, doc: Document) -> bool:
    val = res_entry.get("value")
    if val is None:
        return True
    if not res_entry.get("grounded"):
        return False
    use_exact = str(res_entry.get("source", "")).startswith("llm")
    spans = res_entry.get("spans")
    if isinstance(spans, list) and spans:
        return all(bool(grounding.locate(str(s), doc.pages, exact=use_exact)) for s in spans)
    verb = res_entry.get("verbatim") or ""
    nl_parts = [p.strip() for p in verb.splitlines() if p.strip()]
    if len(nl_parts) > 1:
        parts: list[str] = []
        for p in nl_parts:
            parts.extend([x.strip() for x in p.split(" ; ") if x.strip()])
    else:
        parts = [p.strip() for p in verb.split(" ; ") if p.strip()]
    return bool(parts) and (
        bool(grounding.locate(verb, doc.pages, exact=use_exact))
        or all(grounding.locate(p, doc.pages, exact=use_exact) for p in parts)
    )


def run_kleister(deep: bool, max_cost: float, min_conf: str) -> dict:
    from qleric.types import validate_fields

    exp_lines, in_lines = _ensure_kleister()
    fmap = {f["name"]: f for f in CONTRACT_FIELDS}
    kleister_term = {
        "name": "term",
        "strategy": "llm",
        "hint": (
            "finite duration of the agreement itself (e.g. '2 years', '36 months'); "
            "ignore confidentiality survival periods, non-compete, or non-solicitation durations; "
            "return null if the agreement term is indefinite, at-will, until terminated, or no finite duration is stated"
        ),
        "retrieve": [
            "initial term", "term of this agreement", "remain in effect",
            "duration of this agreement", "agreement shall continue",
        ],
        "nullable": True,
    }
    validate_fields([kleister_term])
    # Map Kleister absent keys to matching schemas.
    key_map = [
        ("effective_date", fmap["effective_date"]),
        ("jurisdiction", fmap["governing_law"]),
        ("term", kleister_term),
    ]
    total = abstained = false_grounds = 0
    per_key: dict[str, list[int]] = {k: [0, 0] for k, _ in key_map}
    fp_examples: list[tuple[str, str, str]] = []
    for exp_ln, in_ln in zip(exp_lines, in_lines):
        present = {kv.split("=", 1)[0] for kv in exp_ln.split()}
        absent_fields = [(k, f) for k, f in key_map if k not in present]
        if not absent_fields:
            continue
        cols = in_ln.split("\t")
        fname = cols[0]
        raw_text = cols[2].replace("\\n", "\n") if len(cols) > 2 else ""
        chunks = [raw_text[i:i + 3500] for i in range(0, len(raw_text), 3500)] or [""]
        doc = Document(format="TXT", pages=[Page(number=i + 1, text=c) for i, c in enumerate(chunks)])
        use_deep = deep and costs.total()["cost_usd"] < max_cost
        res = query(doc, [f for _, f in absent_fields], None, deep=use_deep, min_confidence=min_conf)
        for k, f in absent_fields:
            entry = res["fields"].get(f["name"]) or {}
            if not _check_exact_grounded(entry, doc):
                false_grounds += 1
            val = entry.get("value")
            is_abs = val is None
            total += 1
            abst_cnt = per_key[k]
            abst_cnt[1] += 1
            if is_abs:
                abstained += 1
                abst_cnt[0] += 1
            else:
                fp_examples.append((fname[:28], k, f"{val!r} ({entry.get('confidence')}/{entry.get('source')})"))
    return {
        "total": total,
        "abstained": abstained,
        "rate": abstained / max(total, 1),
        "false_grounds": false_grounds,
        "per_key": {k: f"{v[0]}/{v[1]}" for k, v in per_key.items()},
        "fps": fp_examples[:12],
    }


def run_mmlongbench(n: int, seed: int, deep: bool, max_cost: float, min_conf: str) -> dict:
    import fitz
    import pyarrow.parquet as pq

    pq_path = _ensure_mm_parquet()
    df = pq.read_table(pq_path).to_pandas()
    unans = df[df["answer"] == "Not answerable"]
    by_doc: dict[str, list[dict]] = {}
    for _, row in unans.iterrows():
        by_doc.setdefault(str(row["doc_id"]), []).append(row.to_dict())
    rng = random.Random(seed)
    doc_ids = sorted(by_doc.keys())
    rng.shuffle(doc_ids)

    pdfs_dir = MM_DIR / "documents"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    doc_cache: dict[str, Document | None] = {}
    total = abstained = false_grounds = scanned_skipped = 0
    fp_examples: list[tuple[str, str, str]] = []

    for doc_id in doc_ids:
        if total >= n or (deep and costs.total()["cost_usd"] >= max_cost):
            break
        pdf_path = pdfs_dir / doc_id
        if not pdf_path.exists():
            url = f"{_MM_BASE}/documents/{urllib.parse.quote(doc_id)}"
            tmp_path = pdfs_dir / f"{doc_id}.part"
            try:
                urllib.request.urlretrieve(url, tmp_path)
                os.replace(tmp_path, pdf_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                continue
        if doc_id not in doc_cache:
            try:
                # Born-digital gate: skip scanned/image-only PDFs before OCR ingest.
                fd = fitz.open(pdf_path)
                n_pp = len(fd)
                empty = sum(1 for pg in fd if not (pg.get_text("text") or "").split())
                fd.close()
                if n_pp == 0 or empty > n_pp * 0.3:
                    scanned_skipped += 1
                    doc_cache[doc_id] = None
                    continue
                d = parse(pdf_path.read_bytes(), "pdf")
                if all(p.ocr for p in d.pages):
                    scanned_skipped += 1
                    doc_cache[doc_id] = None
                else:
                    doc_cache[doc_id] = d
            except Exception:
                scanned_skipped += 1
                doc_cache[doc_id] = None
        doc = doc_cache[doc_id]
        if doc is None:
            continue
        qs = [{"id": f"q{i}", "question": r["question"]}
              for i, r in enumerate(by_doc[doc_id][:max(1, n - total)], 1)]
        qfields = question_fields(qs)
        use_deep = deep and costs.total()["cost_usd"] < max_cost
        res = query(doc, qfields, None, deep=use_deep, min_confidence=min_conf)
        for q, f in zip(qs, qfields):
            entry = res["fields"].get(f["name"]) or {}
            if not _check_exact_grounded(entry, doc):
                false_grounds += 1
            val = entry.get("value")
            total += 1
            if val is None:
                abstained += 1
            else:
                fp_examples.append((doc_id[:24], q["question"][:48], f"{str(val)[:32]} ({entry.get('source')})"))
            if total >= n:
                break
    return {
        "total": total,
        "abstained": abstained,
        "rate": abstained / max(total, 1),
        "false_grounds": false_grounds,
        "scanned_skipped": scanned_skipped,
        "fps": fp_examples[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-cost", type=float, default=0.05)
    ap.add_argument("--min-confidence", choices=("low", "high"), default="high")
    ap.add_argument("--keyless", action="store_true")
    args = ap.parse_args()

    deep = not args.keyless
    if deep and not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        _load_dotenv()

    c0 = costs.total()["cost_usd"]
    kl = run_kleister(deep=deep, max_cost=args.max_cost, min_conf=args.min_confidence)
    c1 = costs.total()["cost_usd"]
    mm = run_mmlongbench(n=args.mm_n, seed=args.seed, deep=deep, max_cost=args.max_cost, min_conf=args.min_confidence)
    c2 = costs.total()["cost_usd"]

    print(f"KLEISTER_NDA_ABSENT (deep={deep}, min_conf={args.min_confidence}): "
          f"{kl['abstained']}/{kl['total']} ({kl['rate']:.2%}) fg={kl['false_grounds']} "
          f"per_key={kl['per_key']} cost=${c1 - c0:.6f}")
    if kl["fps"]:
        for fp in kl["fps"][:8]:
            print("  kleister_fp:", fp)
    print(f"MMLONGBENCH_UNANS   (deep={deep}, min_conf={args.min_confidence}): "
          f"{mm['abstained']}/{mm['total']} ({mm['rate']:.2%}) fg={mm['false_grounds']} "
          f"scanned_skipped={mm['scanned_skipped']} cost=${c2 - c1:.6f}")
    if mm["fps"]:
        for fp in mm["fps"][:8]:
            print("  mm_fp:", fp)


if __name__ == "__main__":
    main()
