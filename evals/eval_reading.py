"""Benchmark Leg 9 (2D XY-Cut reading order & canonical stateless DocumentIR).

Evaluates:
  1. Real public multi-column academic pages from cached HRDoc test_eval JSONs
     (/tmp/hrdoc/): concordant-pair reading-order accuracy vs naive (y, x)
     top-to-bottom sort + ms/page.
  2. Adversarial multi-layout suite (60 PyMuPDF PDFs across 6 layout classes:
     two_col_sym, three_col, sidebar_asym, band_sandwich, rotated_multi,
     justified_single): reading-order accuracy, DocumentIR latency, 100%
     grounding, and 0 duplicated table-prose rows.

Usage:
  python3 evals/eval_reading.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import grounding, parse, to_ir, to_markdown  # noqa: E402
from qleric.layout.reading import order_blocks  # noqa: E402

HRDOC_DIR = Path("/tmp/hrdoc")
_READ_CLASSES = frozenset({"title", "sec1", "sec2", "sec3", "sec4", "fstline", "paraline", "caption"})


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    bb = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / (aa + bb - inter)


def _concordant_rate(gt_indices: list[int]) -> tuple[int, int]:
    """Count concordant (i < j and idx[i] < idx[j]) vs total unordered pairs."""
    n = len(gt_indices)
    conc = tot = 0
    for i in range(n):
        ai = gt_indices[i]
        for j in range(i + 1, n):
            aj = gt_indices[j]
            if ai == aj:
                continue
            tot += 1
            if ai < aj:
                conc += 1
    return conc, tot


def _match_gt_to_blocks(gt_rows: list[dict], blocks: list) -> list[int]:
    """Map GT reading-order rows to their index in ordered ``blocks``."""
    matched: list[int] = []
    block_norms = [_norm(b.text) for b in blocks]
    for r in gt_rows:
        gbox = r["box"]
        gn = _norm(r.get("text", ""))
        if not gn or len(gn) < 4:
            continue
        best_i = -1
        best_sc = 0.0
        for idx, b in enumerate(blocks):
            ov = _iou(gbox, b.bbox)
            bn = block_norms[idx]
            txt_bonus = 0.0
            if bn == gn:
                txt_bonus = 0.8
            elif gn in bn or bn in gn:
                txt_bonus = 0.4
            sc = ov + txt_bonus
            if ov >= 0.20 and sc > best_sc:
                best_sc = sc
                best_i = idx
        if best_i < 0:
            # Exact text fallback when line bbox differs slightly
            for idx, bn in enumerate(block_norms):
                if bn == gn:
                    best_i = idx
                    break
        if best_i >= 0:
            matched.append(best_i)
    return matched


def eval_hrdoc_reading_order() -> tuple[float, float, int, float]:
    pdfs_dir = HRDOC_DIR / "pdfs"
    te_dir = HRDOC_DIR / "test_eval"
    if not pdfs_dir.is_dir() or not te_dir.is_dir():
        print("HRDOC reading-order: SKIP (/tmp/hrdoc missing)")
        return 1.0, 1.0, 0, 0.0

    pdfs = sorted(f for f in os.listdir(pdfs_dir) if f.endswith(".pdf"))
    manifest_path = Path(__file__).resolve().parent / "hrdoc50.txt"
    if manifest_path.exists():
        pinned = {
            f"{ln.strip()}.pdf"
            for ln in manifest_path.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        filtered = [f for f in pdfs if f in pinned]
        if filtered:
            pdfs = filtered
    conc_xy = conc_raw = tot_pairs = 0
    pages_eval = 0
    t_ord = 0.0

    for pf in pdfs:
        jf = te_dir / (pf[:-4] + ".json")
        if not jf.exists():
            continue
        gt_all = json.loads(jf.read_text())
        by_pg: dict[int, list[dict]] = {}
        for r in gt_all:
            if r.get("class") in _READ_CLASSES:
                by_pg.setdefault(int(r["page"]), []).append(r)

        multi_pgs: list[int] = []
        for pg_idx, rows in by_pg.items():
            if not rows:
                continue
            pw = max(r["box"][2] for r in rows)
            mid = pw / 2.0
            left = [r for r in rows if r["box"][2] < mid + 15.0]
            right = [r for r in rows if r["box"][0] > mid - 15.0]
            if len(left) >= 6 and len(right) >= 6:
                multi_pgs.append(pg_idx)
        if not multi_pgs:
            continue

        raw_bytes = (pdfs_dir / pf).read_bytes()
        doc = parse(raw_bytes, "pdf")
        fdoc = fitz.open(stream=raw_bytes, filetype="pdf")
        try:
            for pg_idx in multi_pgs:
                if pg_idx >= len(doc.pages):
                    continue
                p = doc.pages[pg_idx]
                if not p.blocks:
                    continue
                pw = float(fdoc[pg_idx].rect.width)
                ph = float(fdoc[pg_idx].rect.height)
                t0 = time.perf_counter()
                xy_blks = order_blocks(p.blocks, page_width=pw, page_height=ph)
                t_ord += time.perf_counter() - t0
                naive_blks = sorted(p.blocks, key=lambda b: (round(b.bbox[1] / 2.0), b.bbox[0]))

                rows = by_pg[pg_idx]
                m_xy = _match_gt_to_blocks(rows, xy_blks)
                m_na = _match_gt_to_blocks(rows, naive_blks)
                c1, t1 = _concordant_rate(m_xy)
                c0, t0_p = _concordant_rate(m_na)
                conc_xy += c1
                tot_pairs += t1
                conc_raw += c0 if t0_p == t1 else round(c0 * t1 / max(t0_p, 1))
                pages_eval += 1
        finally:
            fdoc.close()

    acc_xy = conc_xy / max(tot_pairs, 1)
    acc_raw = conc_raw / max(tot_pairs, 1)
    ms_pg = t_ord / max(pages_eval, 1) * 1000.0
    print(
        f"HRDOC_MULTICOL_READING (pages={pages_eval}, pairs={tot_pairs}): "
        f"XY-Cut={acc_xy:.4f} vs naive(y,x)={acc_raw:.4f} (+{acc_xy - acc_raw:.4f}) "
        f"order={ms_pg:.2f}ms/page cost=$0"
    )
    return acc_xy, acc_raw, pages_eval, ms_pg


def _make_adversarial_case(kind: str, seed_i: int) -> tuple[bytes, list[str], list[str]]:
    """Build deterministic PDF + ground-truth probe token order + forbidden table-prose duplicates."""
    doc = fitz.open()
    pw, ph = (792.0, 612.0) if kind == "rotated_multi" else (612.0, 792.0)
    pg = doc.new_page(width=pw, height=ph)
    gt_tokens: list[str] = []
    tbl_tokens: list[str] = []

    if kind == "two_col_sym":
        for i in range(8):
            y = 90 + i * 20
            tok = f"L2C_{seed_i}_{i}"
            pg.insert_textbox(fitz.Rect(48, y, 288, y + 18), f"{tok} left column prose words alpha beta.", fontsize=10)
            gt_tokens.append(tok)
        for i in range(8):
            y = 90 + i * 20
            tok = f"R2C_{seed_i}_{i}"
            pg.insert_textbox(fitz.Rect(324, y, 564, y + 18), f"{tok} right column prose words delta epsilon.", fontsize=10)
            gt_tokens.append(tok)
    elif kind == "three_col":
        xs = [(36, "C1"), (225, "C2"), (415, "C3")]
        for x, tag in xs:
            for i in range(7):
                y = 90 + i * 20
                tok = f"{tag}_{seed_i}_{i}"
                pg.insert_text((x, y), f"{tok} column body prose alpha beta.", fontsize=9.5)
                gt_tokens.append(tok)
    elif kind == "sidebar_asym":
        side_left = (seed_i % 2 == 0)
        main_x = 205 if side_left else 42
        main_x1 = 568 if side_left else 390
        side_x = 36 if side_left else 435
        for i in range(8):
            y = 90 + i * 20
            tok = f"MAIN_{seed_i}_{i}"
            pg.insert_textbox(fitz.Rect(main_x, y, main_x1, y + 18), f"{tok} primary wide column narrative technical structure.", fontsize=10.5)
            gt_tokens.append(tok)
        for i in range(8):
            y = 90 + i * 20
            tok = f"SIDE_{seed_i}_{i}"
            pg.insert_textbox(fitz.Rect(side_x, y, side_x + 125, y + 18), f"{tok} side note", fontsize=8.5)
            if side_left:
                gt_tokens.append(tok)
        if not side_left:
            gt_tokens.extend(f"SIDE_{seed_i}_{i}" for i in range(8))
    elif kind == "band_sandwich":
        t_tok = f"TITLE_{seed_i}"
        pg.insert_text((48, 52), f"1. {t_tok} Full Width Heading Across Document", fontsize=14)
        gt_tokens.append(t_tok)
        for col_x, tag in ((48, "UP_L"), (320, "UP_R")):
            for i in range(5):
                tok = f"{tag}_{seed_i}_{i}"
                pg.insert_text((col_x, 90 + i * 18), f"{tok} upper band prose words alpha beta.", fontsize=10)
                gt_tokens.append(tok)
        # Draw spanning table in middle band
        sh = pg.new_shape()
        for r in range(4):
            y0, y1 = 210 + r * 22, 232 + r * 22
            sh.draw_rect(fitz.Rect(48, y0, 300, y1))
            sh.draw_rect(fitz.Rect(300, y0, 560, y1))
        sh.finish(width=0.8)
        sh.commit()
        pg.insert_text((56, 224), "Item Name", fontsize=10)
        pg.insert_text((310, 224), "Amount", fontsize=10)
        for r in range(1, 4):
            ttok = f"TBLCELL_{seed_i}_{r}"
            pg.insert_text((56, 224 + r * 22), ttok, fontsize=10)
            pg.insert_text((310, 224 + r * 22), f"${100 * r}.00", fontsize=10)
            tbl_tokens.append(ttok)
        for col_x, tag in ((48, "LO_L"), (320, "LO_R")):
            for i in range(5):
                tok = f"{tag}_{seed_i}_{i}"
                pg.insert_text((col_x, 330 + i * 18), f"{tok} lower band prose words gamma delta.", fontsize=10)
                gt_tokens.append(tok)
    elif kind == "rotated_multi":
        for col_x, tag in ((48, "ROTL"), (420, "ROTR")):
            for i in range(7):
                tok = f"{tag}_{seed_i}_{i}"
                pg.insert_text((col_x, 80 + i * 20), f"{tok} rotated column prose alpha beta gamma.", fontsize=10)
                gt_tokens.append(tok)
        pg.set_rotation(90)
    elif kind == "justified_single":
        for i in range(8):
            y = 90 + i * 20
            t1 = f"JL_{seed_i}_{i}"
            t2 = f"JR_{seed_i}_{i}"
            pg.insert_text((48, y), f"{t1} alpha beta gamma delta epsilon eta theta.", fontsize=10)
            pg.insert_text((278, y), f"{t2} zeta eta theta iota kappa lambda mu.", fontsize=10)
            gt_tokens.extend([t1, t2])

    raw = doc.tobytes()
    doc.close()
    return raw, gt_tokens, tbl_tokens


def eval_adversarial_suite() -> tuple[float, float, int, int, float]:
    kinds = ["two_col_sym", "three_col", "sidebar_asym", "band_sandwich", "rotated_multi", "justified_single"]
    per_kind: dict[str, list[float]] = {k: [] for k in kinds}
    conc_tot = pair_tot = 0
    fg = dup_tbl = 0
    t_ord = t_ir = 0.0
    n_docs = 0

    for kind in kinds:
        for i in range(10):
            raw, gt_tokens, tbl_tokens = _make_adversarial_case(kind, i)
            doc = parse(raw, "pdf")
            t0 = time.perf_counter()
            blks = doc.pages[0].blocks
            _ = order_blocks(blks)
            t_ord += time.perf_counter() - t0

            positions: list[int] = []
            for tok in gt_tokens:
                idx = next((bi for bi, b in enumerate(blks) if tok in b.text), -1)
                if idx >= 0:
                    positions.append(idx)
            c, t = _concordant_rate(positions)
            conc_tot += c
            pair_tot += t
            per_kind[kind].append(c / max(t, 1))

            t1 = time.perf_counter()
            ir = to_ir(doc)
            md = to_markdown(doc, citations=True)
            t_ir += time.perf_counter() - t1
            n_docs += 1

            for node in ir["nodes"]:
                if node["kind"] in ("heading", "paragraph"):
                    lines = [ln for ln in node["text"].splitlines() if ln.strip()]
                    ok = bool(grounding.locate(node["text"], doc.pages)) or all(
                        grounding.locate(ln, doc.pages) for ln in lines
                    )
                    if not ok:
                        fg += 1
            para_blob = "\n".join(n["text"] for n in ir["nodes"] if n["kind"] == "paragraph")
            for tt in tbl_tokens:
                if tt in para_blob:
                    dup_tbl += 1
            if not md.strip():
                fg += 1

    acc = conc_tot / max(pair_tot, 1)
    ord_ms = t_ord / max(n_docs, 1) * 1000.0
    ir_ms = t_ir / max(n_docs, 1) * 1000.0
    print(f"\nADVERSARIAL_LAYOUT_SUITE (docs={n_docs}, pairs={pair_tot}): overall={acc:.4f} order={ord_ms:.2f}ms/pg ir+md={ir_ms:.2f}ms/doc fg={fg} dup_tbl={dup_tbl} cost=$0")
    for k in kinds:
        mean_k = sum(per_kind[k]) / max(len(per_kind[k]), 1)
        print(f"  {k:<18}: mean_acc={mean_k:.4f}")
    return acc, ord_ms, fg, dup_tbl, ir_ms


def eval_real_ir_10_50pp(limit: int = 15) -> tuple[int, float, float, int]:
    """Benchmark to_ir/to_markdown latency & 100% node bbox grounding on real 10-50pp PDFs."""
    pdf_dir = HRDOC_DIR / "pdfs"
    if not pdf_dir.exists():
        return 0, 0.0, 0.0, 0
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    t_ir = t_md = 0.0
    n_docs = ug = 0
    for p in pdfs:
        doc = parse(p.read_bytes(), "pdf")
        if not (10 <= len(doc.pages) <= 50):
            continue
        t0 = time.perf_counter()
        ir = to_ir(doc)
        t1 = time.perf_counter()
        md = to_markdown(doc, citations=True)
        t2 = time.perf_counter()
        t_ir += t1 - t0
        t_md += t2 - t1
        ug += sum(1 for n in ir["nodes"] if len(n.get("bbox") or []) != 4 or n.get("page_number", 0) < 1)
        if not md.strip():
            ug += 1
        n_docs += 1
        if n_docs >= limit:
            break
    if n_docs == 0:
        return 0, 0.0, 0.0, 0
    mean_ir = t_ir / n_docs * 1000.0
    mean_md = t_md / n_docs * 1000.0
    print(f"\nIR_REAL_DOCS_10_50PP (docs={n_docs}): mean_ir={mean_ir:.2f}ms/doc mean_md={mean_md:.2f}ms/doc ug={ug} cost=$0")
    return n_docs, mean_ir, mean_md, ug


def main() -> int:
    acc_hr, _, hr_pages, hr_ms = eval_hrdoc_reading_order()
    acc_adv, adv_ms, fg, dup_tbl, ir_ms = eval_adversarial_suite()
    n_real, real_ir_ms, real_md_ms, real_ug = eval_real_ir_10_50pp()
    ok = (
        (hr_pages == 0 or acc_hr >= 0.96)
        and acc_adv >= 0.92
        and max(hr_ms, adv_ms) < 5.0
        and ir_ms < 20.0
        and fg == 0
        and dup_tbl == 0
        and (n_real == 0 or (real_ug == 0 and real_ir_ms < 20.0 and real_md_ms < 20.0))
    )
    print("\nEXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
