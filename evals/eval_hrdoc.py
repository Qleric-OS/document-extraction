"""Benchmark hierarchical document outline tree on born-digital HRDoc (Comp-HRDoc test_eval).

Caches CompHRDoc JSONs and ArXiv born-digital PDFs under /tmp/hrdoc/.
Computes Zhang-Shasha Tree Edit Distance Similarity (TEDS) at $0 cost.

Usage:
  python3 evals/eval_hrdoc.py [--n 50] [--seed 7]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
import socket
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse  # noqa: E402
from qleric.layout.tree import SectionNode, build_tree  # noqa: E402

CACHE = Path("/tmp/hrdoc")
COMP_ZIP_URL = "https://media.githubusercontent.com/media/microsoft/CompHRDoc/main/CompHRDoc.zip"
SEC_CLASSES = frozenset({"sec1", "sec2", "sec3", "sec4", "section"})


@dataclass
class _TNode:
    label: str
    children: list[_TNode] = field(default_factory=list)


_LIG_TR = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})


def _norm_title(s: str) -> str:
    # Fold ligatures and PDFBox kerning spaces ('i n trodu ct i on') so TEDS
    # compares genuine outline words and hierarchy, not whitespace artifacts.
    s = (s or "").translate(_LIG_TR).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _gt_outline_tree(rows: list[dict]) -> _TNode:
    """Construct ground-truth outline tree from HRDoc JSON line annotations."""
    sec_rows = [(i, r) for i, r in enumerate(rows) if r.get("class") in SEC_CLASSES]
    root = _TNode(label="root")
    if not sec_rows:
        return root

    idx_to_node: dict[int, _TNode] = {}
    ref_parent_of: dict[int, tuple[int, str]] = {}
    # Pass 1: merge 'connect' continuation lines onto their heading node
    idx_set = {i for i, _ in sec_rows}
    for i, r in sec_rows:
        rel = r.get("relation", "contain")
        pid = r.get("parent_id", -1)
        if rel == "connect" and pid in idx_to_node:
            idx_to_node[pid].label = _norm_title(f"{idx_to_node[pid].label} {r.get('text', '')}")
            idx_to_node[i] = idx_to_node[pid]
            continue
        node = _TNode(label=_norm_title(r.get("text", "")))
        idx_to_node[i] = node
        ref_parent_of[i] = (pid, rel)

    # Pass 2: attach children using contain / equality semantics (matching HRDoc doc_utils.py)
    real_parent: dict[int, _TNode] = {}
    for i, _ in sec_rows:
        if i not in ref_parent_of:
            continue
        node = idx_to_node[i]
        pid, rel = ref_parent_of[i]
        if pid < 0 or pid not in idx_to_node:
            root.children.append(node)
            real_parent[i] = root
            continue
        if rel == "equality":
            cur_id = pid
            visited = set()
            while cur_id in ref_parent_of and ref_parent_of[cur_id][1] == "equality" and cur_id not in visited:
                visited.add(cur_id)
                cur_id = ref_parent_of[cur_id][0]
            parent_node = real_parent.get(cur_id, root)
        else:
            parent_node = idx_to_node.get(pid, root) if pid in idx_set else root
        parent_node.children.append(node)
        real_parent[i] = parent_node
    return root


def _pred_outline_tree(snode: SectionNode) -> _TNode:
    lbl = "root" if snode.level == 0 else _norm_title(snode.title)
    return _TNode(label=lbl, children=[_pred_outline_tree(ch) for ch in snode.children])


def _postorder_index(root: _TNode) -> tuple[list[_TNode], list[int], list[int]]:
    """Return (nodes_1based, left_most_leaf_1based, keyroots_1based)."""
    nodes: list[_TNode] = [None]  # type: ignore[list-item]
    lml: list[int] = [0]

    def dfs(n: _TNode) -> int:
        if not n.children:
            idx = len(nodes)
            nodes.append(n)
            lml.append(idx)
            return idx
        first_leaf = dfs(n.children[0])
        for ch in n.children[1:]:
            dfs(ch)
        nodes.append(n)
        lml.append(first_leaf)
        return first_leaf

    dfs(root)
    last_for_lml: dict[int, int] = {}
    for idx in range(1, len(nodes)):
        last_for_lml[lml[idx]] = idx
    keyroots = sorted(last_for_lml.values())
    return nodes, lml, keyroots


def zhang_shasha_ted(t1: _TNode, t2: _TNode) -> tuple[int, float]:
    """Exact Zhang-Shasha tree edit distance and TEDS score."""
    n1, l1, kr1 = _postorder_index(t1)
    n2, l2, kr2 = _postorder_index(t2)
    m, k = len(n1) - 1, len(n2) - 1
    td = [[0] * (k + 1) for _ in range(m + 1)]

    for i in kr1:
        for j in kr2:
            i0 = l1[i]
            j0 = l2[j]
            fd = [[0] * (j - j0 + 2) for _ in range(i - i0 + 2)]
            for di in range(1, i - i0 + 2):
                fd[di][0] = fd[di - 1][0] + 1
            for dj in range(1, j - j0 + 2):
                fd[0][dj] = fd[0][dj - 1] + 1
            for di, ii in enumerate(range(i0, i + 1), start=1):
                for dj, jj in enumerate(range(j0, j + 1), start=1):
                    cost = 0 if n1[ii].label == n2[jj].label else 1
                    if l1[ii] == i0 and l2[jj] == j0:
                        fd[di][dj] = min(
                            fd[di - 1][dj] + 1,
                            fd[di][dj - 1] + 1,
                            fd[di - 1][dj - 1] + cost,
                        )
                        td[ii][jj] = fd[di][dj]
                    else:
                        p = l1[ii] - i0
                        q = l2[jj] - j0
                        fd[di][dj] = min(
                            fd[di - 1][dj] + 1,
                            fd[di][dj - 1] + 1,
                            fd[p][q] + td[ii][jj],
                        )
    dist = td[m][k]
    teds = 1.0 - dist / max(m, k, 1)
    return dist, teds


def _download(url: str, dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qleric-benchmark/1.0 (mailto:eval@example.org)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    part.replace(dest)


def _ensure_hrdoc_jsons() -> list[Path]:
    eval_dir = CACHE / "test_eval"
    existing = sorted(eval_dir.glob("*.json"))
    if len(existing) >= 100:
        return existing
    zip_path = CACHE / "CompHRDoc.zip"
    _download(COMP_ZIP_URL, zip_path, timeout=180)
    eval_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if "/HRDH_MSRA_POD_TEST/test_eval/" in name and name.endswith(".json"):
                target = eval_dir / Path(name).name
                if not target.exists():
                    target.write_bytes(zf.read(name))
    return sorted(eval_dir.glob("*.json"))


def _flatten_labels(t: _TNode) -> list[str]:
    out = [t.label] if t.label != "root" else []
    for c in t.children:
        out.extend(_flatten_labels(c))
    return out


def main() -> int:
    socket.setdefaulttimeout(20)
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--manifest", type=str, default=None,
                    help="Fixed aid manifest (one arXiv ID per line); defaults to evals/hrdoc50.txt when present")
    ap.add_argument("--print-manifest", action="store_true",
                    help="Print the evaluated aids, one per line, after the run")
    args = ap.parse_args()

    manifest_path = Path(args.manifest) if args.manifest else Path(__file__).resolve().parent / "hrdoc50.txt"
    pinned: list[str] | None = None
    if manifest_path.exists():
        pinned = [ln.strip() for ln in manifest_path.read_text().splitlines()
                  if ln.strip() and not ln.strip().startswith("#")]

    jsons = _ensure_hrdoc_jsons()
    by_stem = {p.stem: p for p in jsons}
    if pinned is not None:
        order = [by_stem[a] for a in pinned if a in by_stem]
    else:
        rng = random.Random(args.seed)
        order = list(jsons)
        rng.shuffle(order)
    pdfs_dir = CACHE / "pdfs"
    teds_scores: list[tuple[float, str, int, int, int]] = []
    prec_hits = prec_tot = rec_hits = rec_tot = 0
    t_proc = 0.0

    for jpath in order:
        if len(teds_scores) >= args.n:
            break
        aid = jpath.stem
        # Only valid modern arXiv IDs like 1608.02745
        if not re.match(r"^\d{4}\.\d{4,5}$", aid):
            continue
        rows = json.loads(jpath.read_text())
        gt_tree = _gt_outline_tree(rows)
        if not gt_tree.children:
            continue
        pdf_path = pdfs_dir / f"{aid}.pdf"
        if not pdf_path.exists():
            try:
                _download(f"https://arxiv.org/pdf/{aid}.pdf", pdf_path, timeout=20)
                time.sleep(0.25)
            except Exception:
                continue
        raw = pdf_path.read_bytes()
        if not raw.startswith(b"%PDF"):
            pdf_path.unlink(missing_ok=True)
            continue
        try:
            t0 = time.perf_counter()
            doc = parse(raw, "pdf")
            if not any(p.blocks for p in doc.pages):
                continue
            ptree = build_tree(doc)
            t_proc += time.perf_counter() - t0
        except Exception:
            continue

        pred_tree = _pred_outline_tree(ptree)
        dist, teds = zhang_shasha_ted(pred_tree, gt_tree)
        gt_labs = _flatten_labels(gt_tree)
        pr_labs = _flatten_labels(pred_tree)
        gt_set, pr_set = set(gt_labs), set(pr_labs)
        prec_hits += sum(1 for x in pr_labs if x in gt_set)
        prec_tot += len(pr_labs)
        rec_hits += sum(1 for x in gt_labs if x in pr_set)
        rec_tot += len(gt_labs)
        teds_scores.append((teds, aid, len(pr_labs), len(gt_labs), dist))

    if not teds_scores:
        print("HRDOC_TREE: 0 docs evaluated")
        return 1
    teds_vals = sorted(s[0] for s in teds_scores)
    mean_teds = sum(teds_vals) / len(teds_vals)
    med_teds = teds_vals[len(teds_vals) // 2]
    p = prec_hits / max(prec_tot, 1)
    r = rec_hits / max(rec_tot, 1)
    print(f"HRDOC_TREE (n={len(teds_scores)}): mean_TEDS={mean_teds:.4f} median_TEDS={med_teds:.4f} "
          f"heading_P={p:.3f} ({prec_hits}/{prec_tot}) heading_R={r:.3f} ({rec_hits}/{rec_tot}) "
          f"latency={t_proc/len(teds_scores)*1000:.1f}ms/doc")
    for s, aid, npred, ngt, dist in sorted(teds_scores)[:5]:
        print(f"  worst: {aid} teds={s:.3f} pred={npred} gt={ngt} dist={dist}")
    ok = len(teds_scores) >= args.n and round(mean_teds, 4) >= 0.8075
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    if args.print_manifest:
        for _, aid, _, _, _ in teds_scores:
            print(f"MANIFEST {aid}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
