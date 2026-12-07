"""Leg 13 evaluation harness: AzulSa 111pp lazy+query speedup, long-doc BM25+ retrieval, MMLongBench-Doc."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.bench_retrieval import run_long_docs  # noqa: E402
from evals.eval_leg11 import eval_azulsa, eval_mmlongbench  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-long-docs", action="store_true")
    args = ap.parse_args()

    print("=== 1. AzulSa 111pp (10 fields, deep=False, warm) ===")
    eval_azulsa()
    az = eval_azulsa()

    print("\n=== 2. MMLongBench-Doc (cached digital/layout) ===")
    mm = eval_mmlongbench()

    if not args.skip_long_docs:
        print("\n=== 3. CUAD Long-Docs Retrieval (bench_retrieval.py --long-docs) ===")
        run_long_docs()

    if az:
        print(
            f"\nSummary: azulsa_lazy={az['lazy_ms']:.0f}ms ({az['speedup']:.2f}x, diffs={len(az['diffs'])})"
        )
    if mm:
        dp = (mm["struct_pg"] - mm["flat_pg"]) / max(mm["pg_den"], 1) * 100
        da = (mm["struct_ans"] - mm["flat_ans"]) / max(mm["ans_den"], 1) * 100
        print(f"Summary: mmlongbench page_recall={dp:+.1f} pts, ans_recall={da:+.1f} pts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
