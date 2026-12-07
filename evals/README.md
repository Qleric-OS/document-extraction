# Evals index (52 scripts)

Canonical entry point: `python3 evals/run_battery.py` — runs the 15
standing `$0` regression gates sequentially and exits `0` iff every
floor holds. Floors below are the v1.0 Pre-Phase 6 bars (§13.5).

Conventions: every gate prints `EXIT-CRITERION PASS|FAIL` and returns
`0|1`. `$0` suites are deterministic (seeded); anything needing a key,
a priced model call, or an unvendored dataset lives outside the battery.
`eval_reading.py` runs standalone-first inside the battery (timing
sensitive: XY-Cut/IR latency must be measured uncontended).

## Standing Gates (15 suites, all in `run_battery.py`)

| Script | What it gates | Floor |
|---|---|---|
| `eval.py` | Accuracy + grounding integrity, all packs | LOCAL 400/400, fg=0 |
| `eval_amend.py [corpus]` | L1 amend + L2 renew operative chains | 46/46, 59/59, stale=0 |
| `eval_fifth.py` | Fifth-domain portability, resolver unchanged | 11/11, stale=0 |
| `eval_retrieve.py` | Gold-span retrieval recall | 12/12, avg_chars≤220 |
| `score_tables.py` | Golden invoice tables + bboxes | 4/4 |
| `score_table_corpus.py` | Seeded table corpus (merged shapes) | merged 6/6 |
| `eval_pubtables.py` | PubTables-1M complex/merged, n=100 | P≥0.959, R≥0.965, ug=0 |
| `eval_tables_leg10.py` | Leg 10 cross-page stitch + Table-to-JSON | Leg10 PASS |
| `eval_reading.py` | Leg 9 XY-Cut order + stateless IR | XY-Cut≥0.96, IR<20ms, ug=0 |
| `eval_hrdoc.py` | HRDoc outline-tree TEDS, n=50 | ≥0.8075 |
| `eval_vrdu.py` | VRDU ad-buy KV micro-F1, n=50 | ≥0.8362, fg=0 |
| `eval_patch.py` | Section patches + delta arithmetic | 60/60, stale=0, fg=0 |
| `eval_contested.py` | L4 contradiction abstention vs controls | 30/30, 0/20 FA, fg=0 |
| `eval_leg16.py` | Leg 16 override closure + external gaps | 45/45, F1=1.000, graph<25ms |
| `eval_leg18.py` | Leg 18 override/conflict/invariants/proof | 100% + proof<1ms, 30/30 tamper |

## Phase 1–5 Leg Harnesses (not in battery)

Per-leg acceptance records; most need keys, priced calls, or external
data. (`eval_leg16.py` / `eval_leg18.py` double as standing gates above.)

| Script | Covers |
|---|---|
| `eval_leg11.py` | MMLongBench-Doc retrieval, AzulSa lazy speedup, CUAD expiration |
| `eval_leg12.py` | OCR hostile/SROIE/Kleister + SEC HTML & DOCX |
| `eval_leg13.py` | AzulSa lazy+query, BM25+ long-doc, MMLongBench-Doc |
| `eval_leg14.py` | RapidOCR engine + scanned table hierarchy |
| `eval_leg15.py` | (see file docstring) |
| `eval_leg17.py` | Live Map-Filter-Reduce long-doc eval (keyed, priced) |

## Dataset / Corpus Generators

Seeded, reproducible builders for `samples/*_corpus/` and table sets.
Run once; outputs are committed.

| Script | Builds |
|---|---|
| `generate.py` | Synthetic messy corpus + exact truth |
| `generate_amend.py` | L1 amendment-pair corpus |
| `generate_renew.py` | L2 renewal operative-date corpus |
| `generate_fifth.py` | Fifth-domain versioned corpus |
| `generate_patch.py` | Section-patch & delta corpus |
| `generate_contested.py` | L4 contradiction/control corpus |
| `generate_retrieve.py` | Retrieval corpus + decoys + gold spans |
| `generate_tables.py` | Invoice-table corpus |
| `generate_multipage_tables.py` | Leg 10 multipage table benchmark |
| `score_fintab_build.py` | FinTabNet.c text-layer PDF renderer |

## Private / Optional / Priced Harnesses, Meters & Workbenches

Not standing gates: need keys, private data, unvendored datasets, or
measure (meters) rather than gate.

| Script | Why not standing |
|---|---|
| `bench_big_tier.py` | Priced model head-to-head meter |
| `bench_ingest.py` | Parse-throughput meter (not a gate) |
| `bench_retrieval.py` | Retrieval cost meter (not a gate) |
| `eval_abstention.py` | Cross-domain abstention benchmark (mixed) |
| `eval_compile.py` | Leg 8 schema-compiler eval (needs VRDU/Kleister) |
| `eval_contractnli.py` | External ContractNLI probe (needs dataset) |
| `eval_ecfr.py` | External eCFR probe (needs dataset) |
| `eval_quantum_tables.py` | CUAD/Quantum table spot-checks |
| `score_fintab.py` | FinTabNet benchmark (needs FinTabNet split) |
| `retrieve.py` | Retrieval workbench (interactive tuning) |
| `real_truth.py` / `real_truth_local.py` | Your-docs validation pattern + private overlay |
| `validate_field_blind.py` | Blind CUAD validation (needs CUAD) |
| `validate_obligation_blind.py` | Blind CUAD obligations (needs CUAD) |
| `validate_real.py` | Private-docs validation (needs your docs) |
| `_private/adapter + scorers (5)` | BLB SPA / SROIE / VQA private adapters |

Also here: `exit_gates.md` (per-gate metric archive),
`benchmarks_private.md` (private notes), `fintab100.txt` (seed list).
