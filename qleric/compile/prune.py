"""Leave-one-out pruning, fail-fast validation, and Python pack codegen.

Evaluates induced $0 candidates strictly via leave-one-out cross-validation
across seed traces, keeping only high-precision candidates (>= 0.90) and
compiling everything else to retrieval-budgeted LLM specs. Zero domain words.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import pprint
from typing import Any

from .. import grounding
from ..core import query
from ..ingest.types import Document
from ..layout.kv import find_kv
from ..types import validate_fields
from .induce import (
    collect_schema_kv_labels,
    induce_kv_candidates,
    induce_local_candidates,
    induce_retrieve,
    induce_table_candidates,
    infer_shape,
    values_match,
)
from .traces import SeedTrace, collect_traces


def _variant_key(spec: dict[str, Any]) -> tuple[Any, ...]:
    strat = spec.get("strategy")
    if strat == "kv":
        return ("kv", bool(spec.get("reject")), tuple(spec.get("directions") or ()))
    if strat == "local":
        return ("local", bool(spec.get("match_first")), spec.get("tie_break", ""))
    return (strat,)


def _extract_pred(entry: dict[str, Any], field_name: str, strategy: str | None) -> str | None:
    val = entry.get("value")
    if val is None:
        return None
    if strategy == "table" and isinstance(val, list):
        vals = [str(it.get(field_name, "")).strip() for it in val if isinstance(it, dict) and it.get(field_name)]
        return vals[0] if vals else None
    return str(val).strip() or None


def _all_candidates(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
    *,
    sibling_anchors: set[str] | None = None,
    hit_cache: dict | None = None,
) -> tuple[list[dict[str, Any]], str]:
    cands: list[dict[str, Any]] = []
    shape = "open_text"
    kv_cands, kv_shape = induce_kv_candidates(
        docs, traces, field_meta, sibling_anchors=sibling_anchors, hit_cache=hit_cache
    )
    cands.extend(kv_cands)
    if kv_shape != "open_text":
        shape = kv_shape
    tbl_cands, tbl_shape = induce_table_candidates(docs, traces, field_meta)
    cands.extend(tbl_cands)
    if shape == "open_text" and tbl_shape != "open_text":
        shape = tbl_shape
    loc_cands, loc_shape = induce_local_candidates(docs, traces, field_meta)
    cands.extend(loc_cands)
    if shape == "open_text" and loc_shape != "open_text":
        shape = loc_shape
    if shape == "open_text":
        pos_vals = [t.value for t in traces if t is not None]
        if pos_vals:
            shape, _ = infer_shape(pos_vals)
    return cands, shape


def evaluate_loo(
    docs: list[Document],
    traces: list[SeedTrace | None],
    field_meta: dict[str, str],
    shape: str,
    *,
    schema: list[dict[str, str]] | None = None,
    traces_by_field: dict[str, list[SeedTrace | None]] | None = None,
    fold_sibs_by_idx: list[set[str]] | None = None,
    hit_cache: dict | None = None,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Run true leave-one-out evaluation across k seed docs per candidate variant."""
    n = len(docs)
    stats: dict[tuple[Any, ...], dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    fname = field_meta["name"]

    for i in range(n):
        train_docs = docs[:i] + docs[i + 1:]
        train_traces = traces[:i] + traces[i + 1:]
        fold_sibs: set[str] | None = None
        if fold_sibs_by_idx is not None:
            fold_sibs = fold_sibs_by_idx[i]
        elif schema is not None and traces_by_field is not None:
            train_all = {k: v[:i] + v[i + 1:n] for k, v in traces_by_field.items()}
            fold_sibs = collect_schema_kv_labels(train_docs, train_all, schema, hit_cache=hit_cache)
        cands, _ = _all_candidates(
            train_docs, train_traces, field_meta, sibling_anchors=fold_sibs, hit_cache=hit_cache
        )
        gold_tr = traces[i]
        gold_val = gold_tr.value if gold_tr is not None else None
        seen_keys: set[tuple[Any, ...]] = set()
        for cand in cands:
            vk = _variant_key(cand)
            if vk in seen_keys:
                continue
            seen_keys.add(vk)
            if cand.get("strategy") == "kv":
                kv = find_kv(docs[i], cand, sibling_anchors=fold_sibs)
                pred = None
                if kv:
                    tpage = (
                        [docs[i].pages[kv["page_number"] - 1]]
                        if 1 <= kv["page_number"] <= len(docs[i].pages)
                        else docs[i].pages
                    )
                    lines = kv.get("lines") or []
                    ok = (
                        all(grounding.locate(ln, tpage) for ln in lines)
                        if len(lines) > 1
                        else bool(grounding.locate(kv["verbatim"], tpage))
                    )
                    if ok:
                        pred = str(kv["value"]).strip() or None
            else:
                res = query(docs[i], [cand], None, deep=False, min_confidence="high")
                entry = res["fields"].get(fname) or {}
                pred = _extract_pred(entry, fname, cand.get("strategy"))
            if pred is None:
                if gold_val is not None:
                    stats[vk]["fn"] += 1
            elif gold_val is not None and values_match(pred, gold_val, shape):
                stats[vk]["tp"] += 1
            else:
                stats[vk]["fp"] += 1

    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    pos_total = sum(1 for t in traces if t is not None)
    for vk, counts in stats.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        p = tp / max(tp + fp, 1)
        r = tp / max(pos_total, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        out[vk] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return out


def compile_pack(
    docs: list[Document],
    schema: list[dict[str, str]],
    *,
    pdf_datas: list[bytes | None] | None = None,
    max_cost_usd: float = 0.05,
    min_precision: float = 0.90,
    min_recall: float = 0.30,
    precollected_traces: tuple[dict[str, list[SeedTrace | None]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile plain-English ``[{name, hint}]`` schema into a validated FieldSpec pack.

    Runs grounded ``llm-small`` trace collection (if not precollected), induces
    candidate $0 specs, prunes via leave-one-out precision/recall, validates the
    emitted FieldSpecs, and returns ``(compiled_fields, report)``.
    """
    if precollected_traces is not None:
        traces_by_field, trace_stats = precollected_traces
    else:
        traces_by_field, trace_stats = collect_traces(
            docs, schema, pdf_datas=pdf_datas, max_cost_usd=max_cost_usd
        )

    n_used = int(trace_stats.get("docs_processed", len(docs)))
    seed_docs = docs[:n_used]
    traces_used = {k: v[:n_used] for k, v in traces_by_field.items()}
    hit_cache: dict = {}
    all_sibs = collect_schema_kv_labels(seed_docs, traces_used, schema, hit_cache=hit_cache)
    fold_sibs_by_idx = (
        [
            collect_schema_kv_labels(
                seed_docs[:i] + seed_docs[i + 1:],
                {k: v[:i] + v[i + 1:] for k, v in traces_used.items()},
                schema,
                hit_cache=hit_cache,
            )
            for i in range(n_used)
        ]
        if n_used >= 3
        else None
    )
    compiled: list[dict[str, Any]] = []
    field_reports: list[dict[str, Any]] = []

    strat_pref = {"kv": 2, "table": 2, "local": 1}

    for item in schema:
        name = item["name"].strip()
        hint = item.get("hint", "").strip()
        field_meta = {"name": name, "hint": hint}
        ftr = traces_used[name]
        n_pos = sum(1 for t in ftr if t is not None)
        presence_rate = n_pos / max(len(seed_docs), 1)
        nullable = n_pos < len(seed_docs)

        retrieve_keys, ctx_budget = induce_retrieve(seed_docs, ftr, field_meta)
        full_cands, shape = _all_candidates(
            seed_docs, ftr, field_meta, sibling_anchors=all_sibs, hit_cache=hit_cache
        )
        loo_metrics = (
            evaluate_loo(
                seed_docs, ftr, field_meta, shape,
                schema=schema, traces_by_field=traces_used,
                fold_sibs_by_idx=fold_sibs_by_idx, hit_cache=hit_cache,
            )
            if n_pos >= 2 and len(seed_docs) >= 3
            else {}
        )

        best_choice: tuple[float, int, float, dict[str, Any], dict[str, Any]] | None = None
        for cand in full_cands:
            vk = _variant_key(cand)
            m = loo_metrics.get(vk)
            if not m:
                continue
            if m["tp"] < 2 or m["precision"] < min_precision or m["recall"] < min_recall:
                continue
            score_tuple = (
                round(m["f1"], 4),
                strat_pref.get(cand.get("strategy", ""), 0),
                m["precision"],
            )
            if best_choice is None or score_tuple > best_choice[:3]:
                best_choice = (*score_tuple, cand, m)

        if best_choice is not None:
            _, _, _, chosen, chosen_m = best_choice
            spec = dict(chosen)
            spec["hint"] = hint
            supports_router_meta = spec["strategy"] in ("kv", "local")
            if supports_router_meta:
                spec["retrieve"] = retrieve_keys
                spec["context_budget"] = ctx_budget
                if nullable:
                    spec["nullable"] = True
            escalate_miss = not (
                chosen_m["recall"] >= 0.80
                or (chosen_m["recall"] >= 0.70 and presence_rate <= 0.65)
            )
            if not escalate_miss and supports_router_meta:
                spec["escalate_miss"] = False
            compiled.append(spec)
            field_reports.append({
                "name": name,
                "strategy": spec["strategy"],
                "shape": shape,
                "presence": f"{n_pos}/{len(seed_docs)}",
                "p_loo": round(chosen_m["precision"], 4),
                "r_loo": round(chosen_m["recall"], 4),
                "tp": chosen_m["tp"],
                "fp": chosen_m["fp"],
                "fn": chosen_m["fn"],
                "escalate_miss": escalate_miss,
                "context_budget": ctx_budget,
            })
        else:
            # Summarize best LOO score seen before pruning to llm
            best_seen = max(loo_metrics.values(), key=lambda x: (x["precision"], x["f1"]), default=None)
            spec = {
                "name": name,
                "strategy": "llm",
                "hint": hint,
                "retrieve": retrieve_keys,
                "context_budget": ctx_budget,
            }
            if nullable:
                spec["nullable"] = True
            compiled.append(spec)
            field_reports.append({
                "name": name,
                "strategy": "llm",
                "shape": shape,
                "presence": f"{n_pos}/{len(seed_docs)}",
                "p_loo": round(best_seen["precision"], 4) if best_seen else 0.0,
                "r_loo": round(best_seen["recall"], 4) if best_seen else 0.0,
                "tp": best_seen["tp"] if best_seen else 0,
                "fp": best_seen["fp"] if best_seen else 0,
                "fn": best_seen["fn"] if best_seen else n_pos,
                "escalate_miss": True,
                "context_budget": ctx_budget,
            })

    validate_fields(compiled)
    report = {
        "compile_cost_usd": trace_stats.get("cost_usd", 0.0),
        "docs_processed": n_used,
        "budget_hit": bool(trace_stats.get("budget_hit", False)),
        "fields": field_reports,
    }
    return compiled, report


def codegen_pack(
    fields: list[dict[str, Any]],
    *,
    var_name: str = "FIELDS",
    title: str = "Compiled Field Pack",
) -> str:
    """Emit auditable standalone Python source defining validated FieldSpecs."""
    validate_fields(fields)
    if not var_name.isidentifier():
        raise ValueError(f"invalid variable name: {var_name!r}")
    body = pprint.pformat(fields, sort_dicts=False, width=100)
    src = (
        f'"""{title} (auto-generated by qleric.compile)."""\n'
        f"from __future__ import annotations\n\n"
        f"{var_name}: list[dict] = {body}\n"
    )
    ast.parse(src)
    return src
