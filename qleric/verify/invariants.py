"""Declarative $0 cross-field invariant checks: scalars, sums, ratios, bounds."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from ..normalize.canonical import _extract_numeric, _parse_comparable


_ORDER_OPS = frozenset({"le", "lt", "ge", "gt", "eq", "ne"})


def _compare_values(op: str, va: Any, vb: Any, tol: float = 0.01) -> tuple[bool, bool]:
    """Compare two values under op. Returns (evaluated, ok)."""
    ka = _parse_comparable(va)
    kb = _parse_comparable(vb)
    ta, xa = ka
    tb, xb = kb
    num_types = {"num", "money"}
    if ta in num_types and tb in num_types:
        diff = float(xa) - float(xb)
        if op == "eq":
            return True, abs(diff) <= tol
        if op == "ne":
            return True, abs(diff) > tol
        if op == "le":
            return True, diff <= tol
        if op == "lt":
            return True, diff < -tol or float(xa) < float(xb)
        if op == "ge":
            return True, diff >= -tol
        if op == "gt":
            return True, diff > tol or float(xa) > float(xb)
    if ta != tb:
        return False, True
    if ta in ("date", "pct", "dur"):
        if op == "eq":
            return True, xa == xb
        if op == "ne":
            return True, xa != xb
        if op == "le":
            return True, xa <= xb
        if op == "lt":
            return True, xa < xb
        if op == "ge":
            return True, xa >= xb
        if op == "gt":
            return True, xa > xb
    if ta == "num_unit" and xa[1] == xb[1]:
        da, db = float(xa[0]), float(xb[0])
        if op == "eq":
            return True, abs(da - db) <= tol
        if op == "ne":
            return True, abs(da - db) > tol
        if op == "le":
            return True, da - db <= tol
        if op == "lt":
            return True, da < db
        if op == "ge":
            return True, da - db >= -tol
        if op == "gt":
            return True, da > db
    if ta == "str":
        if op == "eq":
            return True, xa == xb
        if op == "ne":
            return True, xa != xb
    return False, True


def _serialize_invariant(inv: Any) -> list | None:
    if not isinstance(inv, (list, tuple)) or not inv:
        return None
    op = str(inv[0])
    if op == "custom":
        return None
    out: list[Any] = []
    for item in inv:
        if isinstance(item, tuple):
            out.append(list(item))
        elif isinstance(item, (str, int, float, bool)) or item is None:
            out.append(item)
        elif isinstance(item, list):
            out.append([x for x in item])
        else:
            return None
    return out


def check_invariants(
    fields_result: dict[str, dict],
    invariants: Sequence,
) -> list[dict[str, Any]]:
    """Evaluate declarative $0 cross-field scalar, sum, ratio, bound, and custom rules."""
    violations: list[dict[str, Any]] = []
    if not invariants or not isinstance(fields_result, dict):
        return violations

    def _get_grounded(fname: str) -> tuple[bool, Any]:
        rec = fields_result.get(fname)
        if not isinstance(rec, dict):
            return False, None
        if not rec.get("grounded") or rec.get("value") is None:
            return False, None
        return True, rec.get("value")

    for inv in invariants:
        if not isinstance(inv, (list, tuple)) or len(inv) < 2:
            continue
        op = str(inv[0])
        if op in _ORDER_OPS and len(inv) >= 3:
            fa, fb = str(inv[1]), str(inv[2])
            tol = float(inv[3]) if len(inv) >= 4 and inv[3] is not None else 0.01
            oka, va = _get_grounded(fa)
            okb, vb = _get_grounded(fb)
            if not (oka and okb):
                continue
            ev, passed = _compare_values(op, va, vb, tol=tol)
            if ev and not passed:
                violations.append({
                    "rule": _serialize_invariant(inv) or [op, fa, fb],
                    "op": op,
                    "fields": [fa, fb],
                    "values": {fa: va, fb: vb},
                    "message": f"invariant failed: {fa} ({va!r}) {op} {fb} ({vb!r})",
                })
        elif op == "sum_eq" and len(inv) >= 3:
            parts_spec = inv[1]
            total_field = str(inv[2])
            ok_tot, tot_raw = _get_grounded(total_field)
            if not ok_tot:
                continue
            tot_num = _extract_numeric(tot_raw)
            if tot_num is None:
                continue
            tol = float(inv[3]) if len(inv) >= 4 and inv[3] is not None else max(0.01, 1e-4 * abs(tot_num))
            if (
                isinstance(parts_spec, (list, tuple))
                and len(parts_spec) == 3
                and str(parts_spec[0]) == "table"
            ):
                tfield, col_key = str(parts_spec[1]), str(parts_spec[2])
                ok_tbl, tbl_val = _get_grounded(tfield)
                if not ok_tbl or not isinstance(tbl_val, list) or not tbl_val:
                    continue
                row_nums: list[float] = []
                for row in tbl_val:
                    if isinstance(row, dict) and col_key in row:
                        rn = _extract_numeric(row.get(col_key))
                        if rn is not None:
                            row_nums.append(rn)
                if not row_nums:
                    continue
                psum = sum(row_nums)
                if abs(psum - tot_num) > tol:
                    violations.append({
                        "rule": _serialize_invariant(inv) or [op, [tfield, col_key], total_field],
                        "op": op,
                        "fields": [tfield, total_field],
                        "values": {tfield: round(psum, 4), total_field: tot_raw},
                        "message": f"sum mismatch: {tfield}.{col_key} sum {psum:.4g} != {total_field} {tot_num:.4g}",
                    })
            elif isinstance(parts_spec, (list, tuple)) and parts_spec:
                part_fields = [str(pf) for pf in parts_spec]
                nums: list[float] = []
                vals_map: dict[str, Any] = {total_field: tot_raw}
                skip = False
                for pf in part_fields:
                    ok_p, pv = _get_grounded(pf)
                    if not ok_p:
                        skip = True
                        break
                    pn = _extract_numeric(pv)
                    if pn is None:
                        skip = True
                        break
                    nums.append(pn)
                    vals_map[pf] = pv
                if skip:
                    continue
                psum = sum(nums)
                if abs(psum - tot_num) > tol:
                    violations.append({
                        "rule": _serialize_invariant(inv) or [op, part_fields, total_field],
                        "op": op,
                        "fields": [*part_fields, total_field],
                        "values": vals_map,
                        "message": f"sum mismatch: sum({', '.join(part_fields)})={psum:.4g} != {total_field}={tot_num:.4g}",
                    })
        elif op == "ratio_bound" and len(inv) >= 5:
            num_f, den_f = str(inv[1]), str(inv[2])
            lo = float(inv[3]) if inv[3] is not None else None
            hi = float(inv[4]) if inv[4] is not None else None
            okn, vn = _get_grounded(num_f)
            okd, vd = _get_grounded(den_f)
            if not (okn and okd):
                continue
            xn, xd = _extract_numeric(vn), _extract_numeric(vd)
            if xn is None or xd is None or xd == 0:
                continue
            ratio = xn / xd
            if (lo is not None and ratio < lo - 1e-9) or (hi is not None and ratio > hi + 1e-9):
                violations.append({
                    "rule": _serialize_invariant(inv) or [op, num_f, den_f, lo, hi],
                    "op": op,
                    "fields": [num_f, den_f],
                    "values": {num_f: vn, den_f: vd, "ratio": round(ratio, 6)},
                    "message": f"ratio out of bounds: {num_f}/{den_f}={ratio:.4g} outside [{lo}, {hi}]",
                })
        elif op == "numeric_bound" and len(inv) >= 4:
            fn = str(inv[1])
            lo = float(inv[2]) if inv[2] is not None else None
            hi = float(inv[3]) if inv[3] is not None else None
            okv, val = _get_grounded(fn)
            if not okv:
                continue
            x = _extract_numeric(val)
            if x is None:
                continue
            if (lo is not None and x < lo - 1e-9) or (hi is not None and x > hi + 1e-9):
                violations.append({
                    "rule": _serialize_invariant(inv) or [op, fn, lo, hi],
                    "op": op,
                    "fields": [fn],
                    "values": {fn: val},
                    "message": f"bound failed: {fn}={x:.4g} outside [{lo}, {hi}]",
                })
        elif op == "in_set" and len(inv) >= 3:
            fn = str(inv[1])
            allowed_raw = inv[2]
            if not isinstance(allowed_raw, (list, tuple)) or not allowed_raw:
                continue
            case_sens = bool(inv[3]) if len(inv) >= 4 else False
            okv, val = _get_grounded(fn)
            if not okv:
                continue
            sv = " ".join(str(val).split())
            norm_v = sv if case_sens else sv.lower()
            allowed_norm = {
                (" ".join(str(a).split()) if case_sens else " ".join(str(a).split()).lower())
                for a in allowed_raw
            }
            if norm_v not in allowed_norm:
                violations.append({
                    "rule": _serialize_invariant(inv) or [op, fn, list(allowed_raw)],
                    "op": op,
                    "fields": [fn],
                    "values": {fn: val, "allowed": list(allowed_raw)},
                    "message": f"set check failed: {fn}={val!r} not in {list(allowed_raw)!r}",
                })
        elif op == "custom" and len(inv) >= 4 and callable(inv[3]):
            label = str(inv[1])
            fnames = [str(fn) for fn in (inv[2] or ())]
            fn_pred: Callable[[dict[str, Any]], bool] = inv[3]
            payload: dict[str, Any] = {}
            ready = True
            for fname in fnames:
                okf, val = _get_grounded(fname)
                if not okf:
                    ready = False
                    break
                payload[fname] = val
            if not ready or not fnames:
                continue
            try:
                passed = bool(fn_pred(payload))
            except Exception:
                passed = False
            if not passed:
                violations.append({
                    "rule": ["custom", label, fnames],
                    "op": "custom",
                    "fields": fnames,
                    "values": payload,
                    "message": f"custom invariant {label!r} failed on {fnames}",
                })
    return violations
