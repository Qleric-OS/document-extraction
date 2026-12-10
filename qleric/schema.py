"""Stateless declarative SchemaSpec v1/v2 compiler & domain-free runtime executor.

Pure stdlib + internal qleric modules only. Zero domain vocabularies, zero
arbitrary code execution, zero mandatory extra dependencies. Compiles portable
JSON/dict/YAML/schema-model definitions into validated FieldSpec lists,
auto-inferred $0 normalizers, declarative cross-field invariants,
pure-data derived formula fields, and coverage/reconcile policies.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .algebra import AlgebraError as _AlgebraError
from .algebra import collect_leaf_refs as _algebra_leaf_refs
from .algebra import compile_expr as _compile_algebra_expr
from .algebra import order_derived_specs as _order_derived_specs
from .documents import Document
from .types import validate_fields

SCHEMA_VERSION = "2.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0", "2.0"})

class SchemaError(ValueError):
    """Raised when a declarative schema fails structural, type, or safety checks."""

# Domain-free structural capture presets mapped cleanly onto field types
NORMALIZE_PRESETS: dict[str, str] = {
    "date": (
        r"(\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"
        r"|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
        r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
        r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
        r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\.?,?\s+\d{4})"
    ),
    "money": (
        r"([$€£]?\s*(?:[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)[.,][0-9]{2}\s*(?:EUR|USD|GBP)?"
        r"|(?:EUR|USD|GBP)\s*(?:[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)[.,][0-9]{2}"
        r"|[$€£]\s*[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?(?:\s*(?:thousand|million|billion|[KMB]))?)"
    ),
    "pct": r"(\d+(?:\.\d+)?\s*(?:%|percent))",
    "dur": r"((?:[a-z]+\s*\(\s*\d+\s*\)|\d+)\s+(?:day|week|month|year)s?)",
    "number": r"([+-]?\d[\d,]*(?:\.\d+)?)",
    "id": r"([A-Za-z0-9][A-Za-z0-9\-/]{1,32})\s*$",
    "email": r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})",
}

_TOP_KEYS = frozenset({"schema_version", "domain_id", "description", "policy", "fields", "invariants",
                       "derived_fields"})
_POLICY_KEYS = frozenset({"coverage", "reconcile", "min_confidence", "max_cost_usd",
                           "deep", "compact", "escalate_low", "max_workers",
                           "heal", "heal_model", "max_heal_rounds", "max_heal_crops",
                           "visual", "visual_model", "max_visual_crops"})
_SCHEMA_ONLY_FIELD_KEYS = frozenset({"type", "values", "normalize_preset"})
_FORBIDDEN_CODE_KEYS = frozenset({"clean", "compute", "qualify", "clean_context", "fallback"})
_VALID_TYPES = frozenset({"string", "date", "money", "pct", "dur", "number", "id", "email", "enum", "table", "clause"})
_REGEX_FIELD_KEYS = frozenset({"normalize", "reject", "reject_span", "footer_re", "exclude", "member", "heading"})
_ORDER_INV_OPS = frozenset({"le", "lt", "ge", "gt", "eq", "ne"})
_ALLOWED_INV_OPS = _ORDER_INV_OPS | frozenset({"sum_eq", "ratio_bound", "numeric_bound", "in_set"})
_DOMAIN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_REDOS_NESTED_RE = re.compile(r"\([^()]*[+*][^()]*\)[+*]")
_DERIVED_TYPES = frozenset({"string", "date", "money", "pct", "dur", "number"})
_DERIVED_KEYS = frozenset({"name", "type", "expr", "unit", "currency", "scale", "tolerance", "description"})

@dataclass(frozen=True)
class CompiledSchema:
    schema_version: str
    domain_id: str
    description: str
    fields: tuple[dict[str, Any], ...]
    invariants: tuple[tuple[Any, ...], ...]
    policy: dict[str, Any]
    schema_sha256: str
    derived_fields: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "domain_id": self.domain_id,
                "description": self.description, "policy": dict(self.policy),
                "fields": [dict(f) for f in self.fields],
                "derived_fields": [dict(f) for f in self.derived_fields],
                "invariants": [list(inv) for inv in self.invariants], "schema_sha256": self.schema_sha256}

def _check_regex_safe(pattern: Any, label: str) -> None:
    if not isinstance(pattern, str):
        raise SchemaError(f"{label}: expected regex string, got {type(pattern).__name__}")
    if _REDOS_NESTED_RE.search(pattern):
        raise SchemaError(f"{label}: rejected nested-quantifier regex {pattern!r}")
    try:
        re.compile(pattern)
    except re.error as e:
        raise SchemaError(f"{label}: invalid regex {pattern!r}: {e}") from e

def _validate_policy(raw_pol: Any) -> dict[str, Any]:
    if raw_pol is None:
        return {}
    if not isinstance(raw_pol, dict):
        raise SchemaError(f"policy must be an object, got {type(raw_pol).__name__}")
    bad = sorted(set(raw_pol.keys()) - _POLICY_KEYS)
    if bad:
        raise SchemaError(f"unknown policy keys: {bad}")
    out: dict[str, Any] = {}
    if "coverage" in raw_pol:
        cov = raw_pol["coverage"]
        if cov not in ("fast", "full"):
            raise SchemaError(f"policy.coverage must be 'fast' or 'full', got {cov!r}")
        out["coverage"] = cov
    if "min_confidence" in raw_pol:
        mc = raw_pol["min_confidence"]
        if mc not in ("low", "high"):
            raise SchemaError(f"policy.min_confidence must be 'low' or 'high', got {mc!r}")
        out["min_confidence"] = mc
    for bk in ("reconcile", "compact", "escalate_low", "heal", "visual"):
        if bk in raw_pol:
            if not isinstance(raw_pol[bk], bool):
                raise SchemaError(f"policy.{bk} must be bool, got {raw_pol[bk]!r}")
            out[bk] = raw_pol[bk]
    for mk in ("heal_model", "visual_model"):
        if mk in raw_pol:
            mv = raw_pol[mk]
            if mv is not None and not isinstance(mv, str):
                raise SchemaError(f"policy.{mk} must be str or None, got {mv!r}")
            out[mk] = mv
    for ck in ("max_heal_rounds", "max_heal_crops", "max_visual_crops"):
        if ck in raw_pol:
            cv = raw_pol[ck]
            if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                raise SchemaError(f"policy.{ck} must be non-negative int, got {cv!r}")
            out[ck] = cv
    if "deep" in raw_pol:
        dv = raw_pol["deep"]
        if dv is not None and not isinstance(dv, bool):
            raise SchemaError(f"policy.deep must be bool or None, got {dv!r}")
        out["deep"] = dv
    if "max_cost_usd" in raw_pol:
        mc_usd = raw_pol["max_cost_usd"]
        if mc_usd is not None and (isinstance(mc_usd, bool) or not isinstance(mc_usd, (int, float)) or mc_usd < 0):
            raise SchemaError(f"policy.max_cost_usd must be non-negative float or None, got {mc_usd!r}")
        out["max_cost_usd"] = float(mc_usd) if mc_usd is not None else None
    if "max_workers" in raw_pol:
        mw = raw_pol["max_workers"]
        if isinstance(mw, bool) or not isinstance(mw, int) or mw <= 0:
            raise SchemaError(f"policy.max_workers must be positive int, got {mw!r}")
        out["max_workers"] = mw
    return out

def _infer_strategy(raw_f: dict[str, Any], ftype: str) -> str:
    if raw_f.get("strategy"):
        return str(raw_f["strategy"])
    if ftype == "table" or "columns" in raw_f:
        return "table"
    if "directions" in raw_f:
        return "kv"
    if raw_f.get("section") is True:
        return "local"
    if ftype == "clause":
        return "llm"
    if any(k in raw_f for k in ("anchors", "headings", "normalize", "normalize_preset", "match_first")):
        return "local"
    return "llm"

def _compile_field(raw_f: dict[str, Any], seen_names: set[str],
                   auto_invariants: list[tuple[Any, ...]]) -> dict[str, Any]:
    if not isinstance(raw_f, dict):
        raise SchemaError(f"field entry must be an object, got {type(raw_f).__name__}")
    bad_code = sorted(set(raw_f.keys()) & _FORBIDDEN_CODE_KEYS)
    if bad_code:
        raise SchemaError(f"declarative schemas forbid callable/code keys {bad_code}")
    name = raw_f.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SchemaError(f"field requires non-empty string 'name': {raw_f!r}")
    if name in seen_names:
        raise SchemaError(f"duplicate field name {name!r}")
    seen_names.add(name)

    ftype = raw_f.get("type", "string")
    if not isinstance(ftype, str) or ftype not in _VALID_TYPES:
        raise SchemaError(f"field {name!r}: unsupported type {ftype!r}")

    strategy = _infer_strategy(raw_f, ftype)
    spec: dict[str, Any] = {k: v for k, v in raw_f.items() if k not in _SCHEMA_ONLY_FIELD_KEYS}
    spec["strategy"] = strategy

    preset = raw_f.get("normalize_preset")
    if preset is not None:
        if preset not in NORMALIZE_PRESETS:
            raise SchemaError(f"field {name!r}: unknown normalize_preset {preset!r}")
        if "normalize" not in spec:
            spec["normalize"] = NORMALIZE_PRESETS[preset]

    if ftype == "enum":
        vals = raw_f.get("values")
        if not isinstance(vals, (list, tuple)) or not vals or not all(isinstance(v, str) and v.strip() for v in vals):
            raise SchemaError(f"field {name!r} (enum): requires non-empty list of strings 'values'")
        clean_vals = [v.strip() for v in vals]
        if strategy in ("local", "kv") and "normalize" not in spec:
            alts = "|".join(re.escape(v) for v in sorted(clean_vals, key=len, reverse=True))
            spec["normalize"] = rf"(?i)(?:^|[^A-Za-z0-9])({alts})(?:$|[^A-Za-z0-9])"
        auto_invariants.append(("in_set", name, tuple(clean_vals)))
    elif ftype in NORMALIZE_PRESETS and strategy in ("local", "kv") and "normalize" not in spec and not spec.get("section"):
        spec["normalize"] = NORMALIZE_PRESETS[ftype]

    if "hint" not in spec:
        spec["hint"] = name.replace("_", " ")

    for rk in _REGEX_FIELD_KEYS:
        if rk in spec and spec[rk] is not None:
            _check_regex_safe(spec[rk], f"{name}.{rk}")
    if "normalize_alt" in spec and spec["normalize_alt"] is not None:
        alts = spec["normalize_alt"]
        if not isinstance(alts, list):
            raise SchemaError(f"{name}.normalize_alt must be a list of regex strings")
        for idx, pat in enumerate(alts):
            _check_regex_safe(pat, f"{name}.normalize_alt[{idx}]")

    if "resolve" in spec:
        raise SchemaError(f"field {name!r}: 'resolve' is unsupported in declarative schemas")
    return spec

def _compile_invariants(raw_invs: Any, auto_invs: list[tuple[Any, ...]],
                        field_names: set[str]) -> tuple[tuple[Any, ...], ...]:
    if raw_invs is None:
        raw_list: list[Any] = []
    elif isinstance(raw_invs, (list, tuple)):
        raw_list = list(raw_invs)
    else:
        raise SchemaError(f"invariants must be a list, got {type(raw_invs).__name__}")

    out: list[tuple[Any, ...]] = []
    seen_json: set[str] = set()

    def _require_field(fn: Any, ctx: str) -> str:
        if not isinstance(fn, str) or fn not in field_names:
            raise SchemaError(f"invariant {ctx}: unknown field {fn!r}")
        return fn

    for raw in [*raw_list, *auto_invs]:
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            raise SchemaError(f"invalid invariant entry: {raw!r}")
        op = str(raw[0])
        if op == "custom":
            raise SchemaError("custom callable invariants are forbidden in declarative schemas")
        if op not in _ALLOWED_INV_OPS:
            raise SchemaError(f"unsupported invariant operator {op!r}")

        if op in _ORDER_INV_OPS:
            if len(raw) not in (3, 4):
                raise SchemaError(f"invariant {op!r} expects 3 or 4 items: {raw!r}")
            fa = _require_field(raw[1], op)
            fb = _require_field(raw[2], op)
            if len(raw) == 4 and raw[3] is not None:
                if isinstance(raw[3], bool) or not isinstance(raw[3], (int, float)) or raw[3] < 0:
                    raise SchemaError(f"invariant {op!r}: invalid tolerance {raw[3]!r}")
                norm_inv: tuple[Any, ...] = (op, fa, fb, float(raw[3]))
            else:
                norm_inv = (op, fa, fb)
        elif op == "sum_eq":
            if len(raw) not in (3, 4):
                raise SchemaError(f"invariant 'sum_eq' expects 3 or 4 items: {raw!r}")
            parts = raw[1]
            tot = _require_field(raw[2], "sum_eq.total")
            if (
                isinstance(parts, (list, tuple))
                and len(parts) == 3
                and str(parts[0]) == "table"
            ):
                tf = _require_field(parts[1], "sum_eq.table")
                ck = parts[2]
                if not isinstance(ck, str) or not ck.strip():
                    raise SchemaError(f"invariant 'sum_eq' table requires non-empty column key: {raw!r}")
                norm_parts: Any = ("table", tf, ck)
            elif isinstance(parts, (list, tuple)) and parts:
                norm_parts = tuple(_require_field(pf, "sum_eq.parts") for pf in parts)
            else:
                raise SchemaError(f"invariant 'sum_eq' invalid parts spec: {parts!r}")
            if len(raw) == 4 and raw[3] is not None:
                if isinstance(raw[3], bool) or not isinstance(raw[3], (int, float)) or raw[3] < 0:
                    raise SchemaError(f"invariant 'sum_eq': invalid tolerance {raw[3]!r}")
                norm_inv = (op, norm_parts, tot, float(raw[3]))
            else:
                norm_inv = (op, norm_parts, tot)
        elif op == "ratio_bound":
            if len(raw) != 5:
                raise SchemaError(f"invariant 'ratio_bound' expects 5 items: {raw!r}")
            nf = _require_field(raw[1], "ratio_bound.num")
            df = _require_field(raw[2], "ratio_bound.den")
            lo, hi = raw[3], raw[4]
            for b in (lo, hi):
                if b is not None and (isinstance(b, bool) or not isinstance(b, (int, float))):
                    raise SchemaError(f"invariant 'ratio_bound': invalid bound {b!r}")
            norm_inv = (op, nf, df, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
        elif op == "numeric_bound":
            if len(raw) != 4:
                raise SchemaError(f"invariant 'numeric_bound' expects 4 items: {raw!r}")
            fn = _require_field(raw[1], "numeric_bound")
            lo, hi = raw[2], raw[3]
            for b in (lo, hi):
                if b is not None and (isinstance(b, bool) or not isinstance(b, (int, float))):
                    raise SchemaError(f"invariant 'numeric_bound': invalid bound {b!r}")
            norm_inv = (op, fn, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
        else:  # in_set
            if len(raw) not in (3, 4):
                raise SchemaError(f"invariant 'in_set' expects 3 or 4 items: {raw!r}")
            fn = _require_field(raw[1], "in_set")
            allowed = raw[2]
            if not isinstance(allowed, (list, tuple)) or not allowed:
                raise SchemaError(f"invariant 'in_set' requires non-empty allowed values: {raw!r}")
            if len(raw) == 4:
                norm_inv = (op, fn, tuple(str(x) for x in allowed), bool(raw[3]))
            else:
                norm_inv = (op, fn, tuple(str(x) for x in allowed))

        key = json.dumps(norm_inv)
        if key not in seen_json:
            seen_json.add(key)
            out.append(norm_inv)
    return tuple(out)

def _compile_derived_fields(raw_derived: Any, seen_names: set[str]) -> tuple[dict[str, Any], ...]:
    """Validate declarative derived formula fields into normalized pure-data specs."""
    if raw_derived is None:
        return ()
    if not isinstance(raw_derived, list):
        raise SchemaError(f"derived_fields must be a list, got {type(raw_derived).__name__}")
    staged: list[dict[str, Any]] = []
    for entry in raw_derived:
        if not isinstance(entry, dict):
            raise SchemaError(f"derived field entry must be an object, got {type(entry).__name__}")
        bad_code = sorted(set(entry.keys()) & _FORBIDDEN_CODE_KEYS)
        if bad_code:
            raise SchemaError(f"declarative schemas forbid callable/code keys {bad_code}")
        unknown = sorted(set(entry.keys()) - _DERIVED_KEYS)
        if unknown:
            raise SchemaError(f"derived field has unknown keys {unknown}")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"derived field requires non-empty string 'name': {entry!r}")
        if name in seen_names:
            raise SchemaError(f"duplicate field name {name!r}")
        seen_names.add(name)
        dtype = entry.get("type", "number")
        if not isinstance(dtype, str) or dtype not in _DERIVED_TYPES:
            raise SchemaError(f"derived field {name!r}: unsupported type {dtype!r}")
        if "expr" not in entry:
            raise SchemaError(f"derived field {name!r} requires pure-data 'expr'")
        try:
            compiled_expr = _compile_algebra_expr(entry["expr"])
        except _AlgebraError as e:
            raise SchemaError(f"derived field {name!r}: bad expr: {e}") from e
        spec: dict[str, Any] = {"name": name, "type": dtype, "expr": compiled_expr}
        if entry.get("unit") is not None:
            if not isinstance(entry["unit"], str) or not entry["unit"].strip():
                raise SchemaError(f"derived field {name!r}: 'unit' must be a non-empty string")
            spec["unit"] = entry["unit"].strip()
        if entry.get("currency") is not None:
            if not isinstance(entry["currency"], str) or not entry["currency"].strip():
                raise SchemaError(f"derived field {name!r}: 'currency' must be a non-empty string")
            spec["currency"] = entry["currency"].strip().upper()
        if entry.get("scale") is not None:
            scale = entry["scale"]
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale != scale:
                raise SchemaError(f"derived field {name!r}: 'scale' must be numeric")
            spec["scale"] = float(scale)
        if entry.get("tolerance") is not None:
            tol = entry["tolerance"]
            if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
                raise SchemaError(f"derived field {name!r}: 'tolerance' must be non-negative")
            spec["tolerance"] = float(tol)
        if entry.get("description") is not None:
            if not isinstance(entry["description"], str):
                raise SchemaError(f"derived field {name!r}: 'description' must be a string")
            spec["description"] = entry["description"]
        staged.append(spec)
    for spec in staged:
        for leaf in _algebra_leaf_refs(spec["expr"]):
            ref = leaf.get("field", leaf.get("table"))
            if ref not in seen_names:
                raise SchemaError(f"derived field {spec['name']!r}: unknown leaf {ref!r}")
    try:
        ordered = _order_derived_specs(staged)
    except _AlgebraError as e:
        raise SchemaError(f"derived_fields: {e}") from e
    return tuple(ordered)

def compile_schema(raw: dict[str, Any]) -> CompiledSchema:
    """Validate and compile a pure-data SchemaSpec v1/v2 dict into a CompiledSchema."""
    if not isinstance(raw, dict):
        raise SchemaError(f"schema must be a JSON object/dict, got {type(raw).__name__}")
    unknown_top = sorted(set(raw.keys()) - _TOP_KEYS)
    if unknown_top:
        raise SchemaError(f"unknown top-level schema keys: {unknown_top}")

    ver = str(raw.get("schema_version", SCHEMA_VERSION))
    if ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise SchemaError(f"unsupported schema_version {ver!r}; expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}")

    domain_id = raw.get("domain_id")
    if not isinstance(domain_id, str) or not _DOMAIN_ID_RE.match(domain_id):
        raise SchemaError(f"invalid domain_id {domain_id!r}")

    desc = raw.get("description", "")
    if not isinstance(desc, str):
        raise SchemaError("description must be a string")

    policy = _validate_policy(raw.get("policy"))
    raw_fields = raw.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise SchemaError("schema requires a non-empty list 'fields'")

    seen_names: set[str] = set()
    auto_invs: list[tuple[Any, ...]] = []
    compiled_fields = [_compile_field(rf, seen_names, auto_invs) for rf in raw_fields]
    try:
        validate_fields(compiled_fields)
    except ValueError as e:
        raise SchemaError(str(e)) from e

    derived_fields = _compile_derived_fields(raw.get("derived_fields"), seen_names)
    invariants = _compile_invariants(raw.get("invariants"), auto_invs, seen_names)
    canonical_payload = {"schema_version": ver, "domain_id": domain_id, "policy": policy,
                         "fields": compiled_fields,
                         "derived_fields": [dict(d) for d in derived_fields],
                         "invariants": [list(inv) for inv in invariants]}
    sha = hashlib.sha256(json.dumps(canonical_payload, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()

    return CompiledSchema(schema_version=ver, domain_id=domain_id, description=desc,
                           fields=tuple(compiled_fields), invariants=invariants, policy=policy, schema_sha256=sha,
                           derived_fields=derived_fields)

def _from_json_schema_model(obj: Any) -> dict[str, Any]:
    """Adapt a Pydantic / JSON-Schema-like class or object into SchemaSpec v1/v2."""
    if callable(getattr(obj, "model_json_schema", None)):
        js = obj.model_json_schema()
    else:
        js = obj.schema()
    if not isinstance(js, dict) or not isinstance(js.get("properties"), dict):
        raise SchemaError("model schema must expose a JSON-schema dict with 'properties'")
    extra = js.get("x-qleric") if isinstance(js.get("x-qleric"), dict) else {}
    domain_id = str(extra.get("domain_id") or js.get("title") or "custom_model").replace(" ", "_")
    fields: list[dict[str, Any]] = []
    for prop_name, prop in js["properties"].items():
        if not isinstance(prop, dict):
            continue
        x_q = prop.get("x-qleric") if isinstance(prop.get("x-qleric"), dict) else {}
        f: dict[str, Any] = {"name": prop_name}
        if prop.get("description") or prop.get("title"):
            f["hint"] = str(prop.get("description") or prop.get("title"))
        if isinstance(prop.get("enum"), list) and prop["enum"]:
            f["type"] = "enum"
            f["values"] = [str(v) for v in prop["enum"]]
        elif prop.get("format") == "date":
            f["type"] = "date"
        elif prop.get("format") == "email":
            f["type"] = "email"
        elif prop.get("type") in ("number", "integer"):
            f["type"] = "number"
        elif prop.get("type") == "array":
            f["type"] = "table"
        f.update(x_q)
        fields.append(f)
    raw: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "domain_id": domain_id,
                           "description": str(js.get("description") or ""), "fields": fields}
    if "policy" in extra:
        raw["policy"] = extra["policy"]
    if "invariants" in extra:
        raw["invariants"] = extra["invariants"]
    if "derived_fields" in extra:
        raw["derived_fields"] = extra["derived_fields"]
    return raw

def load_schema(source: CompiledSchema | dict[str, Any] | str | Path | Any) -> CompiledSchema:
    """Load and compile a stateless schema from a dict, JSON/YAML string/path, or model."""
    if isinstance(source, CompiledSchema):
        return source
    if isinstance(source, dict):
        return compile_schema(source)
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
        path = Path(source)
        if not path.exists():
            raise SchemaError(f"schema file not found: {path}")
        txt = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml  # optional third-party loader; never required by core
            except ImportError as e:
                raise SchemaError("YAML schemas require optional PyYAML package") from e
            data = yaml.safe_load(txt)
        else:
            try:
                data = json.loads(txt)
            except json.JSONDecodeError as e:
                raise SchemaError(f"invalid JSON schema file {path}: {e}") from e
        return compile_schema(data)
    if isinstance(source, str):
        try:
            data = json.loads(source)
        except json.JSONDecodeError as e:
            raise SchemaError(f"invalid JSON schema string: {e}") from e
        return compile_schema(data)
    if callable(getattr(source, "model_json_schema", None)) or callable(getattr(source, "schema", None)):
        return compile_schema(_from_json_schema_model(source))
    raise SchemaError(f"unsupported schema source type {type(source).__name__}")

def _inv_uses_only_base(inv: tuple[Any, ...], base_names: set[str]) -> bool:
    op = str(inv[0])
    if op == "sum_eq":
        parts = inv[1]
        if isinstance(parts, (list, tuple)) and len(parts) == 3 and str(parts[0]) == "table":
            return parts[1] in base_names and inv[2] in base_names
        return all(p in base_names for p in parts) and inv[2] in base_names
    if op in ("numeric_bound", "in_set"):
        return inv[1] in base_names
    return inv[1] in base_names and inv[2] in base_names


def query_schema(doc: Document, schema: CompiledSchema | dict[str, Any] | str | Path | Any,
                 pdf_data: bytes | None = None, **overrides: Any) -> dict[str, Any]:
    """Execute extraction, derived formulas, invariant verification, and Decision Gates."""
    from .core import query

    compiled = load_schema(schema)
    kwargs = dict(compiled.policy)
    kwargs.update(overrides)
    base_fields = [dict(f) for f in compiled.fields]
    if not compiled.derived_fields:
        result = query(doc, base_fields, pdf_data, invariants=compiled.invariants, **kwargs)
    else:
        base_names = {f["name"] for f in base_fields}
        base_invs = tuple(inv for inv in compiled.invariants if _inv_uses_only_base(inv, base_names))
        result = query(doc, base_fields, pdf_data, invariants=base_invs, **kwargs)
        from .algebra import evaluate_derived_fields
        from .verify import verify_result
        fields_map = result.get("fields")
        if isinstance(fields_map, dict):
            for rec in fields_map.values():
                if isinstance(rec, dict):
                    rec.pop("invariant_violations", None)
            for dname, drec in evaluate_derived_fields(
                    list(compiled.derived_fields), fields_map).items():
                fields_map[dname] = drec
        # Preserve any repair_trace metadata produced during base extraction/healing.
        meta_pre = result.get("meta") if isinstance(result.get("meta"), dict) else {}
        heal_snap = {k: meta_pre[k] for k in ("repair_trace", "healed", "heal_crops_used", "heal_rounds_used")
                     if k in meta_pre}
        verify_result(result, doc, base_fields, invariants=compiled.invariants, reconcile=False)
        if heal_snap and isinstance(result.get("meta"), dict):
            result["meta"].update(heal_snap)
    meta = result.setdefault("meta", {})
    if isinstance(meta, dict):
        meta["schema"] = {
            "domain_id": compiled.domain_id,
            "schema_version": compiled.schema_version,
            "schema_sha256": compiled.schema_sha256,
            "invariants": [list(inv) for inv in compiled.invariants],
            "derived_fields": [d["name"] for d in compiled.derived_fields],
        }
    return result
