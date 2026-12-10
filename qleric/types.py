"""Typed field-spec schemas, compute protocol, and fail-fast validator.

Stdlib only; owns zero domain vocabularies or pack imports.
"""
from __future__ import annotations

from typing import Any, Callable, Literal, Protocol, TypedDict, runtime_checkable


ConfidenceTier = Literal["high", "low", "none"]
MinConfidence = Literal["low", "high"]


@runtime_checkable
class ComputeHook(Protocol):
    """Domain-supplied derivation and multi-doc resolution protocol."""

    def compute_single(
        self,
        text: str,
        results: dict[str, dict],
        field: dict[str, Any],
        *,
        is_anchored: Callable[..., bool],
    ) -> tuple[str, str] | tuple[str, str, Literal["high", "low"]] | None: ...

    def sibling_fields(self) -> list[dict[str, Any]]: ...

    def is_metadata_span(self, verbatim: str) -> bool: ...

    def find_conflict(
        self, texts: list[str], roles: list[str | None]
    ) -> list[dict[str, Any]] | None: ...

    def compute_cross_doc(
        self,
        texts: list[str],
        starts: list[str | None],
        roles: list[str | None],
    ) -> tuple[str, list[dict[str, Any]]] | None: ...

    def is_echo(self, value: str | None, starts: list[str | None]) -> bool: ...

    def apply_delta(self, base_value: str, delta_span: str) -> str | None: ...


class _BaseSpec(TypedDict, total=False):
    name: str
    strategy: Literal["local", "table", "pii", "llm", "kv"]
    hint: str


class LocalSpanSpec(_BaseSpec, total=False):
    anchors: list[str]
    normalize: str | None
    normalize_alt: list[str]
    strip: list[str]
    clean: Callable[[str | None], str | None] | None
    match_first: bool
    value_first: bool
    share_value: bool
    reject: str
    reject_span: str
    headings: list[str]
    couple: list[str]
    demote: list[str]
    resolve: dict[str, Any]
    tie_break: Literal["doc_order", "anchor"]
    anchor_exclude: list[str]
    compute: ComputeHook
    retrieve: list[str]
    clean_context: Callable[[str], str]
    nullable: bool
    escalate_miss: bool
    context_budget: int


class SectionSpec(_BaseSpec, total=False):
    section: Literal[True]
    anchors: list[str]
    threshold: float
    member: str
    heading: str | None
    exclude: str | None
    qualify: str | Callable[[str], bool]
    reassemble: bool
    fallback: Callable[[str], str | None]
    compute: ComputeHook
    normalize: str | None
    normalize_alt: list[str]
    strip: list[str]
    clean: Callable[[str | None], str | None] | None
    retrieve: list[str]
    clean_context: Callable[[str], str]
    nullable: bool
    escalate_miss: bool
    context_budget: int


class TableSpec(_BaseSpec, total=False):
    columns: dict[str, list[str]] | list[str]
    label_columns: list[str]
    series: bool
    footer_re: str
    all_columns: bool


class PiiSpec(_BaseSpec, total=False):
    pattern: str
    exclude_fields: list[str]


class LlmSpec(_BaseSpec, total=False):
    retrieve: list[str]
    clean_context: Callable[[str], str]
    normalize: str | None
    normalize_alt: list[str]
    strip: list[str]
    clean: Callable[[str | None], str | None] | None
    escalate: bool | Literal["miss", "uncertain"]
    escalate_min_score: float
    radius: int
    overlap: bool
    nopick: bool
    prefer_figures: bool
    substance_key: str
    picks: int
    multi: bool
    spans: int
    nullable: bool
    context_budget: int


class KvSpec(_BaseSpec, total=False):
    anchors: list[str]
    directions: list[Literal["inline", "right", "below"]]
    max_dx: float
    max_dy: float
    y_tol: float
    x_tol: float
    multiline: bool
    max_lines: int
    pages: list[int]
    reject: str
    normalize: str | None
    normalize_alt: list[str]
    strip: list[str]
    clean: Callable[[str | None], str | None] | None
    retrieve: list[str]
    clean_context: Callable[[str], str]
    nullable: bool
    escalate_miss: bool
    context_budget: int


FieldSpec = LocalSpanSpec | SectionSpec | TableSpec | PiiSpec | LlmSpec | KvSpec

COMMON_KEYS = frozenset({"name", "strategy", "hint"})
STRUCK_KEYS = frozenset({"include_struck", "include_struck_text", "allow_struck",
                         "historical_redlines", "historical", "redline_history", "struck"})
RETRIEVE_BASE = frozenset({"retrieve", "clean_context"})
NORM_KEYS = frozenset({"normalize", "normalize_alt", "strip", "clean"})
LOCAL_SPAN_KEYS = COMMON_KEYS | STRUCK_KEYS | RETRIEVE_BASE | NORM_KEYS | frozenset({
    "anchors", "match_first", "value_first", "share_value",
    "reject", "reject_span", "headings", "couple", "demote",
    "resolve", "tie_break", "anchor_exclude", "compute",
    "nullable", "escalate_miss", "context_budget",
})
SECTION_KEYS = COMMON_KEYS | STRUCK_KEYS | RETRIEVE_BASE | NORM_KEYS | frozenset({
    "section", "anchors", "threshold", "member", "heading",
    "exclude", "qualify", "reassemble", "fallback", "compute",
})
TABLE_KEYS = COMMON_KEYS | STRUCK_KEYS | frozenset({"columns", "label_columns", "series", "footer_re", "all_columns"})
PII_KEYS = COMMON_KEYS | STRUCK_KEYS | frozenset({"pattern", "exclude_fields"})
LLM_KEYS = COMMON_KEYS | STRUCK_KEYS | RETRIEVE_BASE | NORM_KEYS | frozenset({
    "escalate", "escalate_min_score", "radius", "overlap", "nopick", "prefer_figures",
    "substance_key", "picks", "multi", "spans", "nullable",
    "context_budget",
})
KV_KEYS = COMMON_KEYS | STRUCK_KEYS | RETRIEVE_BASE | NORM_KEYS | frozenset({
    "anchors", "directions", "max_dx", "max_dy", "y_tol", "x_tol",
    "multiline", "max_lines", "pages", "reject",
    "nullable", "escalate_miss", "context_budget",
})

VALID_STRATEGIES = frozenset({"local", "table", "pii", "llm", "kv"})
VALID_TIE_BREAKS = frozenset({"doc_order", "anchor"})
VALID_KV_DIRECTIONS = frozenset({"inline", "right", "below"})


def _allowed_keys(field: dict[str, Any], strategy: str) -> frozenset[str]:
    if strategy == "local":
        return SECTION_KEYS if field.get("section") else LOCAL_SPAN_KEYS
    if strategy == "table":
        return TABLE_KEYS
    if strategy == "pii":
        return PII_KEYS
    if strategy == "kv":
        return KV_KEYS
    return LLM_KEYS


def validate_field(field: dict[str, Any]) -> None:
    """Validate one field dict against its strategy schema; fail fast on unknown keys."""
    if not isinstance(field, dict):
        raise ValueError(f"field spec must be a dict, got {type(field).__name__}")
    name = field.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"field spec requires non-empty string 'name': {field!r}")
    strategy = field.get("strategy", "llm")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"field {name!r}: invalid strategy {strategy!r}")
    allowed = _allowed_keys(field, strategy)
    unknown = sorted(set(field.keys()) - allowed)
    if unknown:
        kind = "local+section" if (strategy == "local" and field.get("section")) else strategy
        raise ValueError(f"field {name!r} ({kind}): unknown keys {unknown}")
    if "tie_break" in field and field["tie_break"] not in VALID_TIE_BREAKS:
        raise ValueError(f"field {name!r}: invalid tie_break {field['tie_break']!r}")
    if "compute" in field and field["compute"] is not None:
        comp = field["compute"]
        if not (hasattr(comp, "compute_single") or hasattr(comp, "apply_delta")):
            raise ValueError(f"field {name!r}: compute hook must implement compute_single() or apply_delta()")
    if strategy == "kv" and "directions" in field:
        dirs = field["directions"]
        if not isinstance(dirs, (list, tuple)) or any(d not in VALID_KV_DIRECTIONS for d in dirs):
            raise ValueError(f"field {name!r}: invalid directions {dirs!r}")
    if "escalate" in field:
        esc = field["escalate"]
        if not (isinstance(esc, bool) or esc in ("miss", "uncertain")):
            raise ValueError(f"field {name!r}: invalid escalate {esc!r}")
    if "escalate_min_score" in field:
        ems = field["escalate_min_score"]
        if isinstance(ems, bool) or not isinstance(ems, (int, float)) or ems < 0:
            raise ValueError(f"field {name!r}: invalid escalate_min_score {ems!r}")
    if "escalate_miss" in field and not isinstance(field["escalate_miss"], bool):
        raise ValueError(f"field {name!r}: invalid escalate_miss {field['escalate_miss']!r}")
    if "context_budget" in field:
        cb = field["context_budget"]
        if not isinstance(cb, int) or isinstance(cb, bool) or cb <= 0:
            raise ValueError(f"field {name!r}: invalid context_budget {cb!r}")


def validate_fields(fields: list[dict[str, Any]]) -> None:
    """Validate a sequence of field specs."""
    for field in fields:
        validate_field(field)
