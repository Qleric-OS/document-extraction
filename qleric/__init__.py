"""qleric: grounded document extraction. Keyless core, BYOK intelligence."""
from __future__ import annotations

__all__ = [
    "query",
    "parse",
    "annotate",
    "to_ir",
    "to_markdown",
    "stitch_tables",
    "table_to_json",
    "tables_to_json",
    "verify_result",
    "export_proof",
    "verify_proof",
]


def __getattr__(name: str):
    """Lazy re-exports: `import qleric.documents` must not drag core/LM/packs.

    Ingest stays importable on stdlib + fitz alone (portable); heavy tiers
    load only when their names are touched.
    """
    if name == "query":
        from .core import query
        return query
    if name == "parse":
        from .ingest.api import parse
        return parse
    if name == "annotate":
        from .highlight import annotate
        return annotate
    if name == "to_ir":
        from .ir import to_ir
        return to_ir
    if name == "to_markdown":
        from .ir import to_markdown
        return to_markdown
    if name == "stitch_tables":
        from .tables.stitch import stitch_tables
        return stitch_tables
    if name == "table_to_json":
        from .tables.hierarchy import table_to_json
        return table_to_json
    if name == "tables_to_json":
        from .tables.hierarchy import tables_to_json
        return tables_to_json
    if name == "verify_result":
        from .verify import verify_result
        return verify_result
    if name == "export_proof":
        from .verify import export_proof
        return export_proof
    if name == "verify_proof":
        from .verify import verify_proof
        return verify_proof
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
