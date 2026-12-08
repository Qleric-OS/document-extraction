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
    "CompiledSchema",
    "SchemaError",
    "compile_schema",
    "load_schema",
    "query_schema",
    "build_corpus_graph",
    "expand_corpus_closure",
    "reconcile_tables",
    "reconcile_table_prose",
    "corpus_digest",
    "export_corpus_proof",
    "verify_corpus_proof",
    "select_visual_crops",
    "extract_visual_crops",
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
    if name in ("CompiledSchema", "SchemaError", "compile_schema", "load_schema", "query_schema"):
        from . import schema as _schema
        return getattr(_schema, name)
    if name in ("build_corpus_graph", "expand_corpus_closure"):
        from . import corpus as _corpus
        return getattr(_corpus, name)
    if name in ("reconcile_tables", "reconcile_table_prose"):
        from .tables import reconcile as _tr
        return getattr(_tr, name)
    if name in ("corpus_digest", "export_corpus_proof", "verify_corpus_proof"):
        from .verify import corpus_proof as _cp
        return getattr(_cp, name)
    if name in ("select_visual_crops", "extract_visual_crops"):
        from . import visual as _vis
        return getattr(_vis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
