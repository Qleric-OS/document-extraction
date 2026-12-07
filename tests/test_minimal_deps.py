"""v1.0 closing §13.3: minimal core runs with optionals hard-blocked ($0).

Spawns a subprocess with flask/docx/dotenv/onnxruntime/rapidocr/fastembed/
numpy/torch unimportable, then exercises the full keyless surface across
PDF/DOCX/HTML/TXT. Mirrors tests/test_ingest.py:test_import_closure.
"""
from __future__ import annotations

import subprocess
import sys
import unittest

CHILD = """
import sys

BLOCKED = {"flask", "docx", "dotenv", "onnxruntime", "rapidocr_onnxruntime",
           "fastembed", "numpy", "torch"}

import importlib.abc


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"minimal-core: blocked import {name!r}")
for _m in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
    del sys.modules[_m]
sys.meta_path.insert(0, _Block())

# Negative controls: the blocker itself must bite (flask is installed here;
# csv is stdlib and always importable, so it proves the mechanism anywhere).
try:
    import flask  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("blocker failed: flask imported")
BLOCKED.add("csv")
sys.modules.pop("csv", None)
try:
    import csv  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("blocker failed: csv imported")
finally:
    BLOCKED.discard("csv")

import io
import zipfile

import fitz  # core dep (pymupdf) — allowed

from qleric import costs, export_proof, parse, query, tables_to_json, to_ir, verify_proof
import qleric.cli  # dotenv guard must degrade cleanly
import qleric.mcp
from qleric.documents import Document, Page

FIELDS = [{"name": "probe", "strategy": "llm", "hint": "operative clause probe",
           "retrieve": ["clause"]}]

TEXT = "Section 1.1 Operative Clause.\\nThe operative clause binds both parties here."


def make_pdf() -> bytes:
    d = fitz.open()
    for i in range(2):
        p = d.new_page()
        p.insert_text((72, 72), f"Section {i + 1}.1 Operative Clause.\\nThe operative clause binds both parties here.")
    return d.tobytes()


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _p(t):
    return f'<w:p><w:r><w:t xml:space="preserve">{t}</w:t></w:r></w:p>'


def make_docx() -> bytes:
    body = _p("Section 1.1 Operative Clause.") + _p("The operative clause binds both parties here.")
    body += ("<w:tbl><w:tr><w:tc>" + _p("Item") + "</w:tc><w:tc>" + _p("Price") + "</w:tc></w:tr>"
             "<w:tr><w:tc>" + _p("Widget") + "</w:tc><w:tc>" + _p("$10") + "</w:tc></w:tr></w:tbl>")
    xml = (f'<?xml version="1.0"?><w:document xmlns:w="{W}" '
           'xmlns:xml="http://www.w3.org/XML/1998/namespace">'
           f"<w:body>{body}</w:body></w:document>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


HTML = b"<html><body><p>Section 1.1 Operative Clause.</p><p>The operative clause binds both parties here.</p></body></html>"

docs = {
    "pdf": parse(make_pdf(), "pdf"),
    "docx": parse(make_docx(), "docx"),
    "html": parse(HTML, "html"),
    "txt": Document(format="TXT", pages=[Page(number=1, text=TEXT)]),
}
for fmt, doc in docs.items():
    res = query(doc, [dict(f) for f in FIELDS], None, deep=False, coverage="full", reconcile=True)
    assert "probe" in res["fields"], fmt
    bundle = export_proof(res, doc)
    verdict = verify_proof(bundle, doc)
    assert verdict["ok"], (fmt, verdict["errors"][:2])
    ir = to_ir(doc)
    assert isinstance(ir, dict), fmt
    tables = tables_to_json(doc)
    assert isinstance(tables, list), fmt
    print(f"FORMAT_OK {fmt} tables={len(tables)}", flush=True)

assert costs.total()["cost_usd"] == 0.0, costs.total()
leaked = {m.split(".")[0] for m in sys.modules} & BLOCKED
assert not leaked, leaked
print("MINIMAL_SMOKE_OK cost=0 formats=pdf,docx,html,txt", flush=True)
"""


class TestMinimalCoreDeps(unittest.TestCase):
    def test_blocked_import_full_surface(self):
        p = subprocess.run(
            [sys.executable, "-"], input=CHILD, capture_output=True, text=True,
            cwd=".", timeout=240,
        )
        self.assertEqual(p.returncode, 0, p.stderr[-2000:] + "\n--- stdout ---\n" + p.stdout[-1000:])
        self.assertIn("MINIMAL_SMOKE_OK", p.stdout)


if __name__ == "__main__":
    unittest.main()
