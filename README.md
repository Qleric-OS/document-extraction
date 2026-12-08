# qleric

**Pull facts out of PDFs and Word docs, with proof.**

Every answer comes with the exact words it came from, the page, and where they sit on that page. If qleric can't point to it, it doesn't answer.

<img src="assets/figures/hero.svg" width="800" alt="Contract page with highlighted spans, each joined by a line to its JSON field with quote, page and position">

*Every value qleric returned, highlighted on the original page — each highlight wired to its field, quote, and position.*

## Why

The usual way to read documents with AI is to send the whole file to a big model and hope. That's slow and expensive, and a right answer looks exactly like a confident wrong one.

qleric works the other way round:

1. **Plain code goes first.** Dates, totals, invoice numbers, emails, phone numbers, table rows, governing-law clauses. It's free, instant, and works offline.
2. **A small model handles what's left**, like names, skills or who the seller is. It only sees the few paragraphs that matter, not the whole document.
3. **A big model comes in only for fields you've marked as hard**, and only if the small one failed.
4. **Every answer gets checked against the document**, whichever step produced it. If the quote isn't really there, the answer is thrown out.

The goal is to keep shrinking the share of work that needs a model, until reading the document costs close to nothing. What's left is a clean set of facts with sources attached, and bigger models can reason over that cheaply instead of re-reading 200 pages every time.

<img src="assets/figures/funnel.svg" width="800" alt="Funnel: document in, plain code, small model, then big model, with a full-width check against the page">

## What you get

- **Proof.** Every value comes with its quote, page number and position, ready to highlight or check.
- **Honest blanks.** If something isn't in the document, you get `null` with a reason, never a made-up answer.
- **Known cost.** Every response lists model calls, tokens and dollars spent. With no key the cost is $0, because no model gets called.
- **No key needed to start.** Everything plain code can do runs locally. Add your own key for any OpenAI-compatible provider (OpenAI, Claude, Gemini, or a local model through Ollama) when you want the rest.
- **Your documents stay with you.** With no key, nothing leaves your machine. With a key, the model gets the relevant passages, not the whole file.
- **Full reads with a receipt.** `coverage="full"` walks every readable page and records what it saw, page by page — or certifies an absence (`CERTIFIED_ABSENT`) instead of guessing.
- **Verdicts you can audit.** Every field gets a Decision Gate verdict (`VERIFIED`, `NEEDS_REVIEW`, `ABSTAIN_CERTIFIED`), exportable as a tamper-evident proof bundle.
- **Whole deal rooms, not just files.** `build_corpus_graph` + `resolve` carry operative values across base + amendments + exhibits, with cross-doc proof bundles (`export_corpus_proof` / `verify_corpus_proof`).
- **New domains without code.** A portable JSON `SchemaSpec` (fields + invariants + policy) compiles to the same engine via `load_schema` / `query_schema` — zero Python edits.
- **Pictures, honestly.** Opt-in `visual=True` sends only tight PDF crops (never whole pages) to a vision model and binds each answer to a re-verifiable `crop_sha256`.

## Install

```bash
pip install -e .                # core: PDF, DOCX, HTML, tables, keyless depth
pip install -e ".[ocr]"         # RapidOCR for scans, incl. English en_PP-OCRv4 weights (or system tesseract: no package needed)
pip install -e ".[dense]"       # ONNX reranker plugin
pip install -e ".[api]"         # the HTTP server below
pip install -e ".[cli]"         # .env auto-loading
```

Core is two packages (`pymupdf`, `rapidfuzz`). Everything else is an extra.

## Try it

```bash
qleric invoice.pdf --pack invoice                # JSON to stdout
qleric contract.pdf --pack contract --annotate   # also writes a highlighted PDF
```

What comes back (trimmed):

```json
{
  "fields": {
    "total_amount": {
      "value": "$1,240.00",
      "verbatim": "Total Due $1,240.00",
      "page_number": 1,
      "bbox": [[72.0, 148.6, 171.7, 163.7]],
      "grounded": true,
      "source": "local",
      "confidence": "high"
    },
    "seller": { "value": null, "grounded": false, "note": "keyless (deep=False): abstained without model call" }
  },
  "meta": { "grounding_rate": "5/8", "cost": { "calls": 0, "cost_usd": 0 } }
}
```

`source` tells you which step answered: `local`, `table`, `pii`, `llm-small` or `llm-big`.

**To use a model,** copy `example.env` to `.env` and set `API_KEY` (plus `MODEL` and `BASE_URL` if you're not on OpenAI). Set `MODEL_BIG` if you want the escalation step.

**Other ways to run it:**

```bash
pip install -e ".[api]"
python api.py      # HTTP: curl -F file=@invoice.pdf -F pack=invoice localhost:5000/analyze
docker build -t qleric . && docker run -p 5000:5000 qleric
```

```python
from qleric import parse, query
from qleric.packs import INVOICE_FIELDS

data = open("invoice.pdf", "rb").read()
result = query(parse(data, "pdf"), INVOICE_FIELDS, data)
```

> The HTTP server spends your model key on every request. If you expose it, set `API_TOKEN` and put it behind a proxy.

## Going further

**Read the whole file, not just the hits.** Targeted mode reads the best windows; full mode reads every page and proves it:

```python
from qleric import parse, query
from qleric.packs import CONTRACT_FIELDS

doc = parse(open("contract.pdf", "rb").read(), "pdf")
result = query(doc, CONTRACT_FIELDS, deep=False, coverage="full")
print(result["meta"]["coverage"]["coverage_ratio"])  # 1.0 when every page was read
print(result["fields"]["governing_law"].get("abstain_kind"))  # UNVERIFIED_KEYLESS without a key
```

Fields the full read never finds come back with a typed reason instead of
a guess: `CERTIFIED_ABSENT` once a deep read has seen every page
(`UNVERIFIED_KEYLESS` without a key, `UNVERIFIED_*` for pages it couldn't
inspect).

**Ship proof, not just values.** A proof bundle replays offline: digest, quotes, coverage and invariants all re-verified at $0:

```python
from qleric import export_proof, parse, query, verify_proof
from qleric.packs import INVOICE_FIELDS

doc = parse(open("invoice.pdf", "rb").read(), "pdf")
result = query(doc, INVOICE_FIELDS)
bundle = export_proof(result, doc)
print(verify_proof(bundle, doc)["ok"])  # True — everything replays
```

**Work with the document as data.** Sections, tables and key-values without re-parsing:

```python
from qleric import tables_to_json, to_ir, to_markdown

ir = to_ir(doc)               # sections, tables, key-values as data
print(to_markdown(doc)[:200])
print(tables_to_json(doc))    # every table as JSON, with cell positions
```

**Resolve across files.** Base agreement plus amendments resolves to one operative value per field, with the full supersession chain:

```python
from qleric import build_corpus_graph, export_corpus_proof, parse, verify_corpus_proof
from qleric.packs import CONTRACT_FIELDS
from qleric.resolve import resolve

items = [("base.pdf", parse(open("base.pdf", "rb").read(), "pdf"), "base"),
         ("amend.pdf", parse(open("amend.pdf", "rb").read(), "pdf"), "amend")]
cg = build_corpus_graph(items)
docs = [d for _, d, _ in items]
fields = {f["name"]: resolve(docs, f, doc_ids=["base.pdf", "amend.pdf"],
                             coverage="full", reconcile=True, corpus_graph=cg)
          for f in CONTRACT_FIELDS}
bundle = export_corpus_proof(items, fields, corpus_graph=cg)
print(verify_corpus_proof(bundle, items)["ok"])  # True — every quote replays
```

**Define a domain in JSON.** No Python needed — a schema file declares fields, invariants, and policy:

```bash
qleric extract lease.pdf --schema lease_schema.json --coverage full --proof out.proof.json
qleric resolve base.pdf amend.pdf --schema lease_schema.json --proof out.corpus.json
qleric verify-corpus out.corpus.json base.pdf amend.pdf   # exit 0 clean, 1 tampered
```

The same engine is served over MCP (`qleric mcp`: 11 tools for Claude Code / Cursor / LangGraph) and HTTP (`/analyze`, `/resolve`, `/verify-corpus`).

**More formats.** HTML and SEC EDGAR iXBRL parse natively; DOCX covers paragraphs, tables, merged cells and Track Changes revisions:

```python
parse(open("filing.html", "rb").read(), "html")
parse(open("contract.docx", "rb").read(), "docx")
```

**Scans.** Pages with no text layer go through OCR automatically: system Tesseract if present (zero extra packages), or the ONNX engine via `pip install -e ".[ocr]"` (`OCR_LANG` sets the language):

```python
doc = parse(open("scan.pdf", "rb").read(), "pdf", "eng")
```

## Packs

A pack is a list of fields for one kind of document. These come built in:

| pack | finds |
|---|---|
| `invoice` | number, dates, total, tax, seller, buyer, line items |
| `resume` | name, title, contact details, experience, education, skills |
| `pii` | every email, phone, SSN, card number and IBAN, with positions ready for redaction |
| `contract` | key dates, governing law, renewal, termination, liability caps and about a dozen other common clauses |

Financial statement tables are available from Python (`FINANCIAL_FIELDS`). That one is early.

Your own fields are plain dictionaries. Give each one a name, a strategy, and some hints:

```python
from qleric import parse, query

fields = [
    {"name": "po_number", "strategy": "local", "anchors": ["po number", "purchase order"]},
    {"name": "payment_terms", "strategy": "llm", "hint": "when and how payment is due"},
]
result = query(parse(open("invoice.pdf", "rb").read(), "pdf"), fields, deep=False)
print({k: v.get("value") for k, v in result["fields"].items()})
```

The full list of field options is in [`qleric/packs/__init__.py`](qleric/packs/__init__.py).

## Where it stands

On the built-in test set of 105 messy synthetic documents, **with no model at all**:

- 400 of 537 fields found by plain code, all of them correct, all of them with proof
- 0 answers that pointed to the wrong place in the document
- the other 137 (names, skills, sellers) come back as honest blanks until a model is allowed in

370 unit tests and a 20-suite $0 regression battery hold the line (`python3 evals/run_battery.py`).

Run it yourself with `python evals/eval.py samples/corpus/corpus.jsonl`. You can also check it against your own files: put PDFs in `samples/real/` and expected answers in `evals/real_truth_local.py`, then run `python -m evals.validate_real`. Git ignores both, so they stay on your machine.

<img src="assets/figures/results.svg" width="800" alt="Keyless results per field type: share of fields answered by plain code at zero cost">

## Status

v2.0 (Phases 1–8: keyless depth, long-doc coverage, cross-doc resolution, decision gates, single-doc proofs, stateless `SchemaSpec` domains, MCP v2 / CLI v2 / HTTP v2 agent surfaces, multi-doc corpus graphs + `resolve` + restated-table reconciliation + corpus proof bundles, surgical crop-to-VLM grounding, English ONNX OCR). The API may still evolve.

**Known gap:** when you ask for a field the document doesn't have, plain code can sometimes latch onto a similar-looking line instead of returning a blank. For example, a `po_number` request on an invoice with no PO came back with the invoice number. The quote is always real text from the page, but it can be the wrong text. Check results on new field types until this is fixed.

MIT licensed.
