"""Domain packs: narrow schemas on top of the grounded core.

Field spec — every key a pack field may declare:

| key | applies to | what it does |
|---|---|---|
| name | all | field id in output |
| strategy | all | local, table, pii, or llm |
| hint | llm/local | human description; also the default retrieval keywords |
| anchors | local | fuzzy-match phrases for span search |
| normalize | local | regex cleaning the span (capture group = value); None = whole span goes to clean (or is the value if no clean) |
| normalize_alt | local | ordered fallback regexes (longest-prefix-first grammars) |
| clean | local | post-processor fn(value)->value (e.g. jurisdiction canonicalization) |
| strip | local | trailing words to strip after normalize |
| reject | local | value-shape trap to skip (e.g. year ranges matching phone) |
| match_first | local | accept direct pattern hit without anchor (self-identifying: email/phone) |
| value_first | local | distinctive pattern admits the span; anchors rank (e.g. jurisdictions) |
| tie_break | local | `"doc_order"` (default) or `"anchor"` (rank `value_first` ties by anchor affinity) |
| anchor_exclude | local | stop-word stems ignored by anchor-rank/stated checks |
| compute | local/resolve | pack-supplied `ComputeHook` for single-doc and cross-doc derivations |
| exclude_fields | pii | sibling field names whose matches to skip (phone after ssn/card/iban) |
| qualify | section | regex string or callable `fn(span) -> bool` gating section acceptance |
| stop_fields | section | rival-heading pack (core always passes sibling sections) |
| reassemble | section | doc-wide member sweep for shuffled docs (default True) |
| columns | table | header synonyms (list) or canonical map {key: [synonyms]} for row-grounded items |
| series | table | True lets one canonical group span period-distinguished columns (2D statements) |
| footer_re | table | optional regex for domain-specific summary/footer row filtering |
| retrieve | llm | keywords for targeted context windows (default: hint words) |
| clean_context | llm/local | optional `fn(text) -> text` pre-cleaner applied during targeted retrieval |
| escalate | llm | run MODEL_BIG when small misses or ungrounds |
| headings | any | +50 score bonus when present in span (strongest signal) |
| couple | local | verb+value adjacency patterns; tight coupling boosts rank |
| demote | local | decoy-context patterns (incorporation/address); penalize span |
| resolve | local | {triggers, patterns}: backward anaphora ("laws thereof" → antecedent) |
Source enum in output: local, table, pii, llm-small, llm-big.
"""
from .contract import FIELDS as CONTRACT_FIELDS
from .financial import FIELDS as FINANCIAL_FIELDS
from .invoice import FIELDS as INVOICE_FIELDS
from .pii import FIELDS as PII_FIELDS
from .resume import FIELDS as RESUME_FIELDS

__all__ = ["CONTRACT_FIELDS", "FINANCIAL_FIELDS", "INVOICE_FIELDS", "PII_FIELDS", "RESUME_FIELDS"]
