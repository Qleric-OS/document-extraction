"""Query deep contract: deep=False never calls the model, key or no key.

Run: python -m unittest tests.test_query -v
Hermetic: synthetic doc, monkeypatched chat, no network, no key needed.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from qleric import query
from qleric.ingest.types import Document, Page


def doc_with(*lines: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text="\n".join(lines))])


FIELD = {"name": "seller", "strategy": "llm", "hint": "selling company",
         "retrieve": ["sold by", "vendor"]}


def run(deep):
    doc = doc_with("Acme Corp", "sold by Acme Corp", "Invoice 123")
    with mock.patch("qleric.core.chat") as chat:
        res = query(doc, [dict(FIELD)], None, deep=deep)
    return res, chat


class TestDeepContract(unittest.TestCase):
    def test_deep_false_ignores_ambient_key(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-not-real"}):
            res, chat = run(False)
        chat.assert_not_called()
        r = res["fields"]["seller"]
        self.assertIsNone(r["value"])
    def test_deep_false_matches_nokey(self):
        # Key presence must not change keyless output: run with a fake key
        # and without, compare full field dicts.
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-not-real"}):
            keyed, chat_keyed = run(False)
        saved = {k: os.environ.pop(k, None) for k in ("OPENAI_API_KEY", "API_KEY", "ANTHROPIC_API_KEY")}
        try:
            nokey, chat_nokey = run(False)
        finally:
            os.environ.update({k: v for k, v in saved.items() if v is not None})
        self.assertEqual(chat_keyed.call_count, 0)
        self.assertEqual(chat_nokey.call_count, 0)
        self.assertEqual(keyed["fields"], nokey["fields"])


if __name__ == "__main__":
    unittest.main()
