"""Span circuit: scoring, selection, closure. No CUAD, no key, no LLM.

Run: python -m unittest tests.test_span -v
Fixture rule: each pin documents a real mechanism (see docstrings), never an
invented output. Ordering assertions over absolutes: fuzzy scores drift with
the rapidfuzz version; the relationships are the contract.
"""
from __future__ import annotations

import subprocess
import sys
import unittest

from qleric.span import SPAN_DEFAULTS, _score_span, find_span, score

class TestScoring(unittest.TestCase):
    def test_exact_hit_scores_100(self):
        self.assertEqual(score("Texas", ["Texas"]), 100.0)

    def test_no_match_scores_zero(self):
        self.assertEqual(score("zzz qqq", ["Texas"]), 0.0)

    def test_substring_luck_loses_to_true_match(self):
        # Documented in local.score: "bill no vs Bill date loses to Ref vs ref no".
        # Margin is thin by construction (fuzzy ratios, no partial credit).
        luck = score("Bill no 123", ["Bill date"])
        true = score("Bill date January 5 2020", ["Bill date"])
        self.assertLess(luck, true)

    def test_value_first_admits_shape(self):
        f = {"name": "x", "anchors": ["Texas"],
             "normalize": r"(laws of ([A-Z][a-z]+))", "value_first": True}
        s, mechs = _score_span("governed by the laws of Texas", f)
        self.assertIn("value_first", mechs)
        self.assertGreaterEqual(s, SPAN_DEFAULTS["value_first_floor"]
                                + SPAN_DEFAULTS["value_first_bonus"])

    def test_couple_beats_plain(self):
        base = {"name": "y", "anchors": ["liability"], "normalize": r"(\$[0-9,]+)"}
        coupled = dict(base, couple=[r"not.{0,20}exceed"])
        s_plain, _ = _score_span("shall pay $5,000 on Friday", base)
        s_coupled, mechs = _score_span("shall not exceed $5,000 in total", coupled)
        self.assertIn("couple", mechs)
        self.assertGreater(s_coupled, s_plain)

    def test_couple_checks_all_patterns_not_just_first(self):
        # Regression: a dedented `break` turned "first match wins" into
        # "first pattern only", silently dropping later-pattern bonuses
        # (caught by the law blind dropping 94 -> 91).
        f = {"name": "x", "anchors": ["totals"],
             "normalize": r"(\$[0-9,]+)",
             "couple": [r"zzz-no-such-word", r"shall.{0,20}exceed"]}
        s, mechs = _score_span("the totals shall not exceed $5,000", f)
        self.assertIn("couple", mechs)

    def test_demote_penalizes_decoy(self):
        base = {"name": "y", "anchors": ["Delaware"], "normalize": r"([A-Z][a-z]+)"}
        decoy = dict(base, demote=[r"incorporat"])
        s_plain, _ = _score_span("resident of Delaware since 2020", base)
        s_decoy, mechs = _score_span("incorporated under the laws of Delaware", decoy)
        self.assertIn("demote", mechs)
        self.assertLess(s_decoy, s_plain)

    def test_thresholds_come_from_span_defaults(self):
        self.assertEqual(SPAN_DEFAULTS["span_threshold"], 55.0)
        self.assertEqual(SPAN_DEFAULTS["anchor_similarity"], 30.0)


class TestSelection(unittest.TestCase):
    def test_anchored_beats_bare(self):
        text = "Call 555-1234 now. Bill to Acme, remit to PO Box 9."
        got = find_span(text, ["Bill", "Acme"], r"(\d{3}-\d{4})")
        self.assertIn("Bill to Acme", got or "")

    def test_bare_fallback_when_unanchored(self):
        got = find_span("Call 555-1234 now.", ["zzz"], r"(\d{3}-\d{4})")
        self.assertEqual(got, "Call 555-1234 now.")

    def test_reject_filters_traps(self):
        # Candidates are lines (short input: no clause split), so a reject
        # kills the whole line — trap and phone live on their own lines.
        text = "Year 2020-2021 report.\nCall 555-1234 now."
        got = find_span(text, ["report", "Call"], r"(\d{3}-\d{4})",
                        reject=r"(?i)\byear\b")
        self.assertEqual(got, "Call 555-1234 now.")

    def test_no_match_is_none(self):
        self.assertIsNone(find_span("Nothing numeric here.", ["zzz"], r"(\d{3}-\d{4})"))


class TestContract(unittest.TestCase):
    def test_single_source(self):
        import qleric.local as L
        import qleric.span.selection as sel
        import qleric.span.scoring as sco
        self.assertIs(L.score, sco.score)
        self.assertIs(L.find_span, sel.find_span)

    def test_tune_is_derived_not_copied(self):
        # S4 step 0: TUNE merges SPAN_DEFAULTS by import. Drift unrepresentable.
        import qleric.local as L
        from qleric.span import SPAN_DEFAULTS
        for k, v in SPAN_DEFAULTS.items():
            self.assertEqual(L.TUNE[k], v)
        for k in ["match_first_score", "stop_threshold", "long_line", "min_window"]:
            self.assertIn(k, L.TUNE)
            self.assertNotIn(k, SPAN_DEFAULTS)

    def test_import_closure(self):
        code = ("import sys; import qleric.span; "
                "banned = [m for m in sys.modules if m.split('.')[0:2] == ['qleric', 'x'] or m in "
                "('qleric.core', 'qleric.local', 'qleric.packs', 'qleric.lm', 'qleric.documents', "
                "'qleric.highlight', 'qleric.costs', 'qleric.mcp', 'flask', 'fitz', 'docx') "
                "or m.startswith('qleric.packs.')]; print(','.join(sorted(banned)))")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=".", timeout=60)
        self.assertEqual(p.stdout.strip(), "", p.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
