"""Performance regression tests: retrieval throughput, _label & fuzzy parity, ruled-grid filter."""
from __future__ import annotations

import math
import re
import time
import unittest
from collections import Counter
from types import SimpleNamespace

from qleric.documents import Document, Page
from qleric.grounding import _NUM_TOK, _neg_set, fuzzy_text_exists, normalize_text_for_matching
from qleric.ingest.pdf import _has_ruled_grid
from qleric.retrieval import _targeted_context
from qleric.span.scoring import _label, score


def _ref_label(span: str) -> str:
    s = re.sub(r"\s*(?:EUR|USD|GBP)\s*$", "", span, flags=re.IGNORECASE)
    s = re.sub(r"\s*[$€£]?\s*[0-9][0-9,./\-]*\s*$", "", s)
    s = re.sub(r"\s*[:#]\s*[A-Za-z0-9\-/]*$", "", s)
    return s if re.search(r"[a-zA-Z]", s or "") else span


def _ref_fuzzy(needle: str, haystack: str, threshold: float = 0.85) -> bool:
    nn = normalize_text_for_matching(needle)
    nh = normalize_text_for_matching(haystack)
    if nn in nh:
        n_words = nn.split()
    else:
        n_words = nn.split()
    if len(n_words) < 3:
        return False
    h_words = nh.split()
    n_set = set(n_words)
    n_nums = Counter(_NUM_TOK.findall(nn))
    n_negs = _neg_set(n_words)
    max_span = math.ceil(len(n_words) * 1.35) + 2
    for i, w in enumerate(h_words):
        if w not in n_set:
            continue
        window = h_words[i:i + max_span]
        last_hit = max(j for j, tok in enumerate(window) if tok in n_set)
        tight = window[:last_hit + 1]
        if len(n_set & set(tight)) / len(n_set) < threshold:
            continue
        if n_nums:
            t_nums = Counter(_NUM_TOK.findall(" ".join(tight)))
            if not all(t_nums[num] >= cnt for num, cnt in n_nums.items()):
                continue
        if _neg_set(tight) != n_negs:
            continue
        return True
    return False


class TestLeg4PerfAndParity(unittest.TestCase):
    def test_synthetic_100pp_10_field_retrieval_fast_and_non_starved(self):
        filler = (
            "General commercial terms apply to every schedule and deliverable described herein. "
            "No covenant shall waive written authorization under standard operating rules. "
        ) * 18
        pages = []
        for i in range(1, 101):
            extra = ""
            if i == 12:
                extra = " Maximum aggregate liability cap shall not exceed $5,000,000 USD under this schedule."
            elif i == 24:
                extra = " Either party may terminate for convenience upon thirty days written notice."
            elif i == 47:
                extra = " Successive renewal term extends automatically for one year unless notice is delivered."
            elif i == 73:
                extra = " Vendor exclusivity prohibits third party distribution throughout the territory."
            elif i == 88:
                extra = " Insurance coverage of $2,000,000 per occurrence shall remain active throughout."
            pages.append(Page(number=i, text=f"Page header {i}\n{filler}{extra}"))
        doc = Document(format="TXT", pages=pages)
        fields = [
            {"name": f"topic_{idx}", "retrieve": [kw1, kw2, f"marker{idx}"]}
            for idx, (kw1, kw2) in enumerate([
                ("liability", "exceed"),
                ("terminate", "convenience"),
                ("renewal", "successive"),
                ("exclusivity", "prohibits"),
                ("insurance", "occurrence"),
                ("covenant", "authorization"),
                ("deliverable", "schedule"),
                ("written", "notice"),
                ("aggregate", "maximum"),
                ("territory", "distribution"),
            ])
        ]
        t0 = time.perf_counter()
        ctx, stats = _targeted_context(
            doc, fields, scorer=score, radius=300, snap=True, budget=12000, fair=True,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertIn("$5,000,000", ctx)
        self.assertIn("terminate for convenience", ctx)
        self.assertIn("Insurance coverage", ctx)
        starved = sum(
            1 for f in fields
            if stats["fields"][f["name"]]["sent"] == 0
            and not stats["fields"][f["name"]]["covered"]
        )
        self.assertEqual(starved, 0)

    def test_label_parity_across_edge_cases(self):
        samples = [
            "Invoice Total $1,234.56 USD",
            "Amount due 500 EUR",
            "Ref no: ABC-123/9",
            "Bill date 01/02/2025",
            "Long prose line with 12345 numbers in the middle and trailing words",
            "12345",
            "USD",
            "Tag # 99-X",
            "Balance: 0.00",
            "Plain Label Without Tail",
            "Trailing spaces 42   ",
        ]
        for s in samples:
            with self.subTest(span=s):
                self.assertEqual(_label(s), _ref_label(s))

    def test_fuzzy_sliding_window_parity_and_speed(self):
        filler = " ".join(["alpha", "bravo", "charlie", "delta", "echo"] * 1000)
        haystacks = [
            f"{filler} Buyer shall pay $500 on closing without delay. {filler}",
            f"{filler} Buyer shall not pay $500 on closing without delay. {filler}",
            f"{filler} Buyer shall pay $600 on closing without delay. {filler}",
            f"{filler} Buyer " + ("gap " * 20) + "shall pay $500 on closing.",
            f"alpha {' bravo '.join(['filler'] * 400)} closing",
        ]
        needles = [
            "Buyer shall pay $500 on closing",
            "Buyer shall not pay $500 on closing",
            "alpha closing extra words",
        ]
        t0 = time.perf_counter()
        for h in haystacks:
            for n in needles:
                got = fuzzy_text_exists(n, h)
                exp = _ref_fuzzy(n, h)
                self.assertEqual(got, exp, f"Mismatch for needle={n!r}")
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.25)

    def test_has_ruled_grid_filters_underlines_only(self):
        underline_only = [
            {"items": [("l", SimpleNamespace(x=10, y=100), SimpleNamespace(x=500, y=100))]}
            for _ in range(10)
        ]
        self.assertFalse(_has_ruled_grid(underline_only))

        box_rect = [
            {"items": [("re", SimpleNamespace(width=120.0, height=24.0))]},
        ]
        self.assertTrue(_has_ruled_grid(box_rect))

        grid_lines = [
            {"items": [
                ("l", SimpleNamespace(x=10, y=100), SimpleNamespace(x=500, y=100)),
                ("l", SimpleNamespace(x=10, y=200), SimpleNamespace(x=500, y=200)),
                ("l", SimpleNamespace(x=10, y=100), SimpleNamespace(x=10, y=200)),
                ("l", SimpleNamespace(x=250, y=100), SimpleNamespace(x=250, y=200)),
            ]}
        ]
        self.assertTrue(_has_ruled_grid(grid_lines))

        quad_shape = [{"items": [("qu", object())]}]
        self.assertTrue(_has_ruled_grid(quad_shape))

        off_page_wrapper = [
            {"items": [
                ("l", SimpleNamespace(x=45, y=-2024), SimpleNamespace(x=45, y=18175)),
                ("l", SimpleNamespace(x=550, y=-2024), SimpleNamespace(x=550, y=18175)),
                ("l", SimpleNamespace(x=50, y=140), SimpleNamespace(x=500, y=140)),
                ("l", SimpleNamespace(x=50, y=280), SimpleNamespace(x=500, y=280)),
            ]}
        ]
        page_rect = SimpleNamespace(x0=0.0, y0=0.0, x1=595.0, y1=842.0, width=595.0, height=842.0)
        self.assertFalse(_has_ruled_grid(off_page_wrapper, page_rect))

    def test_clustered_keyword_tiling_matches_greedy_regex(self):
        # Multiple keys within radius r must produce the exact same tiled windows
        # as the unfactored .{0,r}(?:keys).{0,r} regex.
        text = (
            "Preamble words here. "
            + "alpha one two three "
            + ("filler " * 18)
            + "beta four five six "
            + ("more words " * 80)
            + "beta trailing clause."
        )
        doc = Document(format="TXT", pages=[Page(number=1, text=text)])
        field = {"name": "cl", "retrieve": ["alpha", "beta"]}
        r = 120
        pat = re.compile(r".{0," + str(r) + r"}(?:alpha|beta).{0," + str(r) + r"}", re.I | re.S)
        expected = ["[Page 1] " + " ".join(m.group(0).split()) for m in pat.finditer(text)]
        ctx, _ = _targeted_context(doc, [field], radius=r, snap=False, budget=10000)
        got = ctx.split("\n\n---\n\n")
        self.assertEqual(sorted(got), sorted(expected))


if __name__ == "__main__":
    unittest.main()
