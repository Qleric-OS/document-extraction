"""Contract date patterns: ISO + unambiguous-DDMM + EU-dotted-4digit coverage.

Pins the three date fields' normalize regexes (pack data, not mechanism):
- new shapes match (ISO YYYY-MM-DD, EU DD/MM with day > 12, dotted 4-digit year)
- old shapes still match (US month-first, month-word, ordinal-day, perpetual)
- ambiguous stays month-first: 05/06/2026 reads as US (no EU hijack)
- true non-shapes never match (IPs, prose)
- field reject still kills dotted triples (version numbers AND dotted-2digit
  EU like 13.07.05: zero such answers in CUAD, deliberately left out)

Run: python -m unittest tests.test_contract_dates -v
Keyless, no CUAD, no LLM.
"""
from __future__ import annotations

import re
import unittest

from qleric.normalize import normalize
from qleric.packs import CONTRACT_FIELDS

FIELDS = {f["name"]: f for f in CONTRACT_FIELDS}
DATE_FIELDS = ("agreement_date", "effective_date", "expiration_date")


def pat(name: str) -> str:
    return FIELDS[name]["normalize"]


class TestContractDateFormats(unittest.TestCase):
    def test_iso_matches_all_three(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertEqual(normalize(pat(name), "dated 2026-03-15 here"), "2026-03-15")
                self.assertEqual(normalize(pat(name), "dated 2026-3-5 here"), "2026-3-5")
                self.assertEqual(normalize(pat(name), "dated 1999-12-31 here"), "1999-12-31")

    def test_iso_rejects_bad_month(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertIsNone(re.search(pat(name), "dated 2026-13-01 here"))
                self.assertIsNone(re.search(pat(name), "dated 2026-00-10 here"))

    def test_eu_unambiguous_matches_all_three(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertEqual(normalize(pat(name), "dated 20/12/2018 here"), "20/12/2018")
                self.assertEqual(normalize(pat(name), "dated 13/07/05 here"), "13/07/05")
                self.assertEqual(normalize(pat(name), "dated 19-1-06 here"), "19-1-06")
                self.assertEqual(normalize(pat(name), "dated 20.12.2018 here"), "20.12.2018")

    def test_eu_day_bounds(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertIsNone(re.search(pat(name), "dated 32/01/2020 here"))
                self.assertIsNone(re.search(pat(name), "dated 00/01/2020 here"))

    def test_us_shapes_unchanged(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertEqual(normalize(pat(name), "dated 03/15/2026 here"), "03/15/2026")
                self.assertEqual(normalize(pat(name), "dated 3/5/26 here"), "3/5/26")
                self.assertEqual(normalize(pat(name), "dated March 3, 2026 here"), "March 3, 2026")

    def test_ambiguous_stays_month_first(self):
        # 05/06/2026 could be May 6 or June 5; US reading wins, no EU hijack.
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertEqual(normalize(pat(name), "dated 05/06/2026 here"), "05/06/2026")

    def test_nonshapes_never_match(self):
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                self.assertIsNone(re.search(pat(name), "server 192.168.1.1 up"))
                self.assertIsNone(re.search(pat(name), "no date here"))

    def test_field_reject_kills_dotted_triples(self):
        # Versions (2.1.13) and dotted-2digit EU (13.07.05) match at pattern
        # level via old/new branches but die here; dotted-4digit EU survives.
        for name in DATE_FIELDS:
            with self.subTest(field=name):
                rej = FIELDS[name].get("reject")
                self.assertIsNotNone(rej, f"{name} must keep its dotted-triple reject")
                self.assertIsNotNone(re.match(rej, "2.1.13"))
                self.assertIsNotNone(re.match(rej, "13.07.05"))
                self.assertIsNone(re.match(rej, "20.12.2018"))

    def test_neighbor_branches_survive(self):
        self.assertEqual(
            normalize(pat("agreement_date"), "the 3rd day of March, 2026"), "3rd day of March, 2026")
        self.assertEqual(
            normalize(pat("expiration_date"), "this agreement is perpetual"), "perpetual")


if __name__ == "__main__":
    unittest.main()
