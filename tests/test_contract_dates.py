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


class TestSlice3ExpirationAndCap(unittest.TestCase):
    def test_parse_date_hyphen_and_day_first(self):
        from qleric.primitives.date import parse_date
        self.assertEqual(parse_date("3-14-18"), (2018, 3, 14))
        self.assertEqual(parse_date("19-1-06"), (2006, 1, 19))
        self.assertEqual(parse_date("31 December 2024"), (2024, 12, 31))
        self.assertEqual(parse_date("06 October 2000"), (2000, 10, 6))
        self.assertEqual(parse_date("1 April 2009"), (2009, 4, 1))
        self.assertEqual(parse_date("June 1,1999"), (1999, 6, 1))
        # US-first precedence on ambiguous slash/hyphen dates stays unchanged.
        self.assertEqual(parse_date("05/06/2026"), (2026, 5, 6))

    def test_stated_end_patterns(self):
        from qleric.primitives.period import stated_end
        self.assertEqual(
            stated_end("This Agreement shall commence on March 15, 2018 and will expire on March 14, 2020.",
                       "March 15, 2018")[0],
            "3/14/2020",
        )
        self.assertEqual(
            stated_end("TERM: November 01, 2014 to October 31, 2017.", "November 01, 2014")[0],
            "10/31/2017",
        )
        self.assertEqual(
            stated_end("The Term of the Agreement is hereby extended to January 20, 2012.", "August 4, 2010")[0],
            "1/20/2012",
        )
        self.assertEqual(
            stated_end("The initial term of this Agreement shall expire on 31 December 2024.", "December 8, 2009")[0],
            "12/31/2024",
        )

    def test_term_end_duration_and_anniversary_fixes(self):
        from qleric.primitives.period import term_end
        self.assertEqual(
            term_end("The initial term of this Agreement shall, unless sooner terminated, expire in five (5) years.",
                     "December 19, 2019")[0],
            "12/19/2024",
        )
        self.assertEqual(
            term_end("This Agreement shall commence on the Effective Date and continue thereafter for a period of two (2) years, unless extended.",
                     "January 22, 2007")[0],
            "1/22/2009",
        )
        self.assertEqual(
            term_end("This Agreement shall commence as of the Effective Date and shall continue in effect for one (I) year.",
                     "March 14, 2018")[0],
            "3/14/2019",
        )
        self.assertEqual(
            term_end("The term of this Agreement will begin on the Effective Date and will end on the second (2nd) anniversary of the Commencement Date.",
                     "September 23, 1997")[0],
            "9/23/1999",
        )
        self.assertEqual(
            term_end("This Agreement shall continue until the four-year anniversary of the Effective Date.",
                     "March 27, 2017")[0],
            "3/27/2021",
        )

    def test_indefinite_term_and_perpetual_veto(self):
        from qleric.primitives.period import indefinite_term
        from qleric.packs.contract import _PERPETUAL_VETO
        self.assertEqual(
            indefinite_term("This Agreement commences on May 1, 2020 and continues in effect until terminated.",
                            "May 1, 2020")[0],
            "perpetual",
        )
        self.assertEqual(
            indefinite_term("The term commences on the Effective Date and continues in perpetuity.")[0],
            "perpetual",
        )
        self.assertEqual(
            indefinite_term("This Agreement shall be valid for an indefinite period.")[0],
            "perpetual",
        )
        self.assertIsNone(
            indefinite_term("Licensor grants a perpetual license until December 31, 2025.", "May 1, 2020")
        )
        self.assertIsNone(_PERPETUAL_VETO.search("The term of this License Agreement is perpetual."))
        self.assertIsNotNone(_PERPETUAL_VETO.search("Licensor grants a perpetual license to the software."))

    def test_cap_fallback_delta_and_controls(self):
        from qleric.packs.contract import _cap_fallback
        self.assertEqual(
            _cap_fallback("Liability is increased from $5,000,000 to $9,000,000."),
            "Liability is increased from $5,000,000 to $9,000,000",
        )
        self.assertIsNone(_cap_fallback("Liability is increased by $5,000,000."))
        self.assertIsNone(_cap_fallback("Fee is increased from $50 to $90."))


if __name__ == "__main__":
    unittest.main()
