"""Unit tests for Leg 7: section-addressed patches, opt-in delta arithmetic, and L4 contradiction detection."""
from __future__ import annotations

import unittest

from qleric import grounding
from qleric.documents import Document, Page
from qleric.packs import CONTRACT_FIELDS
from qleric.primitives.delta import NumericDeltaHook
from qleric.resolve import detect_contradictions, resolve
from qleric.types import validate_fields


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


CAP_FIELD = next(f for f in CONTRACT_FIELDS if f["name"] == "cap_on_liability")
LAW_FIELD = next(f for f in CONTRACT_FIELDS if f["name"] == "governing_law")
EXP_FIELD = next(f for f in CONTRACT_FIELDS if f["name"] == "expiration_date")

RATE_FIELD = {
    "name": "rate_limit",
    "strategy": "local",
    "anchors": ["rate limit", "requests per minute", "quota"],
    "normalize": r"(\d[\d,]*\s*requests?\s*per\s*(?:minute|hour|day))",
    "value_first": True,
    "share_value": True,
}

DELTA_CAP_FIELD = {
    "name": "liability_cap",
    "strategy": "local",
    "anchors": ["aggregate liability", "limitation of liability", "shall not exceed", "liability cap", "maximum aggregate"],
    "normalize": r"(\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|thousand))?)",
    "reject_span": r"(?i)\b(?:support\s+fee|annual\s+fee|service\s+fee)\b",
    "value_first": True,
    "share_value": True,
    "compute": NumericDeltaHook(subject_re=r"(?:liab\w*|cap)"),
}

def _clause_fallback(text: str) -> str | None:
    for ln in text.splitlines():
        if "confidential information" in ln.lower():
            return ln.strip()
    return None


NONCOMP_FIELD = {
    "name": "confidentiality_rule",
    "strategy": "local",
    "section": True,
    "anchors": ["confidentiality", "confidential information", "disclosure"],
    "member": r"(?i)\b(?:disclose|share|retain|marked|confidential)\b",
    "fallback": _clause_fallback,
    "reassemble": True,
}


class TestResolveLeg7(unittest.TestCase):
    def test_section_delete_replace_void_and_sibling_noop(self):
        base = _doc(
            "MASTER AGREEMENT\n"
            "7.2 Liability Cap.\n"
            "Aggregate liability shall not exceed $5,000,000.\n"
            "9. Notices.\n"
            "Notices shall go to 10 Main Street.\n"
        )
        # 1) Explicit section deletion voids field even without topic words
        delete_amend = _doc("AMENDMENT NO. 1\nSection 7.2 is hereby deleted in its entirety.\nDated June 1, 2023\n")
        res_del = resolve([base, delete_amend], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertIsNone(res_del["value"])
        self.assertFalse(res_del["grounded"])
        self.assertTrue(res_del.get("deleted"))
        self.assertEqual(res_del["superseded"], ["$5,000,000"])
        self.assertIn("operative-patch-delete", res_del["mechanisms"])

        # 2) Deleted & replaced -> NOT misclassified as delete! Resolves new topic-less body
        rep_amend = _doc(
            "AMENDMENT NO. 1\n"
            "Section 7.2 is hereby deleted in its entirety and replaced with:\n"
            "The maximum aggregate amount payable under this section is $12,000,000.\n"
            "Dated June 1, 2023\n"
        )
        res_rep = resolve([base, rep_amend], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertEqual(res_rep["value"], "$12,000,000")
        self.assertTrue(res_rep["grounded"])
        self.assertEqual(res_rep["superseded"], ["$5,000,000"])

        # 3) Deleted then later restored in amend2
        restore_amend = _doc(
            "AMENDMENT NO. 2\n"
            "Section 7.2 is amended and restated to read: Aggregate liability shall not exceed $8,500,000.\n"
            "Dated September 1, 2023\n"
        )
        res_chain = resolve([base, delete_amend, restore_amend], DELTA_CAP_FIELD, ["base", "amend", "amend"], date_fields=[])
        self.assertEqual(res_chain["value"], "$8,500,000")
        self.assertTrue(res_chain["grounded"])

        # 4) Replacement that omits the field voids the prior claim
        void_rep = _doc(
            "AMENDMENT NO. 1\n"
            "Section 7.2 is replaced in its entirety by:\n"
            "The parties agree to meet quarterly to review service metrics.\n"
            "Dated June 1, 2023\n"
        )
        res_void = resolve([base, void_rep], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertIsNone(res_void["value"])
        self.assertTrue(res_void.get("deleted"))
        self.assertIn("operative-patch-void", res_void["mechanisms"])

        # 5) Sibling section deletion leaves Section 7.2 untouched
        sib_del = _doc("AMENDMENT NO. 1\nSection 9 is hereby deleted in its entirety.\nDated June 1, 2023\n")
        res_noop = resolve([base, sib_del], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertEqual(res_noop["value"], "$5,000,000")
        self.assertTrue(res_noop["grounded"])

    def test_section_sign_ecfr_style_patch(self):
        base = _doc("§ 1.12 Minimum capital.\nA registrant must maintain adjusted net capital of $1,000,000.\n")
        rem = _doc("PART 1 AMENDMENT\n§ 1.12 is hereby removed and reserved.\n")
        res = resolve([base, rem], {
            "name": "min_cap",
            "strategy": "local",
            "anchors": ["minimum capital", "adjusted net capital"],
            "normalize": r"(\$[\d,]+)",
            "value_first": True,
        }, ["base", "amend"], date_fields=[])
        self.assertIsNone(res["value"])
        self.assertTrue(res.get("deleted"))

    def test_opt_in_delta_arithmetic_and_amd202_untouched(self):
        validate_fields([DELTA_CAP_FIELD])
        base = _doc("7. LIMITATION OF LIABILITY.\nAggregate liability shall not exceed $5,000,000.\n")
        inc = _doc("AMENDMENT NO. 1\nLiability cap is increased by $2,000,000.\nDated June 1, 2023\n")
        dec = _doc("AMENDMENT NO. 2\nLiability cap is reduced by $1,500,000.\nDated August 1, 2023\n")
        pct = _doc("AMENDMENT NO. 3\nLiability cap is increased by 20%.\nDated October 1, 2023\n")
        unrelated = _doc("AMENDMENT NO. 1\nAnnual support fee is increased by $50,000.\nDated June 1, 2023\n")

        r1 = resolve([base, inc], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertEqual(r1["value"], "$7,000,000")
        self.assertTrue(r1["grounded"])
        self.assertTrue(r1.get("computed"))
        self.assertEqual(len(r1["chain"]), 2)
        self.assertIn("operative-delta", r1["mechanisms"])

        r2 = resolve([base, inc, dec, pct], DELTA_CAP_FIELD, ["base", "amend", "amend", "amend"], date_fields=[])
        # $5M + $2M = $7M - $1.5M = $5.5M * 1.2 = $6.6M
        self.assertEqual(r2["value"], "$6,600,000")
        self.assertEqual(len(r2["chain"]), 4)

        r_noop = resolve([base, unrelated], DELTA_CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertEqual(r_noop["value"], "$5,000,000")

        # Default contract pack cap_on_liability MUST NOT compute bare "increased by" (L1 amd_202 invariant)
        bare = _doc("AMENDMENT NO. 1\nLiability is increased by $5,000,000.\nDated June 1, 2022\n")
        r_amd202 = resolve([base, bare], CAP_FIELD, ["base", "amend"], date_fields=[])
        self.assertIn("$5,000,000", r_amd202["value"])
        self.assertNotIn("$10,000,000", r_amd202["value"])

    def test_detect_contradictions_and_consistent_controls(self):
        # 1) Intra-doc governing law contradiction
        doc_law = _doc(
            "2. Governing Law.\nThis agreement is governed by the laws of the State of New York.\n\n"
            "11. Disputes.\nNotwithstanding Section 2, this agreement shall be governed by the laws of Delaware.\n"
        )
        c_law = detect_contradictions([doc_law], LAW_FIELD)
        self.assertTrue(c_law["contradiction"])
        self.assertTrue(c_law["abstained"])
        self.assertIsNone(c_law["value"])
        self.assertEqual(len(c_law["alternatives"]), 2)
        for alt in c_law["alternatives"]:
            self.assertTrue(grounding.locate(alt["verbatim"], doc_law.pages))

        # 2) Inter-doc peer scalar contradiction
        p1 = _doc("10. Rate.\nAPI rate limit is 10,000 requests per minute.\n")
        p2 = _doc("Schedule A.\nAPI rate limit quota is 2,500 requests per minute.\n")
        c_rate = detect_contradictions([p1, p2], RATE_FIELD, roles=["peer", "peer"])
        self.assertTrue(c_rate["contradiction"])
        self.assertIsNone(c_rate["value"])

        # 3) Opposing polarity clause contradiction
        nda_conflict = _doc(
            "2. Disclosure.\nReceiving Party may disclose Confidential Information to its affiliates without restriction.\n\n"
            "6. Prohibition.\nReceiving Party shall not disclose Confidential Information to any affiliate without prior written consent.\n"
        )
        c_pol = detect_contradictions([nda_conflict], NONCOMP_FIELD)
        self.assertTrue(c_pol["contradiction"])
        self.assertEqual(len(c_pol["alternatives"]), 2)

        # 4) Consistent format equivalences must NOT false-abstain
        d_a = _doc("3. Term.\nThe Agreement expires on December 31, 2025.\n")
        d_b = _doc("Schedule B.\nEnd of the term date is 12/31/2025.\n")
        self.assertFalse(detect_contradictions([d_a, d_b], EXP_FIELD, roles=["peer", "peer"])["contradiction"])

        m_a = _doc("7. Cap.\nAggregate liability shall not exceed $5,000,000.\n")
        m_b = _doc("Exhibit A.\nAggregate liability cap shall not exceed $5 million.\n")
        self.assertFalse(detect_contradictions([m_a, m_b], DELTA_CAP_FIELD, roles=["peer", "peer"])["contradiction"])

        # 5) Dated amendment superseding base is supersession, not contradiction
        a_base = _doc("10. Law.\nGoverned by the laws of the State of New York.\n")
        a_amend = _doc("AMENDMENT\nGoverned by the laws of Delaware.\nDated May 1, 2024\n")
        self.assertFalse(detect_contradictions([a_base, a_amend], LAW_FIELD, roles=["base", "amend"])["contradiction"])


if __name__ == "__main__":
    unittest.main()
