"""Tests for grounded_check. Stdlib only:  python -m unittest  (or run me)."""

import json
import unittest
from pathlib import Path

import grounded_check as gc

POLICY = (
    "Customers may return most items within 30 days of delivery for a full "
    "refund.\n"
    "Items must be unused and in their original packaging.\n"
    "Final sale items, including gift cards, cannot be returned.\n"
    "If an item arrives damaged, we will send a replacement at no cost.\n"
)


def verdicts(answer, reference=POLICY):
    return [v.verdict for v in gc.check(reference, answer).verdicts]


class HelperTests(unittest.TestCase):
    def test_stem_joins_simple_variants(self):
        self.assertEqual(gc.stem("items"), gc.stem("item"))
        self.assertEqual(gc.stem("refunds"), gc.stem("refund"))
        self.assertEqual(gc.stem("returns"), gc.stem("return"))

    def test_is_number(self):
        self.assertTrue(gc.is_number("30"))
        self.assertTrue(gc.is_number("7.5"))
        self.assertTrue(gc.is_number("50%"))
        self.assertFalse(gc.is_number("days"))

    def test_negation_parity(self):
        self.assertEqual(gc.negation_parity("gift cards can be returned"), 0)
        self.assertEqual(gc.negation_parity("gift cards cannot be returned"), 1)

    def test_negation_idiom_is_not_a_negation(self):
        # "at no cost" must not count as a polarity flip.
        self.assertEqual(gc.negation_parity("we send a replacement at no cost"),
                         0)

    def test_split_sentences(self):
        s = gc.split_sentences("One thing. Two things!\nThird line")
        self.assertEqual(s, ["One thing.", "Two things!", "Third line"])


class VerdictTests(unittest.TestCase):
    def test_supported_answer_is_all_supported(self):
        answer = ("You can return most items within 30 days of delivery for a "
                  "full refund. Items must be unused and in their original "
                  "packaging.")
        self.assertEqual(set(verdicts(answer)), {gc.SUPPORTED})

    def test_unsupported_claim_is_flagged(self):
        answer = "We offer a lifetime warranty on every product we sell."
        self.assertIn(verdicts(answer)[0],
                      {gc.UNSUPPORTED, gc.OFF_TOPIC})

    def test_mixed_answer_is_not_all_supported(self):
        answer = ("You can return most items within 30 days for a full refund. "
                  "Extended returns are available during the holiday season.")
        v = verdicts(answer)
        self.assertEqual(v[0], gc.SUPPORTED)
        self.assertIn(v[1], {gc.UNSUPPORTED, gc.PARTIAL, gc.OFF_TOPIC})

    def test_number_clash_is_contradiction(self):
        answer = "You can return items within 90 days of delivery."
        self.assertEqual(verdicts(answer), [gc.CONTRADICTED])

    def test_reversed_rule_is_contradiction(self):
        # Policy: gift cards cannot be returned.
        answer = "Gift cards can be returned for a full refund."
        self.assertEqual(verdicts(answer), [gc.CONTRADICTED])

    def test_off_topic_answer(self):
        answer = "Our pizza is baked in a wood-fired oven."
        self.assertEqual(verdicts(answer), [gc.OFF_TOPIC])

    def test_omissions_lists_uncovered_key_facts(self):
        answer = "You can return most items within 30 days for a full refund."
        report = gc.check(POLICY, answer)
        joined = " ".join(report.omissions).lower()
        self.assertIn("gift cards", joined)  # a key rule the answer skipped


class BundledExampleTests(unittest.TestCase):
    """The examples shipped for reviewers must keep classifying as described."""

    examples_dir = Path(__file__).parent / "examples"

    def setUp(self):
        self.policy = (self.examples_dir / "policy.txt").read_text(
            encoding="utf-8")

    def _case(self, filename):
        case = json.loads(
            (self.examples_dir / filename).read_text(encoding="utf-8"))
        return [v.verdict
                for v in gc.check(self.policy, case["answer"]).verdicts]

    def test_case_1_all_supported(self):
        self.assertEqual(set(self._case("1_supported.json")), {gc.SUPPORTED})

    def test_case_2_has_ungrounded_claims(self):
        v = self._case("2_unsupported.json")
        self.assertEqual(v[0], gc.SUPPORTED)
        self.assertTrue(set(v) & {gc.UNSUPPORTED, gc.OFF_TOPIC})

    def test_case_3_is_a_mix(self):
        v = self._case("3_partial.json")
        self.assertIn(gc.SUPPORTED, v)
        self.assertTrue(set(v) & {gc.UNSUPPORTED, gc.PARTIAL, gc.OFF_TOPIC})

    def test_case_4_contradicts(self):
        self.assertIn(gc.CONTRADICTED, self._case("4_contradicts.json"))

    def test_case_5_off_topic(self):
        self.assertEqual(set(self._case("5_off_topic.json")), {gc.OFF_TOPIC})


if __name__ == "__main__":
    unittest.main(verbosity=2)
