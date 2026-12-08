import unittest

import numpy as np
from sklearn.datasets import load_digits

from experiment import in_order, masked_cards, sample_runs, split_images
from reasoning import ILLEGAL, LEGAL, ONE_VIOLATION, ORDERS
from reasoning import broken_edges, decode, threshold_from_valid


class RuleChecks(unittest.TestCase):
    def test_all_orders_have_expected_ground_truth(self):
        self.assertEqual((len(LEGAL), len(ILLEGAL), len(ONE_VIOLATION)), (8, 112, 28))
        for i, order in enumerate(ORDERS):
            self.assertEqual(len(broken_edges(order)) == 0, i in LEGAL)
            self.assertEqual(len(broken_edges(order)) == 1, i in ONE_VIOLATION)

    def test_perfect_observations_recover_every_order_and_flag_every_violation(self):
        probabilities = np.eye(5)[ORDERS] * 0.95 + 0.01
        decoded = decode(probabilities)
        np.testing.assert_array_equal(decoded.unrestricted, ORDERS)
        self.assertTrue((decoded.margin[LEGAL] < 0).all())
        self.assertTrue((decoded.margin[ILLEGAL] > 0).all())
        self.assertTrue(all(not broken_edges(sequence) for sequence in decoded.legal))

    def test_indistinguishable_frames_give_zero_conflict(self):
        probabilities = np.tile([0.12, 0.24, 0.04, 0.33, 0.27], (1, 5, 1))
        self.assertEqual(decode(probabilities).margin[0], 0.0)

    def test_threshold_respects_budget_including_ties(self):
        distinct = np.arange(40)
        self.assertEqual((distinct > threshold_from_valid(distinct, 0.05)).sum(), 2)
        tied = np.array([0, 1, 1, 1, 1, 1, 2, 2])
        self.assertLessEqual((tied > threshold_from_valid(tied, 0.25)).sum(), 2)

    def test_pairs_share_images_and_masks_and_splits_are_disjoint(self):
        digits = load_digits(n_class=5)
        train, valid, test = split_images(digits.target, 17)
        self.assertEqual(len(set(train) | set(valid) | set(test)), len(digits.target))
        self.assertEqual(len(train) + len(valid) + len(test), len(digits.target))
        runs = sample_runs(digits.images, digits.target, test, 20, np.random.default_rng(4))
        np.testing.assert_array_equal(masked_cards(runs, 0), runs.cards)
        self.assertFalse(masked_cards(runs, 8).any())
        cards = masked_cards(runs, 3)
        ids = np.arange(len(cards))
        for sequences in (runs.valid, runs.error):
            observations = in_order(cards, sequences, ids)
            restored = in_order(observations, np.argsort(sequences, axis=1), ids)
            np.testing.assert_array_equal(restored, cards)


if __name__ == "__main__":
    unittest.main()
