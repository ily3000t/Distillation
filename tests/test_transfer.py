import unittest

import torch

from scripts.check_auxiliary_transfer import agreement, aggregate


class TransferTest(unittest.TestCase):
    def test_chosen_action_and_marginal_probability_are_distinct(self):
        # The largest logit requests braking but the marginal mass favors acceleration.
        logits = torch.tensor([[2., -5., -5., -5., -5., -5., 1.8, 1.8, 1.8]])
        r = agreement(logits, [6])
        self.assertEqual((r["accelerate_n"], r["accelerate_correct"]), (1, 0))
        self.assertLess(r["accelerate_nll_sum"], .69)
        with self.assertRaises(ValueError):
            agreement(logits, [3])

    def test_transfer_comparisons_require_shared_labels(self):
        cfg = dict(training_seeds=[11], auxiliary=dict(bases=["sd10"], variants=["accel"]))
        row = dict(model="sd10", driver="sd10", training_seed=11, seed=1, brake_n=3, accelerate_n=2)
        new = dict(row, model="sd10_accel")
        self.assertEqual(len(aggregate([row, new], cfg, [1])), 2)
        with self.assertRaises(ValueError):
            aggregate([row, dict(new, brake_n=1)], cfg, [1])
