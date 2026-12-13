import unittest

import torch

from scripts.probe_timeout_actions import decisions


class ActionProbe(unittest.TestCase):
    def test_marginal_can_disagree_with_joint_argmax(self):
        logits = torch.tensor([.19, .25, .01, .18, .08, .01, .18, .08, .02]).log()
        p, delta = decisions(logits, -1)
        self.assertAlmostEqual(p, .55, places=6)
        self.assertEqual(delta, 0)
