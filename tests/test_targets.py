import unittest

import torch
from torch.distributions import Categorical

from weaving.targets import Targets


class TargetTest(unittest.TestCase):
    def test_shuffle_and_repeated_reads(self):
        x = torch.tensor([[1., 2.], [3., 4.], [1., 2.]])
        logits = torch.tensor([[.2, .7], [.9, -.7], [.2, .7]])
        values = torch.tensor([[2.], [9.], [2.]])
        targets = Targets(x, logits, values)
        for idx in ([2, 0, 1], [1, 2]):
            query = x[idx]
            torch.testing.assert_close(targets.get_distribution(query).distribution.probs,
                                       Categorical(logits=logits[idx]).probs)
            torch.testing.assert_close(targets.predict_values(query), values[idx])
        self.assertEqual(targets.reads, 5)
        with self.assertRaises(KeyError):
            targets.get_distribution(x + 1)
        with self.assertRaises(RuntimeError):
            Targets(x, logits, None).predict_values(x)
        with self.assertRaises(ValueError):
            Targets(x, logits.requires_grad_(), values)
