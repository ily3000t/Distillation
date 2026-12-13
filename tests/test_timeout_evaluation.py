import unittest

from scripts.evaluate_timeout import grid, unique_steps
from weaving.capacity import capacity
from weaving.protocol import fixed_config


class EvaluationTest(unittest.TestCase):
    def test_no_duplicate_rollouts(self):
        choices = {"a": dict(fixed=8, hard_selected=8), "b": dict(fixed=8, hard_selected=4)}
        self.assertEqual(unique_steps(choices), [("a", 8), ("b", 8), ("b", 4)])

    def test_held_out_pilot(self):
        cfg = grid(fixed_config(capacity()))
        self.assertEqual(cfg["pilot"]["seeds"], list(range(30400, 30500)))
        self.assertFalse(set(cfg["pilot"]["seeds"]) & set(range(*cfg["splits"]["test"])))
        with self.assertRaises(ValueError):
            grid(fixed_config(capacity(True)))
