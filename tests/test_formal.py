import unittest
from itertools import islice

from weaving.budget import drivers, grid, plan
from weaving.formal import check_ranges, formal_plan, learner_plan
from weaving.protocol import training_stream


class FormalProtocol(unittest.TestCase):
    def test_design_and_pairing(self):
        full = formal_plan()
        new = formal_plan(supplement=True)
        old = plan()
        self.assertEqual(len(drivers(full)), 15)
        self.assertEqual(len(drivers(new)), 9)
        self.assertFalse(set(drivers(new)) & set(drivers(old)))
        self.assertEqual(set(drivers(full)), set(drivers(new)) | {
            k for k in drivers(old) if k.startswith("terminated-")})
        for k in ("ppo", "training_seeds", "train_profiles", "tasks", "panels", "budgets", "splits"):
            self.assertEqual(old[k], new[k])
        self.assertEqual(sum(len(list(grid(new, s))) for s in range(8192, 262145, 8192))*9, 29232)

    def test_original_streams_survive_seed_extension(self):
        old, new = plan(), formal_plan()
        new["training_seeds"] = [44, 33, 11, 22]
        new["training_ranges"]["44"] = [600000, 700000]
        for seed in old["training_seeds"]:
            expected = training_stream(old, seed)
            actual = training_stream(learner_plan(new, seed), seed)
            self.assertEqual(list(islice(actual, 12000)), list(islice(expected, 12000)))
        self.assertEqual(next(training_stream(learner_plan(new, 44), 44))[2], 600000)

    def test_disallow_reassigned_or_reserved_traffic(self):
        cfg = formal_plan()
        cfg["training_seeds"].append(44)
        with self.assertRaises(ValueError):
            check_ranges(cfg)
        for pair in ([40000, 50000], [500000, 510000], [100000, 150000]):
            cfg["training_ranges"]["44"] = pair
            with self.assertRaises(ValueError):
                check_ranges(cfg)
        cfg["training_ranges"]["44"] = [600000, 700000]
        cfg["training_ranges"]["22"] = [200000, 299999]
        with self.assertRaises(ValueError):
            check_ranges(cfg)
