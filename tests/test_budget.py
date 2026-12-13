import unittest

from weaving.budget import check_plan, drivers, grid, metrics, plan


class BudgetProtocol(unittest.TestCase):
    def test_full_design(self):
        cfg = plan()
        self.assertEqual(len(drivers(cfg)), 21)
        self.assertEqual(drivers(cfg)["terminated-112-33"], ("terminated", 112, 33))
        self.assertEqual(cfg["actor_parameters"]["truncated-16"], 1145)
        steps = range(8192, 262145, 8192)
        self.assertEqual([s // 8192 for s in cfg["budgets"]], [8, 16, 32])
        self.assertEqual(sum(len(list(grid(cfg, s))) for s in steps)*21, 68208)
        self.assertTrue(all(20400 <= seed < 20600 for *_, seed in grid(cfg, 65536)))

    def test_reject_leaks_and_partial_rollouts(self):
        for key, value in (("panels", {"dense": [20400, 20416], "confirm": [20415, 20510]}),
                           ("panels", {"dense": [20400, 20416], "confirm": [40000, 40100]}),
                           ("checkpoint_every", 128), ("budgets", [65537])):
            with self.assertRaises(ValueError):
                check_plan(dict(plan(), **{key: value}))

    def test_smoke(self):
        cfg = plan(True)
        self.assertEqual(len(drivers(cfg)), 7)
        self.assertEqual(len(list(grid(cfg, 256))), 16)
        self.assertTrue(all(seed >= 506000 for *_, seed in grid(cfg, 256)))

    def test_missing_start_is_not_a_failure(self):
        self.assertEqual(metrics([dict(outcome="not_started")]),
                         dict(attempts=1, valid=0, not_started=1))
