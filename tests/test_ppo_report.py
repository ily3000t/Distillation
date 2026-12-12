import unittest
from itertools import product

from scripts.report_ppo import START_FIELDS, audit, paired


class ReportTest(unittest.TestCase):
    def test_pairing_and_hierarchy(self):
        cfg = dict(training_seeds=[1, 2], tasks=["A", "B"],
                   pilot=dict(profiles=["hard"], seeds=[30100]))
        labels = ["teacher-1", "small-1", "teacher-2", "small-2"]
        rows = [dict.fromkeys(START_FIELDS, 0) | dict(policy=label, checkpoint=123, seed=30100,
                profile="hard", task=t, start_hash=t, outcome="miss" if label == "small-2" else "success")
                for label, t in product(labels, cfg["tasks"])]
        models = [(name, 123) for name in labels]
        audit(rows, cfg, "pilot", models)
        stats = paired(rows, cfg)["hard"]
        self.assertEqual(stats["delta_pp"]["mean"], 50)
        self.assertEqual(stats["by_seed"][1]["teacher_only"], 2)
        for malformed in (rows[1:], rows + rows[:1], rows[:-1] + [dict(rows[-1], start_hash="X")]):
            with self.assertRaises(ValueError):
                audit(malformed, cfg, "pilot", models)
