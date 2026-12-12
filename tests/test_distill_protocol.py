import unittest

from weaving.capacity import capacity
from weaving.distillation import distill_config, update_count
from weaving.protocol import scenarios, training_stream


class DistillationProtocolTest(unittest.TestCase):
    def test_grid_and_budgets(self):
        cfg = distill_config()
        self.assertEqual(scenarios(cfg, "validation"), scenarios(capacity(), "validation"))
        self.assertEqual(len(scenarios(cfg, "pilot")), 200)
        self.assertFalse(set(scenarios(cfg, "pilot")) & set(scenarios(capacity(), "pilot")))
        self.assertEqual({s for _, _, s in scenarios(cfg, "pilot")}, set(range(30200, 30250)))
        for seed in cfg["training_seeds"]:
            self.assertEqual(next(training_stream(cfg, seed)), next(training_stream(capacity(), seed)))
        for name in ("td", "sd", "ppd", "td10", "sd10"):
            self.assertEqual(cfg["widths"][name], 16)
            self.assertEqual(update_count(cfg, name), 1024 if name in ("td", "sd") else 10240)
