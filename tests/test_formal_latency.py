import unittest

from scripts.benchmark_formal import group_metrics
from weaving.budget import drivers
from weaving.deployment import actor
from weaving.formal import formal_plan


class FormalLatency(unittest.TestCase):
    def test_parameters_units_and_timing_pool(self):
        cfg = formal_plan()
        nets = {key: actor(w) for key, (_, w, _) in drivers(cfg).items()}
        times = {key: [1000, 2000] for key in nets}
        result = group_metrics(nets, times, cfg)
        self.assertEqual([r["params"] for r in result], [1145, 2793, 7625, 18713, 79625])
        self.assertEqual(result[0]["weight_bytes"], 4580)
        self.assertEqual(result[1]["median_us"], 1.5)
        self.assertEqual(result[3]["samples"], 6)
        with self.assertRaises(ValueError):
            group_metrics(dict(nets, **{"terminated-16-11": actor(64)}), times, cfg)
