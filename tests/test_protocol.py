import unittest
from collections import Counter
from itertools import islice

from weaving.protocol import actor_parameters, fixed_config, protocol, scenarios, training_stream


class ProtocolTest(unittest.TestCase):
    def test_size(self):
        cfg = protocol()
        sizes = fixed_config(cfg)["actor_parameters"]
        self.assertEqual(sizes, {"teacher": 79625, "small": 18713})
        self.assertLess(actor_parameters(112) / actor_parameters(256), .25)

    def test_balanced_stream_and_splits(self):
        cfg = protocol()
        seen = set()
        for seed in cfg["training_seeds"]:
            rows = list(islice(training_stream(cfg, seed), 120))
            self.assertEqual(rows, list(islice(training_stream(cfg, seed), 120)))
            self.assertEqual(Counter(t for _, t, _ in rows), {"A": 60, "B": 60})
            self.assertEqual(sum(p == "hard" for p, _, _ in rows), 60)
            ids = {s for _, _, s in rows}
            self.assertEqual(len(ids), 120)
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
        for split in ("validation", "pilot"):
            for config in (cfg, protocol(True)):
                seeds = {s for _, _, s in scenarios(config, split)}
                self.assertTrue(seen.isdisjoint(seeds))
                seen.update(seeds)
        with self.assertRaises(ValueError):
            scenarios(cfg, "test")
        self.assertTrue(seen.isdisjoint(range(40000, 50000)))
