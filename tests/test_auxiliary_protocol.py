import unittest

from weaving.auxiliary import auxiliary_config
from weaving.distillation import distill_config, update_count
from weaving.protocol import scenarios, training_stream


class AuxiliaryProtocolTest(unittest.TestCase):
    def test_matched_controls_and_fresh_panels(self):
        cfg, previous = auxiliary_config(), distill_config()
        self.assertEqual(len(scenarios(cfg, "validation")), 64)
        self.assertEqual(len(scenarios(cfg, "pilot")), 400)
        self.assertEqual(len(cfg["distill"]["methods"]), 6)
        for split in ("validation", "pilot"):
            self.assertFalse(set(scenarios(cfg, split)) & set(scenarios(previous, split)))
        for s in cfg["training_seeds"]:
            a, b = training_stream(cfg, s), training_stream(previous, s)
            self.assertTrue(all(next(a) == next(b) for _ in range(500)))
        for name, opt in cfg["distill"]["methods"].items():
            self.assertEqual(update_count(cfg, name), update_count(previous, opt["base"]))
            self.assertEqual(cfg["widths"][name], 16)
        self.assertEqual(next(training_stream(auxiliary_config(True), 11))[2], 504000)
        self.assertEqual(cfg["splits"]["test"], previous["splits"]["test"])
