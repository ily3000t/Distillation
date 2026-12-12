import unittest

from scripts.report_auxiliary import compare


class AuxiliaryReportTest(unittest.TestCase):
    def test_block_resampling_preserves_training_seed_pairs(self):
        cfg = dict(tasks=["A", "B"], training_seeds=[11, 22])
        # In every traffic block one model wins and the other loses.
        pilot = {f"{model}-{s}": [dict(profile="extreme", task=t, seed=i,
                                       outcome="success" if (model == "new") == (s == 11) else "miss")
                                  for i in range(8) for t in "AB"]
                 for s in cfg["training_seeds"] for model in ("base", "new")}
        diffs, overall = compare(pilot, cfg, "base", "new", "extreme", "all")
        self.assertEqual([p["delta_pp"] for p in diffs], [100, -100])
        self.assertEqual([overall[k] for k in ("traffic", "lo_pp", "hi_pp")], [8, 0, 0])
        pilot["new-22"].pop()
        with self.assertRaises(ValueError):
            compare(pilot, cfg, "base", "new", "extreme", "all")
