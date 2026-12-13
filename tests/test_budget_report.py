import unittest

import numpy as np

from scripts.report_budget import paired, summarize, trends
from weaving.budget import plan


class BudgetReport(unittest.TestCase):
    def test_conditional_traffic_blocks(self):
        left = np.zeros((3, 2, 4), dtype=bool)
        right = left.copy()
        right[:, 0, :] = True
        result = paired(left, right, np.array([[0, 0], [1, 1]]))
        self.assertEqual(result["delta_pp"], 50)
        self.assertEqual(result["delta_11"], 50)
        self.assertEqual(result["gain"], 12)
        self.assertEqual(result["loss"], 0)
        self.assertAlmostEqual(result["lo_pp"], 2.5)
        self.assertAlmostEqual(result["hi_pp"], 97.5)
        with self.assertRaises(ValueError):
            paired(left, right[:, 1:], np.array([]))

    def test_require_stages_and_validity(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summarize([dict(lane=False, weave=True, outcome="success")])
        with self.assertRaisesRegex(ValueError, "complete traffic"):
            summarize([dict(outcome="not_started")])

    def test_equal_seed_and_update_weight(self):
        cfg = plan()
        data = [dict(arm=arm, seed=s, step=j*8192, success_pct=100 if j > 4 and s == 11 else 0,
                     mean_return=j, panel=panel, task="all")
                for arm in cfg["widths"] for s in cfg["training_seeds"]
                for j in range(1, 9) for panel in ("training", "dense")]
        trend = trends(cfg, data, 65536)[0]
        self.assertAlmostEqual(trend["late_gain_pp"], 100/3, places=4)
        self.assertEqual(trend["late_return_change"], 4)
        self.assertEqual(trend["gain_22"], 0)
        self.assertAlmostEqual(trend["mean_curve_pct"], 100/6, places=4)
        with self.assertRaises(ValueError):
            trends(cfg, data[:-1], 65536)
