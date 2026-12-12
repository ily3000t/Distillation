import unittest

from scripts.report_distill import comparisons, group_metrics
from weaving.distillation import distill_config


class DistillationReportTest(unittest.TestCase):
    def test_task_effects_can_cancel(self):
        cfg = distill_config(smoke=True)
        pilot = {f"{name}-11": [dict(profile=p, task=t, seed=s,
                                    outcome="success" if (name == "sd") == (t == "A") else "miss")
                                for p in ("hard", "extreme") for t in "AB" for s in [1, 2]]
                 for name in cfg["widths"]}
        rows = comparisons(pilot, cfg)
        effects = {r["task"]: (r["gains"], r["losses"], r["delta_pp"]) for r in rows
                   if r["reference"] == "td" and r["target"] == "sd" and r["profile"] == "hard"}
        self.assertEqual(effects, {"all": (2, 2, 0), "A": (2, 0, 100), "B": (0, 2, -100)})
        pilot["td-11"].pop()
        with self.assertRaises(ValueError):
            comparisons(pilot, cfg)

    def test_distinguishes_request_and_execution(self):
        base = dict(total_reward=0, seconds=1, mean_speed=10, mean_abs_jerk=0, min_ttc_s=10,
                    requests=0, changes=0, invalid=0, unfulfilled=0, harsh_brake_steps=0)
        data = [dict(base, outcome="success"), dict(base, outcome="miss"),
                dict(base, outcome="timeout", requests=4, unfulfilled=4)]
        result = group_metrics(data)
        self.assertEqual(result["failed_no_change"], 2)
        self.assertEqual(result["failed_no_request"], 1)
        with self.assertRaises(ValueError):
            group_metrics([])
