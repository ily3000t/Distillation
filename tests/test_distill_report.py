import unittest

from scripts.report_distill import comparisons, group_metrics, review_failure
from weaving.distillation import distill_config


class DistillationReportTest(unittest.TestCase):
    def test_first_valid_request_depends_on_route(self):
        trace = [dict(action=8, remaining=180, invalid=True),
                 dict(action=6, remaining=150, invalid=False),
                 dict(action=8, remaining=45, invalid=False)]
        row = dict(task="A", changes=0, requests=2)
        self.assertEqual(review_failure(row, trace), ("requested_without_change", 45))
        self.assertEqual(review_failure(dict(row, task="B"), trace), ("requested_without_change", 150))
        self.assertEqual(review_failure(dict(row, requests=1), trace[:2]), ("no_target_request", None))
        self.assertEqual(review_failure(dict(row, changes=1), trace)[0], "changed")
        with self.assertRaises(ValueError):
            review_failure(row, trace[:1])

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
        base = dict(task="B", total_reward=0, seconds=1, mean_speed=10, mean_abs_jerk=0, min_ttc_s=10,
                    requests=0, changes=0, invalid=0, unfulfilled=0, harsh_brake_steps=0)
        data = [dict(base, outcome="success"), dict(base, outcome="miss"),
                dict(base, outcome="timeout", requests=4, unfulfilled=4)]
        result = group_metrics(data)
        self.assertEqual(result["failed_no_change"], 2)
        self.assertEqual(result["failed_no_request"], 1)
        timed = dict(base, outcome="timeout", requests=1, changes=1, final_lane=0, final_edge="weave")
        result = group_metrics([timed, dict(timed, final_edge="exit"), dict(timed, final_lane=2)])
        self.assertEqual(result["exit_timeout_in_aux_lane"], 1)
        self.assertEqual(result["exit_timeout_on_exit"], 1)
        with self.assertRaises(ValueError):
            group_metrics([])
