import unittest

from scripts.calibrate_weaving import METRICS, summarize
from scripts.report_weaving import START_FIELDS, compare


class CalibrationTest(unittest.TestCase):
    def test_matching_starts_and_complete_blocks(self):
        config = dict(profiles=["hard"], tasks=["A", "B"], policies=["eager", "gap"], seeds=[1, 2])
        rows = [dict.fromkeys(START_FIELDS, 0) | dict(profile="hard", task=task,
                policy=p, seed=s, outcome="miss" if p == "eager" else "success",
                seconds=20, unfulfilled=0) for s in (1, 2) for task in "AB" for p in config["policies"]]
        rows[0]["outcome"] = rows[1]["outcome"] = "not_started"
        _, gap = compare(rows, config)
        self.assertEqual((gap["n"], gap["wins"], gap["losses"]), (2, 2, 0))
        rows[-1]["start_s"] = 1
        with self.assertRaises(ValueError):
            list(compare(rows, config))
        with self.assertRaises(ValueError):
            list(compare(rows[:-1], config))

    def test_separate_approach_failures(self):
        job = dict(profile="hard", task="B", policy="gap")
        valid = dict(job, **dict.fromkeys(METRICS, 0), scheduled={"F1": 4}, inserted={"F1": 3})
        rows = [dict(job, outcome="not_started"), dict(valid, outcome="success"),
                dict(valid, outcome="miss", requests=4, unfulfilled=3)]
        summary, = summarize(rows)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["not_started"], 1)
        self.assertEqual(summary["insertion_ratio"], 0.75)
        self.assertEqual(summary["unfulfilled_fraction"], 0.75)
