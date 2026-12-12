import unittest

from scripts.calibrate_weaving import METRICS, summarize


class CalibrationTest(unittest.TestCase):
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
