import unittest

from scripts.report_capacity import paired_results


class CapacityReportTest(unittest.TestCase):
    def test_matched_differences(self):
        cfg = dict(training_seeds=[11])
        def group(outcomes):
            return [dict(profile="hard", task=t, seed=s, outcome=o)
                    for (s, t), o in zip([(1, "A"), (1, "B"), (2, "A"), (2, "B")], outcomes)]
        rows = {"teacher-11": group(["miss", "miss", "success", "success"]),
                "extended-11": group(["success", "success", "miss", "success"])}
        result = paired_results(rows, cfg, "teacher", "extended", "hard")
        self.assertEqual(result["mean_delta_pp"], 25)
        self.assertEqual(result["per_seed"][0]["gains"], 2)
        self.assertEqual(result["per_seed"][0]["losses"], 1)
        rows["extended-11"].pop()
        with self.assertRaises(ValueError):
            paired_results(rows, cfg, "teacher", "extended", "hard")
