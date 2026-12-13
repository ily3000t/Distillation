import unittest
from unittest.mock import patch

from scripts.ppo_history import decisions, points, timeline


class CurveTest(unittest.TestCase):
    def test_round_up_final_partial_action(self):
        self.assertEqual([decisions(t) for t in (.1, .5, .6, 2.1, 3.000000000001, 45)], [1, 1, 2, 5, 6, 90])
        with self.assertRaises(ValueError):
            decisions(.25)

    def test_reset_without_finish(self):
        r = dict(profile="hard", seed=1, task="A", event="reset")
        end = dict(r, event="end", seconds=.6, outcome="miss")
        with patch("scripts.ppo_history.read_rows", return_value=[r, end, dict(r, seed=2)]):
            stream = iter([("hard", "A", 1), ("hard", "A", 2)])
            rows, partial = timeline(None, stream, 65536, 65545, {"miss": 1})
            self.assertEqual((rows[0]["step"], partial), (65538, 7))
            with self.assertRaises(ValueError):
                timeline(None, iter([("easy", "A", 1)]), 0, 9, {})

    def test_no_overlap_or_interpolation(self):
        rows = [dict(task=t, step=i, total_reward=i, outcome="success" if i <= 2 else "miss")
                for i, t in enumerate("ABAB", 1)]
        series = [x for x in points(rows, 0, 4, 2) if x["task"] == "all"]
        self.assertEqual([r["success_pct"] for r in series], [100, 0])
        self.assertEqual([r["mean_return"] for r in series], [1.5, 3.5])
