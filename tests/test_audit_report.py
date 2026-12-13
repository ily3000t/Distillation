import unittest

from scripts.audit_weaving import check_row
from scripts.report_audit import shared, stages, verify


def fixture(outcome, events, last="success"):
    return dict(profile="extreme", task="B", policy="gap", seed=30304, events=events,
                original=dict(outcome=outcome, total_reward=0, seconds=45, start_hash="s", requests=0,
                              inserted={}, scheduled={}, start_s=110, vehicles_at_start=20, halted_at_start=1,
                              final_lane=0),
                counts={}, rewards={}, last=last, seconds=50, beyond_schedule=False)


class SummaryTest(unittest.TestCase):
    def test_inclusive_thresholds_and_denominators(self):
        success = fixture("success", dict(lane=5, **{"0": 39, "10": 40, "25": 42, "50": 45}))
        late = fixture("timeout", {"lane": 30, "0": 45, "10": 46, "25": 48, "50": 50})
        missed = fixture("miss", {}, "miss")
        for r in (success, late, missed):
            verify(r)
        s = stages([success, late, missed, fixture("not_started", {})])
        self.assertEqual((s["valid"], s["lane"], s["weave"], s["complete"]), (3, 2, 2, 1))
        self.assertEqual(s["after_lane_timeout_pct"], 33.33333)
        self.assertEqual(s["timeout_given_lane_pct"], 50)
        self.assertEqual(s["recovered_lane"], 1)
        self.assertEqual(s["off_target_timeout"], 0)
        self.assertEqual(s["teleport90"], 0)
        self.assertEqual(s["sr45"], s["complete_pct"])
        self.assertEqual(shared([late, missed])["none45"], 1)
        self.assertEqual(shared([late, missed])["none60"], 0)

    def test_no_backdating(self):
        late = fixture("timeout", {"lane": 47, "0": 48, "10": 49, "25": 49.5, "50": 50})
        self.assertEqual(stages([late])["lane"], 0)
        late["events"]["0"] = 40
        with self.assertRaises(ValueError):
            verify(late)

    def test_replay_comparison(self):
        r = fixture("miss", {}, "miss")
        starts = {}
        key = check_row(r, {}, starts)
        with self.assertRaises(ValueError):
            check_row(r, {key: dict(r["original"], outcome="success")}, starts)
        r["original"]["start_hash"] = "drift"
        with self.assertRaises(ValueError):
            check_row(r, {}, starts)
