import unittest

import numpy as np

from weaving.exit_diagnosis import effective, first_conflicts, gap_open, intervening, motion, probes, protocol
from weaving.observations import DIM


class ExitProtocolTest(unittest.TestCase):
    def test_held_out_validation(self):
        cfg = protocol()
        self.assertEqual(cfg["seeds"], list(range(20200, 20300)))
        self.assertEqual(len(cfg["labels"]), 13)
        self.assertEqual(len(list(probes(cfg))), 8)
        self.assertEqual(protocol(True)["seeds"], [503000, 503001, 503002])

    def test_do_not_confuse_late_override_and_detected_gap(self):
        x = np.zeros(DIM, dtype=np.float32)
        x[5], x[12] = -1, 1
        cfg = protocol()
        self.assertTrue(gap_open(x, cfg))
        x[39:42] = [1, .04, .16]
        self.assertFalse(gap_open(x, cfg))
        x[14:17] = [1, .08, .01]
        self.assertEqual(motion(x, cfg), (True, True))
        x[16] = .2
        self.assertEqual(motion(x, cfg), (True, False))
        self.assertNotEqual(effective(6, x), effective(7, x))
        x[12] = 0
        self.assertEqual(effective(6, x), effective(7, x))
        self.assertNotEqual(effective(0, x), effective(7, x))

    def test_interventions_are_anchored_and_never_cross_phases(self):
        trace = [dict(phase=p, teacher=dict(different=d)) for p, d in
                 [("before", False), ("before", True), ("before", True), ("after", True)]]
        self.assertEqual(first_conflicts(trace, {"references": ["teacher"]}),
                         {("teacher", "before"): 1, ("teacher", "after"): 3})
        for duration, result in (("once", [1]), ("phase", [1, 2])):
            self.assertEqual([i for i, r in enumerate(trace)
                              if intervening(i, 1, "before", r["phase"], duration)], result)
        self.assertFalse(intervening(5, None, "before", "before", "phase"))
