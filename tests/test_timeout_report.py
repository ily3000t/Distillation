import unittest

import numpy as np

from scripts.report_timeout import contrast, rates


class PairedTest(unittest.TestCase):
    def test_preserve_the_traffic_block(self):
        left = np.zeros((3, 2, 4), dtype=bool)
        right = left.copy()
        right[0, 0, :] = True
        rows = contrast(left, right, np.array([[0, 0], [1, 1]]))
        self.assertEqual(rows["gain_only"], 4)
        self.assertEqual(rows["loss_only"], 0)
        self.assertEqual(rows["delta_11"], 50)
        self.assertAlmostEqual(rows["delta_pp"], 16.66667)
        self.assertAlmostEqual(rows["high"], 32.5)
        self.assertAlmostEqual(rows["low"], .83333)
        with self.assertRaises(ValueError):
            contrast(left, right[:1], None)

    def test_missing_or_reversed_stages(self):
        with self.assertRaises(ValueError):
            rates([dict(outcome="success", events={})])
        with self.assertRaises(ValueError):
            rates([dict(outcome="not_started")])

    def test_missing_request_is_distinct_from_rejected_attempt(self):
        base = dict(events={}, harsh_brake_steps=0, total_reward=-8)
        r = rates([dict(base, outcome="miss", requests=0), dict(base, outcome="timeout", requests=0),
                   dict(base, outcome="miss", requests=3)])
        self.assertEqual((r["miss"], r["no_valid_request"], r["missed_without_request"]), (2, 2, 1))
