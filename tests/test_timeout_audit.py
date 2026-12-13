import unittest

import numpy as np

from scripts.audit_timeout import probe


class RolloutTest(unittest.TestCase):
    def test_sign_and_termination(self):
        for v in (-5., 5.):
            rows = probe(np.zeros(44, np.float32), np.ones(44, np.float32), -8., .99, v, 11)
            self.assertAlmostEqual(rows[0]["target"], -8 + .99 * v, places=5)
            self.assertAlmostEqual(rows[1]["target"], -8, places=5)
