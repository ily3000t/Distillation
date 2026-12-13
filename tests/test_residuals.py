import unittest

from scripts.audit_residuals import classify


class TailTest(unittest.TestCase):
    def test_descriptive_priority(self):
        self.assertEqual(classify([(True, True, -2)]), "queued")
        self.assertEqual(classify([(True, False, -2)]), "slow_brake")
        self.assertEqual(classify([(True, False, 0)]), "slow_other")
        self.assertEqual(classify([(True, True, -2), (False, False, 2)]), "moving")
        with self.assertRaises(ValueError):
            classify([])
