import unittest
from itertools import product

from scripts.diagnose_exit import combine
from weaving.observations import ACTIONS


class ComponentTest(unittest.TestCase):
    def test_replace_only_one_command(self):
        for i, j in product(range(len(ACTIONS)), repeat=2):
            a, d = ACTIONS[i]
            b, e = ACTIONS[j]
            self.assertEqual(ACTIONS[combine(i, j, "acceleration")], (b, d))
            self.assertEqual(ACTIONS[combine(i, j, "lane")], (a, e))
        with self.assertRaises(ValueError):
            combine(0, 0, "unknown")
