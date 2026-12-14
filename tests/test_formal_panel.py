import unittest

from scripts.formal_panel import join_config, paired_prefix
from weaving.budget import drivers


class FormalPanel(unittest.TestCase):
    def test_complete_widths(self):
        cfg = join_config()
        self.assertEqual(cfg["arms"]["terminated"], [16, 32, 64, 112, 256])
        self.assertEqual(len(drivers(cfg)), 30)

    def test_only_bootstrap_may_differ_at_first_timeout(self):
        first = dict(outcome="success", trace="start")
        a = dict(outcome="timeout", bootstrap=2.25, step=154, trace="same")
        b = dict(a, bootstrap=0)
        self.assertEqual(paired_prefix([first, a, {}], [first, b]), dict(episodes=2, first_timeout_step=154))
        for bad in (dict(b, trace="changed"), a):
            with self.assertRaises(ValueError):
                paired_prefix([first, a], [first, bad])
        with self.assertRaises(ValueError):
            paired_prefix([first], [])
