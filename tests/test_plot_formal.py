import unittest

from scripts.plot_formal import WIDTHS, index


class FormalFigure(unittest.TestCase):
    def test_requires_consistent_published_widths(self):
        rows = [dict(panel="training", arm=f"terminated-{w}", step="8192", profile="all", task="all",
                     n="3", success_pct="100") for w in WIDTHS]
        self.assertEqual(len(index(rows, "training", [8192])), 5)
        for bad in [rows[:-1], rows+rows, rows[:-1]+[dict(rows[-1], success_pct="120")]]:
            with self.assertRaises(ValueError):
                index(bad, "training", [8192])
