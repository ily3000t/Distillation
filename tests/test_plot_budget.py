import unittest

from scripts.plot_budget import index_curves, series


class BudgetFigure(unittest.TestCase):
    def test_incomplete_panel_and_inconsistent_rates(self):
        row = dict(arm="truncated-16", seed="11", panel="training", step="8192", profile="all",
                   task="all", n="2", success="1", timeout="1", miss="0", teleport="0", collision="0",
                   success_pct="50")
        with self.assertRaises(ValueError):
            index_curves([row, row])
        with self.assertRaises(ValueError):
            index_curves([dict(row, success_pct="100")])
        with self.assertRaisesRegex(ValueError, "32 observations"):
            series(index_curves([row]), "truncated-16", "training", ("all", "all"), "success_pct")
