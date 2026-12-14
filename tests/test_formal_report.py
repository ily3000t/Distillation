import unittest

from scripts.report_formal import aggregate, effects
from scripts.formal_panel import join_config


class FormalReport(unittest.TestCase):
    def test_seed_balance_and_stages(self):
        r = dict(arm="terminated-64", panel="confirm", profile="hard", task="A", step=65536,
                 lane=90, weave=85, timeout=5, miss=15, collision=0, teleport=0, n=100, mean_return=1.)
        seeds = [11, 22, 33]
        group = [dict(r, seed=s, success=k, miss=95-k) for s, k in zip(seeds, (78, 80, 82))]
        table = aggregate(group, seeds)[0]
        self.assertEqual(table["sd_pp"], 2.)
        self.assertEqual(table["success_pct"], 80.)
        self.assertEqual(table["lane_pct"], 90.)
        for invalid in (group[:2], group+[group[0]], group[:2]+[dict(group[2], n=99)]):
            with self.assertRaises(ValueError):
                aggregate(invalid, seeds)

    def test_paired_sign_and_complete_contrasts(self):
        cfg = join_config()
        values = {(arm, 65536, s, t, p, task): arm == "terminated-64"
                  for arm in cfg["widths"] for s in cfg["training_seeds"]
                  for t in range(*cfg["panels"]["confirm"]) for p in cfg["profiles"] for task in cfg["tasks"]}
        table = effects(cfg, 65536, values)
        self.assertEqual(len(table), 75)
        check = {(r["left"], r["right"]): r for r in table if r["task"] == "all"}
        self.assertEqual(check["truncated-64", "terminated-64"]["delta_pp"], 100)
        self.assertEqual(check["terminated-64", "terminated-112"]["delta_pp"], -100)
        self.assertEqual(check["terminated-16", "terminated-64"]["gain"], 1200)
