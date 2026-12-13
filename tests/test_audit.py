import os
import unittest
from pathlib import Path

import numpy as np

from weaving.audit import AuditEnv, target_risk
from weaving.distillation import read
from weaving.env import WeavingEnv
from weaving.network import build_network, CONFIG
from weaving.observations import CONTROL, DIM
from weaving.policies import action


class EventTests(unittest.TestCase):
    def setUp(self):
        cfg = read(CONFIG / "audit.json")
        cfg["proxies"] = read(CONFIG / "exit_diagnosis.json")
        self.folder = Path("runs/tests", str(os.getpid()), "audit")
        self.env = AuditEnv(self.folder, cfg)
        self.addCleanup(self.env.close)

    def test_first_entry_and_boundary(self):
        e = self.env
        e.events_s, e.request = {}, 0
        e.goal, e.destination, e.length = "B", "exit", 200
        e.ticks = 100
        e._outcome("weave", 2, 150)
        self.assertFalse(e.events_s)
        e._outcome("weave", 0, 150)
        e.ticks = 200
        e._outcome("weave", 0, 175)
        e._outcome("exit", 0, 201)
        self.assertEqual(e.events_s, {"lane": 10, "0": 20})
        e.ticks = 450
        self.assertEqual(e._outcome("exit", 0, 250), "success")
        self.assertEqual(e.events_s["50"], 45)
        self.assertEqual(e._outcome("weave", 1, 196), "miss")

    def test_target_gaps(self):
        s = np.zeros(DIM, dtype=np.float32)
        self.assertEqual(target_risk(s, 3), ({}, False, False))
        s[34:37] = [1, .05, -.1]
        self.assertEqual(target_risk(s, 3)[1:], (True, False))
        s[36] = .1
        s[39:42] = [1, -.01, -.1]
        self.assertEqual(target_risk(s, 3)[1:], (False, True))

    def test_frozen_timeout_prefix_and_clipped_time(self):
        build_network(self.folder / "200", 200)
        ref = WeavingEnv(self.folder, "extreme", "B")
        try:
            ref.reset(seed=30304)
            while True:
                _, _, end, trunc, info = ref.step(1)
                if end or trunc:
                    break
            self.assertTrue(trunc)
        finally:
            ref.close()
        times = []
        def brake(x):
            times.append(x[7])
            return 1
        row = self.env.replay(brake, "extreme", "B", 30304)
        for k, v in info["result"].items():
            self.assertEqual(row["original"][k], v)
        self.assertEqual(row["rewards"]["timeout"], -8)
        self.assertGreater(len(times), 90)
        self.assertTrue(all(t == 1 for t in times[90:]))
        self.assertEqual(CONTROL["deadline_s"], 45)

    def test_both_tasks(self):
        build_network(self.folder / "200", 200)
        for task in "AB":
            row = self.env.replay(lambda x: action("gap", x), "extreme", task, 30304)
            self.assertAlmostEqual(sum(row["rewards"].values()), row["original"]["total_reward"])
            self.assertGreater(row["counts"]["pre"], 0)
