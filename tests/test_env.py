"""Integration fixtures. Only the event tests perturb normal traffic or timing."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import libsumo as sim
import numpy as np
from gymnasium.utils.env_checker import check_env

from weaving.demand import DEMAND
from weaving.env import WeavingEnv
from weaving.network import build_network
from weaving.observations import ACTIONS, CONTROL


class ClosedLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path("runs", "tests", str(os.getpid()), "env")
        build_network(cls.folder / "600", 600)

    def setUp(self):
        self.env = WeavingEnv(self.folder, profile="easy")
        self.addCleanup(self.env.close)
        empty = dict(DEMAND["profiles"]["easy"], main_per_lane=0, ramp=0)
        fixture = patch.dict(DEMAND["profiles"], empty=empty)
        fixture.start()
        self.addCleanup(fixture.stop)

    def rollout(self, action):
        history = []
        for _ in range(100):
            obs, reward, term, trunc, info = self.env.step(action)
            self.assertTrue(self.env.observation_space.contains(obs))
            self.assertAlmostEqual(sum(info["reward_parts"].values()), reward)
            history.append((obs.tobytes(), reward))
            if term or trunc:
                result = info["result"]
                self.assertEqual(trunc, result["outcome"] == "timeout")
                return history, result
        self.fail("Episode did not end")

    def test_gym_and_replay(self):
        check_env(self.env, skip_render_check=True)
        copies = []
        for _ in range(2):
            self.env.reset(seed=33)
            self.assertEqual(sim.vehicle.getLaneChangeMode("ego"), 512)
            self.assertEqual(sim.vehicle.getSpeedMode("ego"), 31)
            copies.append(self.rollout(ACTIONS.index((2, 0))))
        self.assertEqual(*copies)

    def test_goals_and_negative_control(self):
        for task, direction, destination in [("A", 1, "down"), ("B", -1, "exit")]:
            options = dict(profile="empty", task=task)
            self.env.reset(seed=42, options=options)
            _, _, _, _, info = self.env.step(ACTIONS.index((0, direction)))
            self.assertEqual(info["actual_delta"], direction)
            _, _, _, _, info = self.env.step(ACTIONS.index((0, -direction)))
            self.assertTrue(info["invalid"])
            _, result = self.rollout(ACTIONS.index((2, 0)))
            self.assertEqual(result["outcome"], "success")
            self.assertEqual(result["final_edge"], destination)
            self.assertGreaterEqual(sim.vehicle.getLanePosition("ego"), 50)
            self.env.reset(seed=42, options=options)
            _, result = self.rollout(ACTIONS.index((2, 0)))
            self.assertEqual(result["outcome"], "miss")

    def test_timeout(self):
        self.env.reset(seed=42, options=dict(profile="empty"))
        _, result = self.rollout(ACTIONS.index((-2, 0)))
        self.assertEqual(result["outcome"], "timeout")

    def test_collision(self):
        self.env.reset(seed=42, options={"task": "B"})
        car = next(name for name in sim.vehicle.getIDList()
                   if name.startswith("F1") and sim.vehicle.getRoadID(name) == "up")
        sim.vehicle.moveTo(car, "weave_1", sim.vehicle.getLanePosition("ego") + 2)
        sim.vehicle.setLaneChangeMode(car, 512)
        _, result = self.rollout(ACTIONS.index((2, 0)))
        self.assertEqual(result["outcome"], "collision")

    def test_teleport(self):
        options = CONTROL["sumo_options"].copy()
        options[options.index("--time-to-teleport") + 1] = "1"
        with patch.dict(CONTROL, sumo_options=options, miss_margin_m=-1):
            self.env.reset(seed=42, options=dict(profile="empty"))
            _, result = self.rollout(ACTIONS.index((2, 0)))
        self.assertEqual(result["outcome"], "teleport")

    def test_concurrent_env_guard(self):
        self.env.reset(seed=42)
        other = WeavingEnv(self.folder, profile="easy")
        with self.assertRaises(RuntimeError):
            other.reset(seed=43)
        other.close()
        self.assertTrue(sim.isLoaded())
