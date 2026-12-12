import os
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from weaving.deployment import extract, greedy, load_actor
from weaving.env import WeavingEnv
from weaving.observations import DIM
from weaving.protocol import actor_parameters


class DeploymentTest(unittest.TestCase):
    def test_saved_actor_matches_sb3(self):
        directory = Path("runs", "tests", str(os.getpid()))
        directory.mkdir(parents=True, exist_ok=True)
        for width in (112, 256):
            model = PPO("MlpPolicy", WeavingEnv(directory), device="cpu", seed=123,
                        policy_kwargs=dict(net_arch=[width, width]))
            net = extract(model)
            path = directory / "actor.pt"
            torch.save(net.state_dict(), path)
            copy = load_actor(path, width)
            self.assertEqual(sum(p.numel() for p in copy.parameters()), actor_parameters(width))
            self.assertFalse(any(p.requires_grad for p in copy.parameters()))
            for state in np.random.default_rng(42).uniform(-1, 1, (16, DIM)).astype("float32"):
                self.assertEqual(greedy(copy, state), int(model.predict(state, deterministic=True)[0]))
