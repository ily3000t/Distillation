import os
import shutil
import unittest
from pathlib import Path

from weaving.env import WeavingEnv
from weaving.network import build_network
from weaving.policies import action
from weaving.traci_backend import TraCIBackend


@unittest.skipUnless(shutil.which("sumo"), "Install SUMO for socket parity")
class BackendParity(unittest.TestCase):
    def test_same_decisions_observations_rewards_and_end(self):
        folder = Path("runs/tests", str(os.getpid()), "traci")
        build_network(folder / "200", 200)

        def trace(env):
            try:
                obs, initial = env.reset(seed=30304)
                result = [initial, obs.tobytes()]
                while True:
                    a = action("gap", obs)
                    obs, reward, done, truncated, info = env.step(a)
                    result.append((a, obs.tobytes(), reward, done, truncated, info))
                    if done or truncated:
                        return result
            finally:
                env.close()

        self.assertEqual(trace(WeavingEnv(folder, "extreme", "B")),
                         trace(WeavingEnv(folder, "extreme", "B", simulator=TraCIBackend())))
