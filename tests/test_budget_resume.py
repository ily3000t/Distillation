import tempfile
import unittest
from pathlib import Path

from stable_baselines3 import PPO

from scripts.budget_learner import train
from scripts.budget_store import completed, point, publish, read, verify
from scripts.replay_timeout_control import check
from weaving.budget import plan
from weaving.demand import scenario
from weaving.network import build_network


class ResumeTests(unittest.TestCase):
    def test_atomic_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as path:
            folder = Path(path)
            dest = point(folder, "models", "test", 256)
            with self.assertRaises(RuntimeError):
                with publish(dest):
                    raise RuntimeError("interrupted")
            self.assertEqual(completed(folder, "models", "test", 256), [])
            with publish(dest, label="test", step=256) as tmp:
                (tmp / "actor.pt").write_bytes(b"abc")
            verify(dest, label="test", step=256)
            (dest / "actor.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                verify(dest)

    def test_mid_episode_resume(self):
        cfg = plan(True)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as path:
            for name in ("one", "split"):
                folder = Path(path) / name
                for length in {scenario(p).length for p in cfg["train_profiles"]}:
                    build_network(folder / str(length), length)
            for label in ("truncated-16-11", "terminated-112-11"):
                one, split = (Path(path) / n for n in ("one", "split"))
                train(one, cfg, label, 512)
                train(split, cfg, label, 256)
                first = point(split, "models", label, 256)
                self.assertTrue(read(first / "state.json")["episode"]["actions"])
                train(split, cfg, label, 512)
                a, b = [point(d, "models", label, 512) for d in (one, split)]
                for filename in ("episodes.jsonl", "updates.jsonl", "metrics.json", "state.json"):
                    self.assertEqual((a / filename).read_bytes(), (b / filename).read_bytes(), filename)
                left, right = [PPO.load(d / "ppo.zip", device="cpu") for d in (a, b)]
                check(left.policy.state_dict(), right.policy.state_dict())
                check(left.policy.optimizer.state_dict(), right.policy.optimizer.state_dict())
