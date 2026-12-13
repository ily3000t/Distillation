import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.train_timeout import FiniteTrainingEnv, TrainingEnv, paired_prefix
from weaving.network import build_network


class FiniteTests(unittest.TestCase):
    def test_only_termination_changes(self):
        folder = Path("runs/tests", str(os.getpid()), "finite")
        build_network(folder / "200", 200)
        results = []
        for cls in (TrainingEnv, FiniteTrainingEnv):
            log = io.StringIO()
            env = cls(folder, iter([("extreme", "B", 30304)]), log)
            try:
                obs, _ = env.reset()
                trace = [obs.tobytes()]
                while True:
                    obs, reward, term, trunc, info = env.step(1)
                    trace.append((obs.tobytes(), reward, info))
                    if term or trunc:
                        self.assertEqual((term, trunc), (cls == FiniteTrainingEnv, cls == TrainingEnv))
                        self.assertEqual(info["result"]["outcome"], "timeout")
                        results.append((trace, log.getvalue()))
                        break
            finally:
                env.close()
        self.assertEqual(*results)

    def test_unchanged_success(self):
        obj = (None, 10., True, False, {"result": {"outcome": "success"}})
        with patch.object(TrainingEnv, "step", return_value=obj):
            self.assertEqual(FiniteTrainingEnv(".", iter([]), io.StringIO()).step(1), obj)

    def test_prefix_divergence(self):
        class Log:
            def __init__(self, text):
                self.text = text

            def open(self, **kwargs):
                return io.StringIO(self.text)

        t = '{"event":"end","outcome":"timeout"}\n'
        self.assertEqual(paired_prefix(Log(t+"a"), Log(t+"b")), 1)
        with self.assertRaises(ValueError):
            paired_prefix(Log(t), Log('{"event":"reset"}'))
