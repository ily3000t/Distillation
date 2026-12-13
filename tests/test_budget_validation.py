import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from scripts.budget_store import lines
from scripts.repro_common import write_json
from scripts.train_budget import source_hash
from scripts.validate_budget import log_metrics, match, panel_data, publish_status
from weaving.budget import grid, plan


class PairedValidation(unittest.TestCase):
    def test_live_status_reader(self):
        with patch("scripts.validate_budget.write_json", side_effect=[PermissionError, None]) as put:
            publish_status(Path("."), {"attempts": 0})
            self.assertEqual(put.call_count, 2)

    def test_source_hash_across_checkouts(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            path = Path(name) / "sample.py"
            path.write_bytes(b"v=1\n")
            digest = source_hash(path)
            path.write_bytes(b"v=1\r\n")
            self.assertEqual(source_hash(path), digest)
            path.write_bytes(b"v=2\r\n")
            self.assertNotEqual(source_hash(path), digest)

    def test_panel_identity_and_coverage(self):
        cfg = plan(True)
        rows = [dict(panel=p, profile=f, task=t, seed=s, outcome="not_started")
                for p, f, t, s in grid(cfg, 256)]
        stats, signatures = panel_data(cfg, 256, rows)
        self.assertEqual(len(stats), 8)
        self.assertEqual(stats["confirm/hard/B"]["not_started"], 2)
        match(signatures, panel_data(cfg, 512, rows)[1])
        rows[-1]["start_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "start conditions"):
            match(signatures, panel_data(cfg, 512, rows)[1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            panel_data(cfg, 256, rows[:-1])

    def test_tensorboard_rebuild(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
            folder = Path(name)
            lines(folder / "updates.jsonl", [dict(step=1024, approx_kl=.01)])
            write_json(folder / "metrics.json", {"all": {"success": .75}})
            for i in range(2):
                with SummaryWriter(name, purge_step=0) as writer:
                    log_metrics(writer, "models", folder, 8192)
            events = EventAccumulator(name).Reload()
            self.assertEqual([e.step for e in events.Scalars("ppo/approx_kl")], [1024])
            self.assertEqual([e.value for e in events.Scalars("models/all/success")], [.75])
