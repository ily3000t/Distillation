import io
import json
import unittest
from unittest.mock import Mock

from weaving.capacity import candidates, capacity, choose_pair, extension_stream
from weaving.protocol import actor_parameters, scenarios, training_stream


class CapacityTest(unittest.TestCase):
    def test_teacher_can_be_smaller_and_no_gap_is_reportable(self):
        cfg = capacity()
        selected = {f"{name}-{seed}": dict(selected=dict(success=95, n=100, collision=0, mean_return=1))
                    for name in cfg["widths"] for seed in cfg["training_seeds"]}
        result = choose_pair(cfg, selected)
        self.assertEqual(result["teacher"], "small")
        self.assertIsNone(result["student"])
        for seed in cfg["training_seeds"]:
            selected[f"w16-{seed}"]["selected"]["success"] = 60
            selected[f"w32-{seed}"]["selected"]["success"] = 82
            selected[f"extended-{seed}"]["selected"]["success"] = 98
        result = choose_pair(cfg, selected)
        self.assertEqual((result["teacher"], result["student"]), ("extended", "w32"))

    def test_matched_windows(self):
        cfg = capacity()
        self.assertEqual(candidates(cfg, "teacher"), [16384, 32768, 49152, 65536])
        self.assertEqual(candidates(cfg, "extended"), [81920, 98304, 114688, 131072])
        for name in cfg["sweep"]["new_widths"]:
            self.assertEqual(candidates(cfg, name), candidates(cfg, "teacher"))
        self.assertEqual([actor_parameters(w) for w in (16, 32, 64)], [1145, 2793, 7625])
        self.assertEqual(len(scenarios(cfg, "validation")), 64)
        self.assertEqual(len(scenarios(cfg, "pilot")), 200)
        self.assertTrue(all(30100 <= seed <= 30149 for _, _, seed in scenarios(cfg, "pilot")))

    def test_resume_uses_next_traffic_seed(self):
        cfg = capacity()
        stream = training_stream(cfg, 22)
        profile, task, seed = next(stream)
        log = Mock()
        log.open.return_value = io.StringIO(json.dumps(dict(event="reset", profile=profile, task=task, seed=seed)))
        n, continued = extension_stream(cfg, 22, log)
        self.assertEqual(n, 1)
        self.assertEqual(next(continued), next(stream))
        log.open.return_value = io.StringIO(json.dumps(dict(event="reset", profile=profile, task=task, seed=seed+1)))
        with self.assertRaises(ValueError):
            extension_stream(cfg, 22, log)
