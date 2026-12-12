import io
import json
import unittest
from unittest.mock import Mock

from weaving.capacity import candidates, capacity, extension_stream
from weaving.protocol import actor_parameters, scenarios, training_stream


class CapacityTest(unittest.TestCase):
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
