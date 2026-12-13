import unittest
from contextlib import redirect_stderr
from io import StringIO

from scripts.visualize_weaving import arguments
from scripts.weaving_replay import actor_metadata, controller


class ViewerTest(unittest.TestCase):
    def test_defaults_and_rules(self):
        a = arguments([])
        self.assertEqual((a.model, a.train_seed, a.traffic_seed, a.profile, a.task, a.track),
                         ("ppd", 11, 30304, "extreme", "B", True))
        self.assertFalse(arguments(["--no-track"]).track)
        self.assertTrue(callable(controller(None, actor_metadata(None, "gap", 11))))

    def test_invalid_options(self):
        for opts in (["--speed", "nan"], ["--speed", "0"], ["--headless", "--snapshot"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                arguments(opts)
