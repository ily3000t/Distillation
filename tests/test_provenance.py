import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.repro_common import provenance


class ProvenanceTest(unittest.TestCase):
    @patch("scripts.repro_common.platform.platform", new=lambda: "test platform")
    def test_preserve_module_and_script_invocation(self):
        for argv in (["python", "-m", "scripts.calibrate_weaving", "--run", "example"],
                     ["python", "scripts/repro_hopper.py", "--run", "example"]):
            with patch.object(sys, "orig_argv", argv), patch.object(
                    subprocess, "check_output", side_effect=["", "abc123"]):
                data = provenance({}, [])
            self.assertEqual(data["command"], subprocess.list2cmdline([sys.executable, *argv[1:]]))
