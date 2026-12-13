"""Single-connection TraCI adapter. Import only for interactive runs and parity tests."""
import os
import shutil
import time

from .env import DT


class TraCIBackend:
    def __init__(self, *, gui=False, settings=None):
        if os.getenv("LIBSUMO_AS_TRACI") or os.getenv("LIBTRACI_AS_TRACI"):
            raise RuntimeError("Unset LIBSUMO_AS_TRACI and LIBTRACI_AS_TRACI for socket replay")
        import traci
        self.api = traci
        self.binary = shutil.which("sumo-gui" if gui else "sumo")
        if not self.binary:
            raise FileNotFoundError("Add the SUMO bin directory to PATH")
        self.options = ["--start", "--quit-on-end"] if gui else []
        if settings:
            self.options.extend(["--gui-settings-file", str(settings)])
        self.speed = None

    def __getattr__(self, name):
        return getattr(self.api, name)

    def start(self, cmd):
        self.speed = None  # skip the approach at full speed
        self.api.start([self.binary, *cmd[1:], *self.options], numRetries=5)

    def play(self, speed):
        self.speed = speed
        self.last = time.monotonic()

    def simulationStep(self):
        if self.speed:
            time.sleep(max(0., self.last + DT / self.speed - time.monotonic()))
            self.last = time.monotonic()
        self.api.simulationStep()
