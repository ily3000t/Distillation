import os
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from weaving.demand import DEMAND, scenario, schedule, write_routes


class DemandTest(unittest.TestCase):
    def test_controlled_sweep(self):
        events = schedule(scenario("L200"), 7, 200)
        self.assertEqual(events, schedule(scenario("L600"), 7, 200))
        self.assertNotEqual(events, schedule(scenario("L200"), 8, 200))
        self.assertAlmostEqual(scenario("medium").weaving_ratio, (720 + 425) / 4100)
        with self.assertRaises(ValueError):
            scenario("L201")

    def test_hourly_demand(self):
        events = schedule(scenario("hard"), 100, 36000)
        counts = Counter(od for t, od, style in events)
        for od, expected in {"F1": 3360, "F2": 1440, "F3": 630, "F4": 70}.items():
            self.assertAlmostEqual(counts[od] / 10, expected, delta=expected * 0.12)

    def test_tasks_share_background(self):
        folder = Path("runs", "tests", str(os.getpid()))
        folder.mkdir(parents=True, exist_ok=True)
        events = []
        for task, od in (("A", "F3"), ("B", "F2")):
            path = folder / f"{task}.rou.xml"
            events.append(write_routes(path, scenario("hard"), task, 100, 200))
            vehicles = ET.parse(path).findall("vehicle")
            times = [float(v.get("depart")) for v in vehicles]
            self.assertEqual(times, sorted(times))
            ego, = (v for v in vehicles if v.get("id") == "ego")
            self.assertEqual(ego.get("route"), od)
            self.assertEqual(ego.get("departLane"), "0")
            self.assertEqual(float(ego.get("depart")), DEMAND["warmup_s"])
        self.assertEqual(*events)
