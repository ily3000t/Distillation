import math
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from weaving.network import ROAD, build_network


class NetworkTest(unittest.TestCase):
    def test_all_lengths(self):
        for length in ROAD["lengths_m"]:
            with self.subTest(length=length):
                folder = Path("runs", "tests", str(os.getpid()), str(length))
                net = ET.parse(build_network(folder, length))
                lanes = {lane.get("id"): lane for lane in net.findall("edge/lane")}
                self.assertEqual(len(lanes), 12)
                for name, lane in lanes.items():
                    edge = name.split("_")[0]
                    meters, speed = {"weave": (length, 100), "up": (800, 100),
                                     "down": (500, 100), "entry": (300, 60),
                                     "exit": (300, 60)}[edge]
                    self.assertEqual(float(lane.get("length")), meters)
                    self.assertEqual(float(lane.get("width")), 3.5)
                    self.assertAlmostEqual(float(lane.get("speed")), speed / 3.6, places=2)
                pairs = {(c.get("from") + "_" + c.get("fromLane"),
                          c.get("to") + "_" + c.get("toLane"))
                         for c in net.findall("connection")}
                expected = {("entry_0", "weave_0"), ("weave_0", "exit_0")}
                for i in range(3):
                    expected.add((f"up_{i}", f"weave_{i + 1}"))
                    expected.add((f"weave_{i + 1}", f"down_{i}"))
                self.assertEqual(pairs, expected)

                def point(name, index):
                    return tuple(map(float, lanes[name].get("shape").split()[index].split(",")))

                for src, dst in pairs:
                    self.assertLess(math.dist(point(src, -1), point(dst, 0)), 0.5)
                self.assertLess(point("weave_0", 0)[1], point("weave_1", 0)[1])
