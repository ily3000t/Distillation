import unittest

from weaving.observations import ACTIONS, allowed, coordinates


class SensorTest(unittest.TestCase):
    def test_continuous_coordinates(self):
        self.assertEqual(coordinates("entry", 0, 300, 400), (0, 0))
        self.assertEqual(coordinates("up", 0, 800, 400), (1, 0))
        self.assertEqual(coordinates("weave", 1, 400, 400), (1, 400))
        self.assertEqual(coordinates("exit", 0, 0, 400), (0, 400))
        self.assertEqual(coordinates("down", 0, 0, 400), (1, 400))

    def test_lane_requests(self):
        self.assertEqual(len(set(ACTIONS)), 9)
        self.assertFalse(allowed("weave", 0, -1, 0))
        self.assertFalse(allowed("weave", 3, 1, 0))
        self.assertFalse(allowed("weave", 0, 1, 1))
        self.assertFalse(allowed("exit", 0, 1, 0))
        self.assertTrue(allowed("weave", 1, -1, 0))
        self.assertTrue(allowed("down", 0, 0, 1))
