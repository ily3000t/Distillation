import unittest

import numpy as np

from weaving.observations import ACTIONS, DIM
from weaving.policies import action


class PolicyTest(unittest.TestCase):
    def test_both_directions_and_goal(self):
        for direction, target in [(1, 24), (-1, 34)]:
            state = np.zeros(DIM, dtype=np.float32)
            state[0], state[3], state[5], state[11], state[12] = .5, .5, direction, 1, 1
            self.assertEqual(ACTIONS[action("eager", state)], (2, direction))
            self.assertEqual(ACTIONS[action("late", state)], (2, 0))
            self.assertEqual(ACTIONS[action("gap", state)], (2, direction))
            state[target] = 1
            self.assertEqual(ACTIONS[action("gap", state)], (-2, 0))
            state[4] = .8
            self.assertEqual(ACTIONS[action("late", state)], (2, direction))
            state[6] = 1
            self.assertEqual(ACTIONS[action("eager", state)], (2, 0))
