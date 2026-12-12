"""Diagnostic policies use the same 44 numbers available to a learned policy."""
from .observations import ACTIONS, CONTROL

POLICIES = ("eager", "gap", "late", "hold")


def action(name, state):
    if name not in POLICIES:
        raise ValueError(name)
    direction = 1 if state[5] > 0 else -1
    can_request = bool(state[11 if direction > 0 else 12])
    change = can_request and not state[6] and name != "hold"
    acceleration = 2
    if change and name == "late":
        change = state[4] >= 0.7
    if change and name == "gap":
        start = 24 if direction > 0 else 34
        front, back = state[start:start+5], state[start+5:start+10]
        speed = state[0] * 35
        radius = CONTROL["sensor_m"]
        short_front = front[0] and front[1] * radius < 3 + 0.9 * speed + max(0, -front[2] * 35)
        short_back = back[0] and back[1] * radius < 3 + 0.8 * speed + max(0, back[2] * 35)
        if short_front:
            acceleration = -2
        # Try even marginal gaps near the end, subject to SUMO safety constraints.
        change = state[3] * 600 < 80 or not (short_front or short_back)
    return ACTIONS.index((acceleration, direction if change else 0))
