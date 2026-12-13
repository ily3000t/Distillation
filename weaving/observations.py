"""Local sensing in continuous road coordinates. Only ego's own goal is exposed."""
import json

import libsumo as sim
import numpy as np

from .network import CONFIG, ROAD

CONTROL = json.loads((CONFIG / "control.json").read_text(encoding="utf-8"))
ACTIONS = tuple((a, delta) for a in CONTROL["accelerations"] for delta in CONTROL["lane_deltas"])
LANES = {"weave": 4, "up": 3, "down": 3, "entry": 1, "exit": 1}
DIM = 14 + 3 * 2 * 5


def coordinates(edge, lane, position, length):
    if edge == "up":
        return lane + 1, position - ROAD["upstream_m"]
    if edge == "entry":
        return 0, position - ROAD["ramp_m"]
    if edge == "weave":
        return lane, position
    return (lane + 1 if edge == "down" else 0), length + position


def allowed(edge, lane, delta, cooldown):
    return delta == 0 or (edge == "weave" and not cooldown and 0 <= lane + delta <= 3)


def observe(length, task, elapsed, cooldown, previous, *, sim=sim):
    v = sim.vehicle
    edge = v.getRoadID("ego")
    lane, x = coordinates(edge, v.getLaneIndex("ego"), v.getLanePosition("ego"), length)
    speed = v.getSpeed("ego")
    radius = CONTROL["sensor_m"]
    features = [
        speed / 35, v.getAcceleration("ego") / 10, lane / 3, (length - x) / 600,
        x / length, 1 if task == "A" else -1, float((lane > 0) == (task == "A")),
        elapsed / CONTROL["deadline_s"], cooldown / CONTROL["cooldown_steps"],
        previous[0] / 2, previous[1], float(allowed(edge, lane, 1, cooldown)),
        float(allowed(edge, lane, -1, cooldown)), v.getAllowedSpeed("ego") / 35,
    ]
    nearest = {}
    for road, count in LANES.items():
        if road in ("up", "entry") and x > radius:
            continue
        if road in ("down", "exit") and x < length - radius:
            continue
        for i in range(count):
            offset = coordinates(road, i, 0, length)[0] - lane
            if abs(offset) > 1:
                continue
            for car in sim.lane.getLastStepVehicleIDs(f"{road}_{i}"):
                if car == "ego":
                    continue
                dx = coordinates(road, i, v.getLanePosition(car), length)[1] - x
                key = (offset, dx >= 0)
                if abs(dx) <= radius and (key not in nearest or abs(dx) < nearest[key][0]):
                    nearest[key] = abs(dx), car
    ttc = 30.0
    for offset in (0, 1, -1):
        for front in (True, False):
            if (offset, front) not in nearest:
                features.extend([0.] * 5)
                continue
            distance, car = nearest[offset, front]
            gap = distance - v.getLength(car if front else "ego")
            dv = v.getSpeed(car) - speed
            signals = v.getSignals(car)
            features.extend([1., gap / radius, dv / 35, bool(signals & 2), bool(signals & 1)])
            closing = -dv if front else dv
            if offset == 0 and closing > 0:
                ttc = min(ttc, max(0., gap) / closing)
    return np.clip(np.asarray(features, dtype=np.float32), -1, 1), ttc
