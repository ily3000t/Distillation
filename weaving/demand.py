"""Generate the entire exogenous arrival schedule before each episode."""
import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

from .network import CONFIG, ROAD

DEMAND = json.loads((CONFIG / "demand.json").read_text(encoding="utf-8"))
ROUTES = {"F1": "up weave down", "F2": "up weave exit",
          "F3": "entry weave down", "F4": "entry weave exit"}
TASKS = {"A": "F3", "B": "F2"}


@dataclass(frozen=True)
class Scenario:
    length: int
    main_per_lane: int
    ramp: int
    exit_fraction: float
    merge_fraction: float
    mix: str

    def __post_init__(self):
        if self.length not in ROAD["lengths_m"] or self.mix not in DEMAND["mixtures"]:
            raise ValueError(self)
        if min(self.main_per_lane, self.ramp) < 0 or not all(
                0 <= p <= 1 for p in (self.exit_fraction, self.merge_fraction)):
            raise ValueError(self)

    @property
    def weaving_ratio(self):
        main = 3 * self.main_per_lane
        return ((main * self.exit_fraction + self.ramp * self.merge_fraction)
                / max(1, main + self.ramp))


def scenario(name):
    if name.startswith("L"):
        return replace(scenario("sweep"), length=int(name[1:]))
    return Scenario(**DEMAND["profiles"][name])


def schedule(case, seed, horizon):
    rng = random.Random(seed)
    styles = tuple(DEMAND["styles"])
    weights = DEMAND["mixtures"][case.mix]
    events = []
    for rate, fraction, crossing, other in (
            (3 * case.main_per_lane, case.exit_fraction, "F2", "F1"),
            (case.ramp, case.merge_fraction, "F3", "F4")):
        if rate == 0:
            continue
        # Shifted exponential, with the same mean as the specified arrival rate.
        mean = 3600 / rate
        minimum = mean * 0.45
        t = rng.random() * mean
        while t < horizon:
            od = crossing if rng.random() < fraction else other
            events.append((round(t, 1), od, rng.choices(styles, weights)[0]))
            t += minimum + rng.expovariate(1 / (mean - minimum))
    return sorted(events)


def write_routes(path, case, task, seed, horizon):
    root = ET.Element("routes")
    for name, params in {**DEMAND["styles"], "controlled": {"speedFactor": 1}}.items():
        ET.SubElement(root, "vType", id=name, carFollowModel="Krauss",
                      laneChangeModel="LC2013", length="5", speedDev="0",
                      sigma="0" if name == "controlled" else "0.4",
                      **{key: str(value) for key, value in params.items()})
    for name, edges in ROUTES.items():
        ET.SubElement(root, "route", id=name, edges=edges)
    events = schedule(case, seed, horizon)
    ego = (DEMAND["warmup_s"], TASKS[task], "controlled")
    for i, (t, od, style) in enumerate(sorted([*events, ego])):
        controlled = style == "controlled"
        ET.SubElement(root, "vehicle", id="ego" if controlled else f"{od}_{i}",
                      type=style, route=od, depart=str(t), departSpeed="max",
                      departLane="0" if controlled or od in ("F3", "F4") else "free")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return events
