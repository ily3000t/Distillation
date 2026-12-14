"""Formal finite-horizon protocol. Keep the archived budget runner reproducible."""
import json
from copy import deepcopy
from itertools import combinations

from .budget import plan
from .network import CONFIG
from .observations import ACTIONS, DIM
from .protocol import actor_parameters

SPEC = json.loads((CONFIG / "formal.json").read_text(encoding="utf-8"))
ORIGINAL = {"11": [100000, 200000], "22": [200000, 300000], "33": [300000, 400000]}


def check_ranges(cfg):
    ranges = cfg["training_ranges"]
    if any(ranges.get(k) != v for k, v in ORIGINAL.items()):
        raise ValueError("Historical traffic ranges must stay fixed")
    if any(str(s) not in ranges for s in cfg["training_seeds"]):
        raise ValueError("Register a traffic range for every new training seed")
    if len(set(cfg["training_seeds"])) != len(cfg["training_seeds"]):
        raise ValueError("Repeated training seed")
    for lo, hi in ranges.values():
        if not 0 <= lo < hi <= 2**31:
            raise ValueError("Invalid SUMO seed range")
    reserved = [r for k, r in cfg["splits"].items() if k != "train"]
    for (a, b), (c, d) in combinations(list(ranges.values()) + reserved, 2):
        if max(a, c) < min(b, d):
            raise ValueError("Overlapping traffic ranges")


def formal_plan(smoke=False, supplement=False):
    cfg = plan(smoke)
    mode = SPEC["timeout"]
    widths = SPEC["widths"]
    if (mode != "terminated" or DIM != 44 or len(ACTIONS) != 9
            or widths != cfg["arms"]["truncated"]
            or SPEC["supplement"] != [w for w in widths if w not in cfg["arms"][mode]]
            or not smoke and SPEC["primary_step"] != cfg["total_steps"]):
        raise ValueError("Unexpected finite-horizon design")
    cfg["arms"] = {mode: SPEC["supplement"] if supplement else widths}
    cfg["widths"] = {f"{mode}-{w}": w for w in cfg["arms"][mode]}
    cfg["actor_parameters"] = {name: actor_parameters(w) for name, w in cfg["widths"].items()}
    cfg["training_ranges"] = deepcopy(SPEC["training_ranges"])
    cfg["supplement"] = supplement
    check_ranges(cfg)
    return cfg


def learner_plan(cfg, seed):
    """A singleton view of the original stream avoids list-length-dependent strides."""
    check_ranges(cfg)
    if seed not in cfg["training_seeds"]:
        raise ValueError("Unknown training seed")
    local = deepcopy(cfg)
    local["training_seeds"] = [seed]
    if not cfg["smoke"]:
        local["splits"]["train"] = local["training_ranges"][str(seed)]
    return local
