"""Development-only exit probes, using the same 44 features as the deployed policies."""
from itertools import product

from .distillation import distill_config, read
from .network import CONFIG
from .observations import ACTIONS, CONTROL


def protocol(smoke=False):
    cfg = distill_config()
    spec = read(CONFIG / "exit_diagnosis.json")
    start, n = ((spec["smoke_start"], spec["smoke_seeds"]) if smoke else
                (spec["validation_start"], spec["traffic_seeds"]))
    lo, hi = cfg["splits"]["smoke" if smoke else "validation"]
    used_until = lo + (2002 if smoke else cfg["validation"]["seeds_per_task"])
    if not (n > 0 and used_until <= start and start + n <= hi):
        raise ValueError("Expected new traffic in the assigned development partition")
    seeds = cfg["training_seeds"][:1] if smoke else cfg["training_seeds"]
    names = [cfg["distill"]["teacher"], cfg["distill"]["student"], *spec["drivers"]]
    return dict(spec, smoke=smoke, seeds=list(range(start, start + n)), training_seeds=seeds,
                teacher=names[0], widths={k: cfg["widths"][k] for k in names},
                labels=[f"{name}-{s}" for name, s in product(names, seeds)] + ["gap"])


def probes(spec):
    return product(spec["references"], spec["phases"], spec["durations"])


def effective(action, state):
    """Ignore an impossible lateral request, preserving its longitudinal command."""
    acceleration, delta = ACTIONS[action]
    if delta and not state[11 if delta > 0 else 12]:
        delta = 0
    return acceleration, delta


def gap_open(state, spec):
    """Gap policy's geometric criterion before its late-request override, not SUMO permission."""
    left = state[5] > 0
    if state[6] or not state[11 if left else 12]:
        return False
    start = 24 if left else 34
    v = state[0] * 35
    rule = spec["gap_proxy"]
    for idx, sign, side in ((start, -1, "front_s"), (start + 5, 1, "rear_s")):
        present, gap, dv = state[idx:idx+3]
        threshold = rule["offset_m"] + rule[side] * v + rule["closing_s"] * max(0, sign * dv * 35)
        if present and gap * CONTROL["sensor_m"] < threshold:
            return False
    return True


def motion(state, spec):
    """Sampled slow travel and slow travel with a nearby slow leader."""
    speed = state[0] * 35
    slow = speed < spec["slow_mps"]
    queued = (slow and state[14] and state[15] * CONTROL["sensor_m"] <= spec["queue_leader_m"]
              and speed + state[16] * 35 < spec["slow_mps"])
    return bool(slow), bool(queued)


def first_conflicts(trace, spec):
    """First different executable request in each phase, decided on the unmodified driver."""
    triggers = {}
    for i, step in enumerate(trace):
        for ref in spec["references"]:
            if step[ref]["different"]:
                triggers.setdefault((ref, step["phase"]), i)
    return triggers


def intervening(index, trigger, phase, current, duration):
    return (trigger is not None and index >= trigger and phase == current and
            (duration == "phase" or index == trigger))
