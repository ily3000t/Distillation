"""Stage 4.3.2–3. Fixed training budgets and disjoint development panels."""
import json
from itertools import product

from .network import CONFIG
from .protocol import actor_parameters, protocol


def plan(smoke=False):
    cfg = protocol(smoke)
    spec = json.loads((CONFIG / "budget.json").read_text(encoding="utf-8"))
    short = spec.pop("smoke")
    if smoke:
        spec.update(short)
    for key in ("validation", "pilot", "selection", "latency"):
        del cfg[key]
    cfg.update(spec)
    cfg["total_steps"] = cfg["budgets"][-1]
    cfg["widths"] = {f"{mode}-{w}": w for mode, widths in cfg["arms"].items() for w in widths}
    cfg["actor_parameters"] = {k: actor_parameters(w) for k, w in cfg["widths"].items()}
    check_plan(cfg)
    return cfg


def check_plan(cfg):
    every = cfg["checkpoint_every"]
    budgets = cfg["budgets"]
    if (every <= 0 or every % cfg["ppo"]["n_steps"] or sorted(set(budgets)) != budgets
            or any(n <= 0 or n % every for n in budgets)):
        raise ValueError("All budgets must end at an optimizer and checkpoint boundary")
    low, high = cfg["splits"]["smoke" if cfg["smoke"] else "validation"]
    if cfg["smoke"]:
        low += 1000  # reserve smoke traffic for training
    seen = set()
    for panel in ("dense", "confirm"):
        a, b = cfg["panels"][panel]
        if not low <= a < b <= high or seen.intersection(range(a, b)):
            raise ValueError("Development panels must be disjoint and within their split")
        seen.update(range(a, b))


def drivers(cfg):
    return {f"{arm}-{seed}": (arm.split("-")[0], width, seed)
            for arm, width in cfg["widths"].items() for seed in cfg["training_seeds"]}


def grid(cfg, step):
    for panel, bounds in cfg["panels"].items():
        extra = step > cfg["total_steps"] and step % cfg["budgets"][0] == 0
        if panel == "dense" or step in cfg["budgets"] or extra:
            yield from product([panel], cfg["profiles"], cfg["tasks"], range(*bounds))


def metrics(rows):
    valid = [r for r in rows if r["outcome"] != "not_started"]
    n = len(valid)
    result = dict(attempts=len(rows), valid=n, not_started=len(rows)-n)
    if n:
        for outcome in ("success", "miss", "timeout", "collision", "teleport"):
            result[outcome] = sum(r["outcome"] == outcome for r in valid) / n
        for key in ("lane", "weave", "total_reward", "seconds", "min_ttc_s", "harsh_brake_steps",
                    "invalid", "unfulfilled", "requests", "changes", "mean_abs_jerk"):
            result[key] = sum(r[key] for r in valid) / n
        adjacent = sum(r["adjacent"] for r in valid)
        result["adjacent_decisions"] = adjacent
        if adjacent:
            result["target_conflict"] = sum(r["conflicts"] for r in valid) / adjacent
    return result
