"""Fixed pilot protocol for SUMO PPO and later student comparisons."""
import json
import random
from copy import deepcopy
from itertools import combinations, product

from .network import CONFIG
from .observations import ACTIONS, DIM


def actor_parameters(width):
    return (DIM + 1) * width + (width + 1) * (width + len(ACTIONS))


def protocol(smoke=False):
    cfg = json.loads((CONFIG / "ppo.json").read_text(encoding="utf-8"))
    cfg["smoke"] = smoke
    if smoke:
        cfg["training_seeds"] = cfg["training_seeds"][:1]
        cfg["total_steps"] = 512
        cfg["checkpoint_every"] = 256
        cfg["ppo"].update(n_steps=256, n_epochs=2)
        cfg["validation"]["seeds_per_task"] = 2
        cfg["pilot"]["seeds_per_task"] = 2
    for a, b in combinations(cfg["splits"].values(), 2):
        if max(a[0], b[0]) < min(a[1], b[1]):
            raise ValueError("Overlapping seed splits")
    if (cfg["total_steps"] % cfg["checkpoint_every"] or
            cfg["checkpoint_every"] % cfg["ppo"]["n_steps"] or
            cfg["ppo"]["n_steps"] % cfg["ppo"]["batch_size"]):
        raise ValueError("Incompatible rollout, checkpoint or minibatch sizes")
    return cfg


def scenarios(cfg, split):
    if split not in ("validation", "pilot"):
        raise ValueError("Only validation and pilot may be opened during this phase")
    start, stop = cfg["splits"][split]
    if cfg["smoke"]:
        start = cfg["splits"]["smoke"][0] + (1000 if split == "validation" else 2000)
        stop = start + 1000
    n = cfg[split]["seeds_per_task"]
    if start + n > stop:
        raise ValueError("Seed split exhausted")
    return list(product(cfg[split]["profiles"], cfg["tasks"], range(start, start + n)))


def training_stream(cfg, training_seed):
    """Model-independent prefix stream. A block balances the two tasks exactly."""
    i = cfg["training_seeds"].index(training_seed)
    lo, hi = cfg["splits"]["train"]
    stride = (hi - lo) // len(cfg["training_seeds"])
    if cfg["smoke"]:
        lo, stride = cfg["splits"]["smoke"][0], 1000
    rng = random.Random(training_seed)
    block = list(product(cfg["train_profiles"], cfg["tasks"]))
    first = lo + stride * i
    for index in range(stride):
        if index % len(block) == 0:
            rng.shuffle(block)
        profile, task = block[index % len(block)]
        yield profile, task, first + index
    raise RuntimeError("Exhausted the training seed partition")


def fixed_config(cfg):
    """Include resolved evaluation grids and exact model sizes in manifests."""
    out = deepcopy(cfg)
    out["actor_parameters"] = {k: actor_parameters(w) for k, w in cfg["widths"].items()}
    for name in ("validation", "pilot"):
        out[name]["seeds"] = sorted({seed for _, _, seed in scenarios(cfg, name)})
    return out
