"""Bind the frozen stage 3.4 teacher and plain PPO control to the distillation protocol."""
import json
from pathlib import Path

from scripts.repro_common import sha256
from .capacity import capacity, choose_pair
from .demand import DEMAND
from .network import CONFIG, ROAD
from .observations import ACTIONS, CONTROL
from .protocol import fixed_config, scenarios


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def distill_config(smoke=False):
    cfg = capacity()
    spec = read(CONFIG / "distill.json")
    if cfg["splits"]["validation"][0] != spec["validation_start"]:
        raise ValueError("Validation must match the frozen PPO controls")
    start = spec["pilot_start"]
    if not (start >= cfg["splits"]["pilot"][0] + cfg["pilot"]["seeds_per_task"]
            and start + spec["pilot_seeds"] <= cfg["splits"]["pilot"][1]):
        raise ValueError("Distillation pilot must use fresh seeds")
    cfg["splits"]["pilot"][0] = start
    cfg["pilot"] = dict(profiles=spec["pilot_profiles"], seeds_per_task=spec["pilot_seeds"])
    teacher, student = spec["teacher"], spec["student"]
    cfg["widths"] = {teacher: cfg["widths"][teacher], student: cfg["widths"][student]}
    cfg["widths"].update({name: cfg["widths"][student] for name in spec["methods"]})
    cfg["distill"] = spec
    cfg["smoke"] = smoke
    if smoke:
        cfg["training_seeds"] = cfg["training_seeds"][:1]
        cfg["total_steps"] = 512
        cfg["checkpoint_every"] = 256
        cfg["ppo"]["n_steps"] = 256
        cfg["pilot"]["seeds_per_task"] = cfg["validation"]["seeds_per_task"] = 2
    if cfg["checkpoint_every"] % spec["distill_batch"] or cfg["total_steps"] % cfg["checkpoint_every"]:
        raise ValueError("Unaligned saving interval")
    if set(scenarios(cfg, "validation")) & set(scenarios(cfg, "pilot")):
        raise ValueError("Overlapping panels")
    return cfg


def inputs(evaluated: Path, cfg):
    meta = read(evaluated / "manifest.json")
    config, spec = meta["config"], cfg["distill"]
    if (config["stage"] != "capacity-evaluation" or "results" not in meta or
            config["protocol"] != fixed_config(capacity()) or config["road"] != ROAD or
            config["demand"] != DEMAND or config["control"] != CONTROL or
            config["actions"] != list(map(list, ACTIONS))):
        raise ValueError("Expected the verified full capacity experiment")
    for name in ("selection", "decision"):
        if sha256(evaluated / f"{name}.json") != meta[f"{name}_sha256"]:
            raise ValueError(f"Modified {name}")
    decision, selected = read(evaluated / "decision.json"), read(evaluated / "selection.json")
    if (decision != choose_pair(config["protocol"], selected) or
            any(decision[k] != spec[k] for k in ("teacher", "student"))):
        raise ValueError("Pair differs from the locked validation choice")
    base = evaluated.parent / config["base"]
    weights, controls = {}, {}
    for seed in cfg["training_seeds"]:
        for role in ("teacher", "student"):
            label = f"{spec[role]}-{seed}"
            record = selected[label]
            if (record["training_seed"] != seed or record["name"] != spec[role] or
                    sha256(evaluated / label / "actor.pt") != record["actor_sha256"]):
                raise ValueError(f"Invalid actor {label}")
            controls[label] = record
            if role == "teacher":
                path = base / label / f"ppo-{record['selected']['step']}.zip"
                if sha256(path) != record["checkpoint_sha256"]:
                    raise ValueError(f"Teacher checkpoint mismatch: {path}")
                weights[seed] = path
    return weights, controls, meta


def update_count(cfg, method):
    if cfg["distill"]["methods"][method].get("base", method) == "ppd":
        return cfg["total_steps"] // cfg["ppo"]["batch_size"] * cfg["ppo"]["n_epochs"]
    return cfg["total_steps"] // cfg["distill"]["distill_batch"] * cfg["distill"]["methods"][method]["repeats"]
