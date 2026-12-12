"""Predeclared extension budget and capacity sweep, independent of pilot outcomes."""
import json

from .network import CONFIG
from .protocol import protocol, training_stream


def capacity(smoke=False):
    cfg = protocol(smoke)
    sweep = json.loads((CONFIG / "capacity.json").read_text(encoding="utf-8"))
    cfg["sweep"] = sweep
    cfg["widths"].update(sweep["new_widths"])
    cfg["widths"][sweep["extended"]] = cfg["widths"]["teacher"]
    for split in ("validation", "pilot"):
        if not smoke:
            start, stop = cfg["splits"][split]
            new_start = sweep[split + "_start"]
            if not start + cfg[split]["seeds_per_task"] <= new_start <= stop - sweep[split]["seeds_per_task"]:
                raise ValueError("Cannot isolate the new panel")
            cfg["splits"][split] = [new_start, stop]
        cfg[split] = dict(sweep[split])
        if smoke:
            cfg[split]["seeds_per_task"] = 2
    return cfg


def candidates(cfg, name):
    if name not in cfg["widths"]:
        raise ValueError(name)
    start = cfg["total_steps"] if name == cfg["sweep"]["extended"] else 0
    interval = cfg["checkpoint_every"]
    return list(range(start + interval, start + cfg["total_steps"] + 1, interval))


def extension_stream(cfg, seed, log):
    """Check every source reset, then start a fresh episode at the next unused traffic seed."""
    stream = training_stream(cfg, seed)
    count = 0
    with log.open(encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            if entry.get("event") != "reset":
                continue
            if (entry["profile"], entry["task"], entry["seed"]) != next(stream):
                raise ValueError("Source reset sequence differs from protocol")
            count += 1
    if not count:
        raise ValueError("Missing source resets")
    return count, stream
