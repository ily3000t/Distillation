"""Single-threaded batch-one CPU timing, excluding SUMO and SB3 training code."""
import argparse
import json
import platform
import re
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.repro_common import ROOT, provenance, sha256, write_json
from weaving.deployment import load_actor
from weaving.observations import DIM


@torch.inference_mode()
def measure(models, cfg, seed):
    # Identical resident float32 inputs across policies. Alternate the order by block.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    inputs = [torch.rand(1, DIM, generator=generator) * 2 - 1
              for _ in range(max(cfg["warmup"], cfg["block_size"]))]
    for net in models.values():
        for state in inputs[:cfg["warmup"]]:
            net(state).argmax(dim=1).item()
    times = {k: [] for k in models}
    for block in range(cfg["blocks"]):
        order = list(models)
        if block % 2:
            order.reverse()
        for name in order:
            net = models[name]
            for state in inputs[:cfg["block_size"]]:
                start = perf_counter_ns()
                net(state).argmax(dim=1).item()
                end = perf_counter_ns()
                times[name].append(end - start)
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run):
        parser.error("Supply a fresh run name")
    folder = ROOT / "runs" / "weaving" / args.run
    manifest = json.loads((args.evaluated / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]["protocol"]
    path = args.evaluated / "selection.json"
    if "results" not in manifest or sha256(path) != manifest["selection_sha256"]:
        raise ValueError("Expected a complete evaluation and its original selected actors")
    selected = json.loads(path.read_text(encoding="utf-8"))
    seed = 707
    config = dict(stage="actor-latency", input_seed=seed, cpu=platform.processor(), device="cpu", threads=1,
                  latency=cfg["latency"], dtype="float32", shape=[1, DIM],
                  boundary="tensor to greedy action including argmax and item",
                  evaluation_sha=manifest["git_sha"], selection_sha256=sha256(path))
    meta = provenance(config, ["torch", "numpy", "libsumo", "gymnasium"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = {}
    for key, data in selected.items():
        actor_path = args.evaluated / key / "actor.pt"
        if sha256(actor_path) != data["actor_sha256"]:
            raise ValueError(f"Modified actor: {key}")
        models[key] = load_actor(actor_path, cfg["widths"][data["name"]])
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "manifest.json", meta)
    samples = measure(models, cfg["latency"], seed)
    write_json(folder / "nanoseconds.json", samples)
    results = {}
    for key, times in samples.items():
        data = selected[key]
        p50, p95 = np.percentile(times, [50, 95]) / 1000
        results[key] = dict(actor_bytes=data["actor_bytes"], parameters=data["parameters"],
                            sha256=data["actor_sha256"], p50_us=float(p50), p95_us=float(p95))
        print(key, data["parameters"], data["actor_bytes"], round(p50, 2), round(p95, 2))
    write_json(folder / "summary.json", results)


if __name__ == "__main__":
    main()
