"""Single-thread batch-one greedy inference over the fifteen final terminated actors."""
import argparse
import platform
from itertools import product

import numpy as np
import torch

from scripts.benchmark_actors import measure
from scripts.budget_store import point, read, verify
from scripts.formal_panel import sources
from scripts.report_capacity import write_table
from scripts.repro_common import provenance, sha256, write_json
from scripts.train_budget import run_dir
from weaving.deployment import load_actor
from weaving.formal import SPEC, formal_plan
from weaving.observations import DIM
from weaving.protocol import actor_parameters, protocol


def group_metrics(nets, timings, cfg):
    result = []
    base = actor_parameters(112)
    for width in SPEC["widths"]:
        keys = [f"terminated-{width}-{s}" for s in cfg["training_seeds"]]
        params = {sum(t.numel() for t in nets[k].parameters()) for k in keys}
        sizes = {sum(t.numel()*t.element_size() for t in nets[k].parameters()) for k in keys}
        n = actor_parameters(width)
        if params != {n} or sizes != {n * 4}:
            raise ValueError("Different actor geometry or precision")
        times = np.asarray([timings[k] for k in keys], dtype=float)/1000
        p50, p95 = np.percentile(times, [50, 95])
        result.append(dict(width=width, params=n, weight_bytes=n*4, ratio_112=round(base/n, 4),
                           samples=times.size, median_us=round(p50, 3), p95_us=round(p95, 3),
                           **{f"median_{s}_us": round(np.median(t), 3)
                              for s, t in zip(cfg["training_seeds"], times)}))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ref, folder = sources(run_dir(args.run))
    cfg, out = formal_plan(), run_dir(args.out)
    step, latency, seed = SPEC["primary_step"], protocol()["latency"], 707
    if read(folder / "status.json")["paired_through"] < step:
        raise ValueError("Wait for final validation before timing")
    settings = dict(protocol=cfg, step=step, input_seed=seed, cpu=platform.processor(), device="cpu",
                    shape=[1, DIM], threads=1, dtype="float32", latency=latency,
                    boundary="tensor to greedy action including argmax and item",
                    manifests={d.name: sha256(d / "manifest.json") for d in (ref, folder)})
    report = provenance(settings, ["torch", "numpy", "libsumo", "gymnasium"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nets, hashes = {}, {}
    for s, width in product(cfg["training_seeds"], SPEC["widths"]):
        directory = folder if width in SPEC["supplement"] else ref
        label = f"terminated-{width}-{s}"
        path = point(directory, "models", label, step)
        hashes[label] = verify(path, label=label, step=step)["files"]["actor.pt"]
        nets[label] = load_actor(path / "actor.pt", width)
    out.mkdir()
    report["actors"] = hashes
    write_json(out / "manifest.json", report)
    samples = measure(nets, latency, seed)
    write_json(out / "nanoseconds.json", samples)
    table = group_metrics(nets, samples, cfg)
    write_table(out / "latency.csv", table)
    report["files"] = {f: sha256(out / f) for f in ("latency.csv", "nanoseconds.json")}
    write_json(out / "manifest.json", report)
    for r in table:
        print(r["width"], r["params"], r["samples"], r["median_us"], r["p95_us"])


if __name__ == "__main__":
    main()
