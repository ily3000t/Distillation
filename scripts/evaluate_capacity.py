"""Select each capacity on fresh validation seeds, then evaluate a locked paired panel."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.report_ppo import audit, read_rows
from scripts.repro_common import ROOT, sha256, write_json
from scripts.train_capacity import base_run
from weaving.capacity import candidates, choose_pair
from weaving.demand import scenario
from weaving.protocol import fixed_config

REFERENCES = ("eager", "gap")


def inputs(trained):
    meta = json.loads((trained / "manifest.json").read_text(encoding="utf-8"))
    config = meta["config"]
    if config["stage"] != "capacity-training" or "results" not in meta:
        raise ValueError("Missing or incomplete capacity training")
    base = trained.parent / config["base"]
    if sha256(base / "manifest.json") != config["base_manifest_sha256"]:
        raise ValueError("Base manifest changed")
    original, cfg = base_run(base)
    if fixed_config(cfg) != config["protocol"]:
        raise ValueError("Sweep configuration changed")
    sources = {}
    for name, seed in product(cfg["widths"], cfg["training_seeds"]):
        label = f"{name}-{seed}"
        if name in ("teacher", "small"):
            sources[label] = base
            continue
        result = meta["results"][label]
        steps = candidates(cfg, name)
        if result["steps"] != steps[-1]:
            raise ValueError(f"Unexpected budget for {label}")
        for step in steps:
            path = trained / label / f"ppo-{step}.zip"
            if sha256(path) != result["checkpoints"][path.name]:
                raise ValueError(f"Modified checkpoint: {path}")
        if name == cfg["sweep"]["extended"]:
            key = f"teacher-{seed}"
            expected = original["results"][key]["checkpoints"][f"ppo-{cfg['total_steps']}.zip"]
            if (result["checkpoint_sha256"] != expected or
                    sha256(base / key / "train.jsonl") != result["reset_log_sha256"]):
                raise ValueError("Continuation input mismatch")
        sources[label] = trained
    return sources, cfg, meta


def evaluate_window(job):
    from scripts.evaluate_weaving import select
    return select(job, candidates(job[2], job[3]))


def evaluate_policy(job):
    from scripts.evaluate_weaving import pilot
    return pilot(job)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if Path(args.trained).name != args.trained or args.workers < 1:
        parser.error("Supply a training run name and a positive worker count")
    trained = ROOT / "runs" / "weaving" / args.trained
    sources, cfg, meta = inputs(trained)
    config = dict(stage="capacity-evaluation", trained=args.trained, training_sha=meta["git_sha"],
                  training_manifest_sha256=sha256(trained / "manifest.json"),
                  base=meta["config"]["base"], base_sha=meta["config"]["base_sha"],
                  profiles={p: asdict(scenario(p)) for p in cfg["pilot"]["profiles"]},
                  protocol=fixed_config(cfg), workers=args.workers, references=REFERENCES, inference="greedy")
    folder, manifest = prepare(args.run, config)
    manifest["versions"].update({p: version(p) for p in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", manifest)
    jobs = [(folder, sources[f"{name}-{seed}"], cfg, name, seed)
            for name, seed in product(cfg["widths"], cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        selected = dict(pool.map(evaluate_window, jobs))
        expected = [(key, step) for key, entry in selected.items() for step in candidates(cfg, entry["name"])]
        validation = [r for key in selected for r in read_rows(folder / key / "validation.jsonl")]
        audit(validation, config["protocol"], "validation", expected)
        decision = choose_pair(cfg, selected)
        for key, data in (("selection", selected), ("decision", decision)):
            path = folder / f"{key}.json"
            write_json(path, data)
            manifest[key + "_sha256"] = sha256(path)
        write_json(folder / "manifest.json", manifest)
        print("Validation choices", decision["teacher"], decision["student"], flush=True)
        jobs = [(folder, cfg, label, selected.get(label)) for label in [*selected, *REFERENCES]]
        results = dict(pool.map(evaluate_policy, jobs))
    if any(list(item["simulator"]) != meta["versions"]["simulator"] for item in results.values()):
        raise ValueError("Inconsistent simulator versions")
    manifest["versions"]["simulator"] = meta["versions"]["simulator"]
    manifest["results"] = results
    write_json(folder / "manifest.json", manifest)
    print("Completed", folder)


if __name__ == "__main__":
    main()
