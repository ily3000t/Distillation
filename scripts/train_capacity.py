"""Train nine narrower PPOs and extend the three original 256-wide PPOs."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, sha256, write_json
from weaving.capacity import candidates, capacity, extension_stream
from weaving.demand import DEMAND, scenario
from weaving.network import ROAD
from weaving.observations import ACTIONS, CONTROL
from weaving.protocol import fixed_config, protocol


def base_run(base):
    original = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    config = original["config"]
    if config["stage"] != "ppo-training" or "results" not in original:
        raise ValueError("Expected a completed stage 3.1-3.3 run")
    smoke = config["protocol"]["smoke"]
    if (config["protocol"] != fixed_config(protocol(smoke)) or config["demand"] != DEMAND
            or config["road"] != ROAD or config["control"] != CONTROL
            or config["actions"] != list(map(list, ACTIONS))):
        raise ValueError("Base protocol drift")
    cfg = capacity(smoke)
    for name, seed in product(("teacher", "small"), cfg["training_seeds"]):
        label = f"{name}-{seed}"
        result = original["results"][label]
        for step in candidates(cfg, name):
            path = base / label / f"ppo-{step}.zip"
            if result["steps"] != cfg["total_steps"] or sha256(path) != result["checkpoints"][path.name]:
                raise ValueError(f"Invalid base weights: {path}")
    return original, cfg


def worker(job):
    # Import PyTorch only in training workers. One libsumo instance per process.
    import torch
    from stable_baselines3 import PPO
    from scripts.train_weaving import TrainingEnv, SaveUpdates, train_one

    folder, base, cfg, name, seed = job
    if name in cfg["sweep"]["new_widths"]:
        return train_one((folder, cfg, name, seed))
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    teacher = base / f"teacher-{seed}"
    checkpoint = teacher / f"ppo-{cfg['total_steps']}.zip"
    previous, stream = extension_stream(cfg, seed, teacher / "train.jsonl")
    rng = seed + cfg["sweep"]["extension_rng_offset"]
    out = folder / f"{name}-{seed}"
    out.mkdir()
    with (out / "train.jsonl").open("x", encoding="utf-8") as log:
        env = TrainingEnv(folder, stream, log)
        try:
            model = PPO.load(checkpoint, env=env, device=cfg["device"], force_reset=True)
            if model.num_timesteps != cfg["total_steps"] or not model.policy.optimizer.state:
                raise ValueError("Expected a trained policy with optimizer state")
            model.set_random_seed(rng)
            callback = SaveUpdates(out, cfg, env)
            model.learn(total_timesteps=cfg["total_steps"], reset_num_timesteps=False, callback=callback)
            if model.num_timesteps != 2 * cfg["total_steps"] or not all(
                    torch.isfinite(p).all() for p in model.policy.parameters()):
                raise ValueError("Invalid extended model")
            return out.name, dict(simulator=env.simulator, checkpoints=callback.files, outcomes=env.counts,
                                  steps=model.num_timesteps, checkpoint_sha256=sha256(checkpoint),
                                  reset_log_sha256=sha256(teacher / "train.jsonl"), skipped_resets=previous,
                                  extension_rng=rng)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if Path(args.base).name != args.base or args.workers < 1:
        parser.error("Supply a base run name and a positive worker count")
    base = ROOT / "runs" / "weaving" / args.base
    source, cfg = base_run(base)
    names = [cfg["sweep"]["extended"], *cfg["sweep"]["new_widths"]]
    profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"]))}
    config = dict(stage="capacity-training", base=args.base, base_sha=source["git_sha"],
                  base_manifest_sha256=sha256(base / "manifest.json"), workers=args.workers,
                  protocol=fixed_config(cfg), profiles=profiles, names=names)
    folder, meta = prepare(args.run, config)
    meta["versions"].update({k: version(k) for k in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", meta)
    jobs = [(folder, base, cfg, name, seed) for name, seed in product(names, cfg["training_seeds"])]
    results = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for label, result in pool.map(worker, jobs):
            if list(result["simulator"]) != source["versions"]["simulator"]:
                raise RuntimeError("Simulator version mismatch")
            results[label] = result
    meta["results"] = results
    meta["versions"]["simulator"] = source["versions"]["simulator"]
    write_json(folder / "manifest.json", meta)
    print("Completed", folder)


if __name__ == "__main__":
    main()
