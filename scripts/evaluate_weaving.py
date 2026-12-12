"""Validate checkpoints, freeze one actor per training run, then open the pilot panel."""
import argparse
import hashlib
import json
import multiprocessing
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import libsumo as sim
import torch
from stable_baselines3 import PPO

from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, sha256, write_json
from weaving.demand import DEMAND, scenario
from weaving.deployment import extract, greedy, load_actor
from weaving.env import ApproachFailure, WeavingEnv
from weaving.network import ROAD
from weaving.observations import ACTIONS, CONTROL
from weaving.policies import action
from weaving.protocol import fixed_config, protocol, scenarios

REFERENCES = ("eager", "gap")


def read_training(folder):
    source = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = source["config"]
    if config["stage"] != "ppo-training" or "results" not in source:
        raise ValueError("Expected a completed training run")
    cfg = protocol(config["protocol"]["smoke"])
    expected = fixed_config(cfg)
    if config["protocol"] != expected or config["road"] != ROAD or config["demand"] != DEMAND or (
            config["control"] != CONTROL or config["actions"] != list(map(list, ACTIONS))):
        raise ValueError("Protocol drift since training")
    for name, seed in product(cfg["widths"], cfg["training_seeds"]):
        label = f"{name}-{seed}"
        record = source["results"][label]
        if record["steps"] != cfg["total_steps"]:
            raise ValueError(f"Bad step count for {label}")
        for step in range(cfg["checkpoint_every"], cfg["total_steps"] + 1, cfg["checkpoint_every"]):
            path = folder / label / f"ppo-{step}.zip"
            if sha256(path) != record["checkpoints"][path.name]:
                raise ValueError(f"Checkpoint integrity failure: {path}")
    return source, cfg


def rank(record):
    return (record["success"], -record["collision"], record["mean_return"], -record["step"])


def record(stream, row):
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


@torch.inference_mode()
def panel(folder, cfg, split, label, policy, step, stream, failures=None):
    env = WeavingEnv(folder)
    outcomes = Counter()
    returns = []
    simulator = None
    try:
        for profile, task, seed in scenarios(cfg, split):
            base = dict(profile=profile, task=task, seed=seed, policy=label, checkpoint=step)
            try:
                state, _ = env.reset(seed=seed, options=dict(profile=profile, task=task))
            except ApproachFailure as exc:
                record(stream, dict(base, outcome="not_started", reason=str(exc)))
                if split == "validation":
                    raise
                outcomes["not_started"] += 1
                continue
            simulator = sim.getVersion()
            start_hash = hashlib.sha256(state.tobytes()).hexdigest()
            trace = []
            while True:
                a = action(label, state) if policy is None else greedy(policy, state)
                before = state
                state, reward, terminated, truncated, info = env.step(a)
                if failures is not None:
                    trace.append(dict(speed=float(before[0] * 35), remaining=float(before[3] * 600),
                                      lane=round(float(before[2] * 3)), action=a,
                                      invalid=info["invalid"], unfulfilled=info["unfulfilled"],
                                      actual_delta=info["actual_delta"]))
                if terminated or truncated:
                    result = info["result"]
                    row = {**base, **result, "start_hash": start_hash}
                    record(stream, row)
                    if failures is not None and result["outcome"] != "success":
                        record(failures, dict(base, outcome=result["outcome"], trace=trace))
                    outcomes[result["outcome"]] += 1
                    returns.append(result["total_reward"])
                    break
        if not returns:
            raise ValueError("No controllable scenarios in panel")
        return dict(step=step, n=sum(outcomes.values()), started=len(returns), success=outcomes["success"],
                    collision=outcomes["collision"], counts=dict(outcomes),
                    mean_return=statistics.mean(returns), simulator=simulator)
    finally:
        env.close()


def select(job, steps=None):
    folder, trained, cfg, name, seed = job
    torch.set_num_threads(cfg["threads"])
    label = f"{name}-{seed}"
    out = folder / label
    out.mkdir()
    scores = []
    if steps is None:
        steps = range(cfg["checkpoint_every"], cfg["total_steps"] + 1, cfg["checkpoint_every"])
    with (out / "validation.jsonl").open("x", encoding="utf-8") as stream:
        for step in steps:
            source = trained / label / f"ppo-{step}.zip"
            model = PPO.load(source, device="cpu")
            if model.num_timesteps != step:
                raise ValueError("Unexpected checkpoint step")
            actor = extract(model)
            scores.append(panel(folder, cfg, "validation", label, actor, step, stream))
    best = max(scores, key=rank)
    source = trained / label / f"ppo-{best['step']}.zip"
    actor = extract(PPO.load(source, device="cpu"))
    target = out / "actor.pt"
    torch.save(actor.state_dict(), target)
    selection = dict(name=name, training_seed=seed, scores=scores, selected=best,
                     checkpoint_sha256=sha256(source), actor_sha256=sha256(target),
                     actor_bytes=target.stat().st_size, parameters=sum(p.numel() for p in actor.parameters()))
    print("Selected", label, best["step"], best["success"], "/", best["n"], flush=True)
    return label, selection


def pilot(job):
    folder, cfg, label, selection = job
    torch.set_num_threads(cfg["threads"])
    out = folder / label
    if selection:
        path = out / "actor.pt"
        if sha256(path) != selection["actor_sha256"]:
            raise ValueError("Actor changed after selection")
        policy = load_actor(path, cfg["widths"][selection["name"]])
        step = selection["selected"]["step"]
    else:
        out.mkdir()
        policy, step = None, None
    with (out / "pilot.jsonl").open("x", encoding="utf-8") as stream, \
            (out / "failures.jsonl").open("x", encoding="utf-8") as failures:
        result = panel(folder, cfg, "pilot", label, policy, step, stream, failures)
    print("Pilot", label, result["counts"], flush=True)
    return label, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if Path(args.trained).name != args.trained or args.workers < 1:
        parser.error("Supply a training run name and a positive worker count")
    trained = ROOT / "runs" / "weaving" / args.trained
    source, cfg = read_training(trained)
    profiles = {p: asdict(scenario(p)) for p in cfg["pilot"]["profiles"]}
    config = dict(stage="ppo-evaluation", trained=args.trained, training_sha=source["git_sha"],
                  training_manifest_sha256=sha256(trained / "manifest.json"),
                  protocol=fixed_config(cfg), profiles=profiles, workers=args.workers,
                  references=REFERENCES, inference="greedy")
    folder, manifest = prepare(args.run, config)
    manifest["versions"].update({p: version(p) for p in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", manifest)
    jobs = [(folder, trained, cfg, name, seed) for name, seed in product(
        cfg["widths"], cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        selected = dict(pool.map(select, jobs))
        write_json(folder / "selection.json", selected)
        manifest["selection_sha256"] = sha256(folder / "selection.json")
        write_json(folder / "manifest.json", manifest)
        pilots = [(folder, cfg, label, selected.get(label)) for label in [*selected, *REFERENCES]]
        results = dict(pool.map(pilot, pilots))
    versions = {tuple(row["simulator"]) for row in results.values()}
    if versions != {tuple(source["versions"]["simulator"])}:
        raise RuntimeError("Unexpected SUMO version")
    manifest["versions"]["simulator"] = versions.pop()
    manifest["results"] = results
    write_json(folder / "manifest.json", manifest)
    print("Completed", folder)


if __name__ == "__main__":
    main()
