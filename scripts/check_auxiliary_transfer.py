"""Measure Gap label agreement on identical unmodified student trajectories after selection."""
import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import libsumo as sim

from scripts.calibrate_weaving import prepare
from scripts.report_auxiliary import checked
from scripts.report_capacity import write_table
from scripts.report_ppo import audit_pilot, excluded_blocks
from scripts.repro_common import ROOT, sha256, write_json
from weaving.demand import scenario
from weaving.env import WeavingEnv
from weaving.policies import action


def replay(env, driver, episode):
    from weaving.deployment import greedy

    state, _ = env.reset(seed=episode["seed"], options=dict(task="B", profile="extreme"))
    if hashlib.sha256(state.tobytes()).hexdigest() != episode["start_hash"]:
        raise ValueError("Different observation at replay start")
    observations = []
    entered = False
    while True:
        entered = entered or bool(state[6])
        if not entered:
            observations.append(state)
        state, _, done, truncated, info = env.step(greedy(driver, state))
        if done or truncated:
            if any(episode[k] != value for k, value in info["result"].items()):
                raise ValueError("Replay differs from baseline pilot")
            return observations


def agreement(logits, commands):
    """Measure deployed acceleration decisions, plus the mass assigned to the target class."""
    import torch
    if len(commands) != len(logits) or not len(commands):
        raise ValueError("Expected nonempty aligned labels")
    target = torch.tensor(commands, dtype=torch.long) // 3
    if (target == 1).any():
        raise ValueError("Unexpected neutral Gap label")
    chosen = logits.argmax(dim=1) // 3
    p = logits.log_softmax(1).reshape(-1, 3, 3).logsumexp(dim=2)
    nll = -p.gather(1, target[:, None]).flatten()
    data = {}
    for code, label in [(0, "brake"), (2, "accelerate")]:
        match = target == code
        data[label + "_n"] = int(match.sum())
        data[label + "_correct"] = int(((chosen == code) & match).sum())
        data[label + "_nll_sum"] = round(float(nll[match].double().sum()), 7)
    return data


def worker(args):
    import numpy as np
    import torch
    from weaving.deployment import load_actor

    folder, source, cfg, base, seed, episodes = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [base, *(base + "_" + v for v in cfg["auxiliary"]["variants"])]
    models = {k: load_actor(source / f"{k}-{seed}" / "actor.pt", cfg["widths"][k]) for k in names}
    env = WeavingEnv(folder)
    records = []
    try:
        with torch.inference_mode():
            for episode in episodes:
                states = replay(env, models[base], episode)
                commands = [action("gap", x) for x in states]
                obs = torch.as_tensor(np.stack(states))
                for name, model in models.items():
                    records.append(dict(driver=base, model=name, training_seed=seed, seed=episode["seed"],
                                        **agreement(model(obs), commands)))
        return records, sim.getVersion()
    finally:
        env.close()


def aggregate(records, cfg, seeds):
    indexed = {(r["driver"], r["model"], r["training_seed"], r["seed"]): r for r in records}
    aux = cfg["auxiliary"]
    expected = {(base, base + suffix, s, traffic)
                for base, s, traffic in product(aux["bases"], cfg["training_seeds"], seeds)
                for suffix in ["", *("_" + v for v in aux["variants"])]}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise ValueError("Missing or repeated label checks")
    for (base, _, s, traffic), r in indexed.items():
        if any(r[k] != indexed[base, base, s, traffic][k] for k in ("brake_n", "accelerate_n")):
            raise ValueError("Mismatched states")
    out = []
    for base, model, s in sorted({k[:3] for k in indexed}):
        group = [indexed[base, model, s, seed] for seed in seeds]
        totals = {k: round(sum(r[k] for r in group), 7)
                  for k in group[0] if k.startswith(("brake_", "accelerate_"))}
        out.append(dict(driver=base, model=model, training_seed=s, episodes=len(group), **totals))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if Path(args.evaluated).name != args.evaluated or args.workers < 1:
        parser.error("Supply a completed pilot name and positive worker count")
    source = ROOT / "runs" / "weaving" / args.evaluated
    prior, selection, _, _, _ = checked(source, None)
    cfg = prior["config"]["protocol"]
    final = {k: v["selected"]["step"] for k, v in selection.items()}
    pilot, _ = audit_pilot(source, prior, dict(final, gap=None))
    excluded = excluded_blocks(pilot)
    seeds = [s for s in cfg["pilot"]["seeds"] if ("extreme", s) not in excluded]
    if not seeds:
        raise ValueError("No paired scenarios")
    config = dict(stage="auxiliary-transfer", profiles=dict(extreme=asdict(scenario("extreme"))),
                  task="B", seeds=seeds, protocol=cfg, evaluation_sha=prior["git_sha"],
                  evaluation_manifest_sha256=sha256(source / "manifest.json"),
                  selection_sha256=prior["selection_sha256"], threads=1, workers=args.workers)
    folder, meta = prepare(args.run, config)
    meta["versions"]["torch"] = version("torch")
    write_json(folder / "manifest.json", meta)
    jobs = []
    for base, seed in product(cfg["auxiliary"]["bases"], cfg["training_seeds"]):
        group = [r for r in pilot if r["policy"] == f"{base}-{seed}" and r["profile"] == "extreme"
                 and r["task"] == "B" and r["seed"] in seeds]
        for i in range(0, len(group), 10):
            jobs.append((folder, source, cfg, base, seed, group[i:i+10]))
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for records, simulator in pool.map(worker, jobs):
            if list(simulator) != prior["versions"]["simulator"]:
                raise ValueError("Simulator drift")
            rows.extend(records)
    table = aggregate(rows, cfg, seeds)
    write_table(folder / "episodes.csv", rows)
    write_table(folder / "transfer.csv", table)
    meta["versions"]["simulator"] = prior["versions"]["simulator"]
    meta["results"] = dict(replayed=len(rows) // (1 + len(cfg["auxiliary"]["variants"])),
                           rule_queries=sum(r["brake_n"] + r["accelerate_n"] for r in table
                                            if r["driver"] == r["model"]),
                           sha256=sha256(folder / "transfer.csv"))
    write_json(folder / "manifest.json", meta)
    print(meta["results"])


if __name__ == "__main__":
    main()
