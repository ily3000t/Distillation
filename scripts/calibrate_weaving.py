"""Paired development-only runs. Invoke as python -m scripts.calibrate_weaving."""
import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import libsumo as sim

from scripts.repro_common import ROOT, provenance, write_json
from weaving.demand import DEMAND, TASKS, scenario
from weaving.env import ApproachFailure, WeavingEnv
from weaving.network import ROAD, build_network
from weaving.observations import ACTIONS, CONTROL
from weaving.policies import POLICIES, action

PROFILES = ["easy", "medium", "hard", "extreme", "L200", "L300", "L400", "L500", "L600"]
METRICS = ("seconds", "mean_speed", "min_ttc_s", "mean_abs_jerk", "harsh_brake_steps",
           "requests", "invalid", "unfulfilled", "changes", "total_reward", "departure_delay_s",
           "vehicles_at_start", "halted_at_start", "bg_teleports", "bg_collision_participants")


def prepare(run, config):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", run):
        raise ValueError("Supply a fresh directory name")
    folder = ROOT / "runs" / "weaving" / run
    manifest = provenance(dict(config, road=ROAD, demand=DEMAND, control=CONTROL, actions=ACTIONS),
                          ["numpy", "gymnasium", "libsumo", "traci", "sumolib"])
    manifest["versions"]["netconvert"] = subprocess.check_output(
        ["netconvert", "--version"], text=True).splitlines()[0]
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "manifest.json", manifest)
    for length in sorted({p["length"] for p in config["profiles"].values()}):
        build_network(folder / str(length), length)
    return folder, manifest


def episode(job):
    folder, profile, policy, task, seed = job
    env = WeavingEnv(folder, profile, task)
    base = dict(profile=profile, policy=policy, task=task, seed=seed)
    try:
        try:
            state, _ = env.reset(seed=seed)
        except ApproachFailure as exc:
            return dict(base, outcome="not_started", reason=str(exc), events=env.stats)
        digest = hashlib.sha256(state.tobytes())
        version = sim.getVersion()
        while True:
            choice = action(policy, state)
            state, reward, terminated, truncated, info = env.step(choice)
            digest.update(bytes([choice]))
            digest.update(state.tobytes())
            digest.update(reward.hex().encode())
            if terminated or truncated:
                return {**base, **info["result"], "simulator": version, "trace_sha256": digest.hexdigest()}
    finally:
        env.close()


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["profile"], row["task"], row["policy"]].append(row)
    table = []
    for (profile, task, policy), group in groups.items():
        counts = Counter(r["outcome"] for r in group)
        valid = [r for r in group if r["outcome"] != "not_started"]
        n = len(valid)
        record = dict(profile=profile, task=task, policy=policy, attempted=len(group), started=n,
                      success_rate=counts["success"] / n if n else None,
                      weaving_ratio=scenario(profile).weaving_ratio)
        for key in ("success", "miss", "collision", "teleport", "timeout", "not_started"):
            record[key] = counts[key]
        for metric in METRICS:
            record[metric] = statistics.mean(r[metric] for r in valid) if n else None
        for metric in ("scheduled", "inserted"):
            record[metric] = sum(sum(r[metric].values()) for r in valid)
        record["insertion_ratio"] = record["inserted"] / max(1, record["scheduled"])
        requests = sum(r["requests"] for r in valid)
        record["unfulfilled_fraction"] = sum(r["unfulfilled"] for r in valid) / requests if requests else None
        table.append(record)
    return table


def run(args):
    seeds = list(range(10000, 10000 + args.episodes))
    profiles = {key: asdict(scenario(key)) for key in args.profiles}
    config = dict(profiles=profiles, tasks=list(TASKS), policies=args.policies, seeds=seeds,
                  workers=args.workers, split="development")
    folder, manifest = prepare(args.run, config)
    jobs = list(itertools.product([folder], profiles, TASKS, seeds, args.policies))
    jobs = [(p, name, policy, task, seed) for p, name, task, seed, policy in jobs]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, \
            (folder / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for row in pool.map(episode, jobs):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{len(rows)} / {len(jobs)}", flush=True)
    versions = {tuple(r["simulator"]) for r in rows if "simulator" in r}
    if len(versions) != 1:
        raise RuntimeError(f"Expected one active SUMO version, found {versions}")
    manifest["versions"]["simulator"] = versions.pop()
    write_json(folder / "manifest.json", manifest)
    table = summarize(rows)
    with (folder / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(folder, dict(Counter(r["outcome"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--episodes", type=int, default=20, help="Paired development seeds per task and profile")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--profiles", nargs="+", choices=[*PROFILES, "L250"], default=PROFILES)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES[:3]))
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1000 or args.workers < 1:
        parser.error("Use 1-1000 seeds and at least one worker")
    if len(set(args.policies)) != len(args.policies) or len(set(args.profiles)) != len(args.profiles):
        parser.error("Duplicate entries would inflate sample sizes")
    run(args)
