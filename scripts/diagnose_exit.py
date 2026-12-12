"""Replay selected SUMO actors and branch only at verified student decision states."""
import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import libsumo as sim

from scripts.calibrate_weaving import prepare
from scripts.report_distill import checked_inputs
from scripts.repro_common import ROOT, sha256, write_json
from weaving.demand import scenario
from weaving.env import ApproachFailure, DT, WeavingEnv
from weaving.exit_diagnosis import effective, first_conflicts, gap_open, intervening, motion, probes, protocol
from weaving.observations import ACTIONS
from weaving.policies import action as rule

MODELS = {}


def initialize(prior, hashes, spec):
    import torch
    from weaving.deployment import load_actor

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for label, digest in hashes.items():
        path = prior / label / "actor.pt"
        if sha256(path) != digest:
            raise ValueError(f"Changed actor {label}")
        MODELS[label] = load_actor(path, spec["widths"][label.split("-")[0]])


def predict(label, state):
    if label == "gap":
        return rule("gap", state), None
    import torch
    logits = MODELS[label](torch.from_numpy(state).unsqueeze(0))[0]
    a = int(logits.argmax())
    return a, float(logits.softmax(0)[a])


def digest(state):
    return hashlib.sha256(state.tobytes()).hexdigest()


def phase(entered):
    return "after" if entered else "before"


def rollout(env, spec, task, seed, label, refs):
    state, stats = env.reset(seed=seed, options=dict(task=task, profile=spec["profile"]))
    start_hash = digest(state)
    entered_at = None
    entered_remaining = None
    trace = []
    while True:
        now = env.ticks * DT
        a, _ = predict(label, state)
        slow, queue = motion(state, spec)
        step = dict(phase=phase(entered_at is not None), hash=digest(state), action=a, t=now,
                    speed=float(state[0] * 35), remaining=float(state[3] * 600),
                    slow=slow, queue=queue, opening=gap_open(state, spec))
        if refs:
            for key, ref in refs.items():
                other, confidence = predict(ref, state)
                mine, theirs = effective(a, state), effective(other, state)
                step[key] = dict(action=other, confidence=confidence, different=mine != theirs,
                                 longitudinal=mine[0] != theirs[0], lateral=mine[1] != theirs[1])
        state, _, done, truncated, info = env.step(a)
        step.update(dt=env.ticks * DT - now, invalid=info["invalid"], actual_delta=info["actual_delta"],
                    unfulfilled=info["unfulfilled"])
        trace.append(step)
        if entered_at is None and state[6]:
            entered_at = env.ticks * DT
            entered_remaining = float(state[3] * 600)
        if done or truncated:
            return dict(info["result"], profile=spec["profile"], policy=label, start_hash=start_hash,
                        entered_at=entered_at, entered_remaining=entered_remaining, trace=trace)


def combine(student, reference, component):
    """Keep one student command and replace the other at the current observation."""
    sa, sd = ACTIONS[student]
    ra, rd = ACTIONS[reference]
    if component == "acceleration":
        return ACTIONS.index((ra, sd))
    if component == "lane":
        return ACTIONS.index((sa, rd))
    raise ValueError(component)


def replay(env, spec, base, ref, key, period, duration, trigger, component="both"):
    """Use the original raw actions until the trigger. Check all state bytes up to the fork."""
    trace = base["trace"]
    state, _ = env.reset(seed=base["seed"], options=dict(task=base["task"], profile=spec["profile"]))
    entered = False
    controlled = 0
    i = 0
    while True:
        current = phase(entered)
        if i <= trigger and (digest(state) != trace[i]["hash"] or current != trace[i]["phase"]):
            raise ValueError(f"Non-reproducible prefix at decision {i}")
        if intervening(i, trigger, period, current, duration):
            a, _ = predict(ref, state)
            if i == trigger and (a != trace[i][key]["action"] or
                                 effective(a, state) == effective(trace[i]["action"], state)):
                raise ValueError("Unmatched intervention action")
            if component != "both":
                a = combine(predict(base["policy"], state)[0], a, component)
            controlled += 1
        elif i < trigger:
            a = trace[i]["action"]
        else:
            a, _ = predict(base["policy"], state)
        state, _, done, truncated, info = env.step(a)
        entered = entered or bool(state[6])
        if done or truncated:
            if controlled < 1 or (duration == "once" and controlled != 1):
                raise ValueError("Probe did not run as assigned")
            return info["result"], controlled
        i += 1


def job(params):
    import torch
    folder, spec, label, task, seeds = params
    refs = {}
    if label.split("-")[0] in spec["drivers"] and task == spec["probe_task"]:
        refs = dict(teacher=f"{spec['teacher']}-{label.split('-')[1]}", gap="gap")
    env = WeavingEnv(folder)
    rows, branches = [], []
    simulator = None
    try:
        with torch.inference_mode():
            for seed in seeds:
                try:
                    base = rollout(env, spec, task, seed, label, refs)
                except ApproachFailure as exc:
                    rows.append(dict(profile=spec["profile"], task=task, policy=label, seed=seed,
                                     outcome="not_started", reason=str(exc)))
                    continue
                simulator = sim.getVersion()
                rows.append(base)
                if not refs:
                    continue
                triggers = first_conflicts(base["trace"], spec)
                for key, period, duration in probes(spec):
                    trigger = triggers.get((key, period))
                    result, steps = base, 0
                    if trigger is not None:
                        result, steps = replay(env, spec, base, refs[key], key, period, duration, trigger)
                    branches.append(dict(policy=label, task=task, seed=seed, reference=key,
                                         phase=period, duration=duration, trigger=trigger, steps=steps,
                                         outcome=result["outcome"], seconds=result["seconds"],
                                         reward=result["total_reward"], changes=result["changes"]))
    finally:
        env.close()
    return rows, branches, simulator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if Path(args.evaluated).name != args.evaluated or args.workers < 1:
        parser.error("Supply a full distillation evaluation name and a positive worker count")
    prior = ROOT / "runs" / "weaving" / args.evaluated
    old, _, selected, _, _ = checked_inputs(prior, None)
    if old["config"]["protocol"]["smoke"]:
        raise ValueError("Frozen full-size evaluation required")
    spec = protocol(args.smoke)
    hashes = {k: selected[k]["actor_sha256"] for k in spec["labels"] if k != "gap"}
    config = dict(stage="exit-diagnosis", evaluated=args.evaluated, evaluation_sha=old["git_sha"],
                  evaluation_manifest_sha256=sha256(prior / "manifest.json"), actors=hashes,
                  selection_sha256=old["selection_sha256"], protocol=spec, workers=args.workers,
                  profiles={spec["profile"]: asdict(scenario(spec["profile"]))}, inference="greedy",
                  threads=1, device="cpu")
    folder, meta = prepare(args.run, config)
    meta["versions"].update({p: version(p) for p in ("torch", "stable-baselines3")})
    write_json(folder / "manifest.json", meta)
    # Small chunks keep compute-intensive student probes distributed across processes.
    jobs = [(folder, spec, label, task, spec["seeds"][i:i+4])
            for i, task, label in product(range(0, len(spec["seeds"]), 4), reversed(spec["tasks"]), spec["labels"])]
    n = attempts = replays = 0
    versions = set()
    with (folder / "episodes.jsonl").open("x", encoding="utf-8") as episodes, \
            (folder / "branches.jsonl").open("x", encoding="utf-8") as branches, \
            ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=initialize, initargs=(prior, hashes, spec)) as pool:
        for future in as_completed([pool.submit(job, params) for params in jobs]):
            batch, probes_out, simulator = future.result()
            if simulator:
                versions.add(tuple(simulator))
            for stream, data in [(episodes, batch), (branches, probes_out)]:
                for row in data:
                    print(json.dumps(row, allow_nan=False), file=stream)
                stream.flush()
            n += len(batch)
            attempts += len(probes_out)
            replays += sum(r["trigger"] is not None for r in probes_out)
            if n % 400 == 0:
                print("Baseline / replay", n, replays, flush=True)
    if versions != {tuple(old["versions"]["simulator"])}:
        raise ValueError("Inconsistent SUMO versions")
    meta["versions"]["simulator"] = versions.pop()
    meta["results"] = dict(episodes=n, branches=attempts, replays=replays,
                           sha256={k: sha256(folder / f"{k}.jsonl") for k in ("episodes", "branches")})
    write_json(folder / "manifest.json", meta)
    print("Completed", folder, n, attempts, replays)


if __name__ == "__main__":
    main()
