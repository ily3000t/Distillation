"""Freeze the fixed-step and Hard-selected policies before opening the stage 4.3 pilot."""
import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.ppo_history import validated
from scripts.report_ppo import audit, audit_selection, read_rows
from scripts.repro_common import ROOT, sha256, write_json
from weaving.audit import AuditEnv
from weaving.capacity import candidates
from weaving.demand import scenario
from weaving.distillation import read
from weaving.env import ApproachFailure
from weaving.network import CONFIG
from weaving.protocol import fixed_config

DESIGN = read(CONFIG / "timeout.json")
ARMS = (DESIGN["reference"], DESIGN["treatment"])


def grid(cfg):
    v, p = cfg["validation"], cfg["pilot"]
    if (v["profiles"] != ["hard"] or v["seeds"] != list(range(DESIGN["validation_start"],
            DESIGN["validation_start"] + DESIGN["validation_size"]))):
        raise ValueError("Use the same Hard validation panel")
    first = DESIGN["pilot_start"]
    p.update(profiles=DESIGN["profiles"], seeds=list(range(first, first + DESIGN["pilot_size"])),
             seeds_per_task=DESIGN["pilot_size"])
    if not set(p["seeds"]) <= set(range(30400, 31000)):
        raise ValueError("Use fresh pilot seeds only")
    return cfg


def select(job):
    from scripts.evaluate_weaving import select as select_actor
    return select_actor(job, candidates(job[2], job[3]))


def unique_steps(choices):
    """One simulation serves both endpoints when the same checkpoint was selected."""
    return list(dict.fromkeys((label, step) for label, record in choices.items()
                              for step in (record["fixed"], record["hard_selected"])))


def run_block(job):
    import torch
    from stable_baselines3 import PPO
    from weaving.deployment import extract, greedy

    folder, path, key, step, seeds, profile, task = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = PPO.load(path, device="cpu")
    if model.num_timesteps != step:
        raise ValueError("Checkpoint mismatch")
    actor = extract(model)
    # Observe substeps using the audit hooks. End at 45 s, never call extend().
    env = AuditEnv(folder, read(CONFIG / "audit.json"))
    block = []
    try:
        with torch.inference_mode():
            for seed in seeds:
                base = dict(profile=profile, task=task, seed=seed, policy=key, checkpoint=step)
                try:
                    x, _ = env.reset(seed=seed, options=dict(profile=profile, task=task))
                except ApproachFailure as exc:
                    block.append(dict(base, outcome="not_started", reason=str(exc)))
                    continue
                start = hashlib.sha256(x.tobytes()).hexdigest()
                while True:
                    x, _, term, trunc, info = env.step(greedy(actor, x))
                    if term or trunc:
                        result = info["result"]
                        if (result["outcome"] == "success") != ("50" in env.events_s):
                            raise ValueError("Mismatch at 50 m")
                        block.append(dict(base, **result, start_hash=start, events=env.events_s))
                        break
        return block, env.sim.getVersion()
    finally:
        env.close()


def check_training(folder):
    from scripts.train_timeout import reference
    meta = read(folder / "manifest.json")
    c = meta["config"]
    if c["stage"] != "timeout-training" or c["design"] != DESIGN or "results" not in meta:
        raise ValueError("Missing full paired training")
    trained = folder.parent / c["trained"]
    refs, cfg, old = reference(trained)
    if (refs != c["references"] or c["protocol"] != fixed_config(cfg)
            or refs.keys() != meta["results"].keys() or meta["versions"] != old["versions"]):
        raise ValueError("Unmatched training materials")
    for label, result in meta["results"].items():
        path = folder / label
        if (result["steps"] != DESIGN["steps"] or result["log"] != sha256(path / "train.jsonl")
                or any(sha256(path / k) != h for k, h in result["checkpoints"].items())
                or ("timeouts" in result and sha256(path / "timeout.jsonl") != result["timeouts"])):
            raise ValueError("Training files changed")
    return meta, cfg, trained, refs


def evaluate(args):
    root = ROOT / "runs" / "weaving"
    new, old = root / args.trained, root / args.evaluated
    training, cfg, trained, refs = check_training(new)
    validated(old, cfg, trained, True)
    previous = read(old / "selection.json")
    protocol = grid(fixed_config(cfg))
    plan = dict(stage="timeout-evaluation", trained=new.name, evaluated=old.name,
                training_manifest=sha256(new / "manifest.json"), old_manifest=sha256(old / "manifest.json"),
                training_sha=training["git_sha"], design=DESIGN, protocol=protocol, workers=args.workers,
                profiles={p: asdict(scenario(p)) for p in DESIGN["profiles"]})
    folder, m = prepare(args.run, plan)
    for k in ("torch", "stable-baselines3", "cloudpickle"):
        m["versions"][k] = version(k)
    if any(training["versions"][k] != v for k, v in m["versions"].items()):
        raise ValueError("Different runtime")
    write_json(folder / "manifest.json", m)
    jobs = [(folder, new, cfg, name, seed) for name, seed in product(DESIGN["widths"], cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        selected = dict(pool.map(select, jobs))
        steps = {label: candidates(cfg, model["name"]) for label, model in selected.items()}
        audit_selection(folder, protocol, selected, steps)
        choices, checks, expected = {}, [], []
        for label, ref in refs.items():
            for arm, src, selections, log_path in (
                    (ARMS[0], root / ref["source"], previous, old), (ARMS[1], new, selected, folder)):
                key = f"{arm}-{label}"
                step = selections[label]["selected"]["step"]
                choices[key] = dict(label=label, arm=arm, source=src.name, fixed=DESIGN["steps"],
                                    hard_selected=step, validation=log_path.name,
                                    validation_hash=sha256(log_path / label / "validation.jsonl"))
                expected.extend((key, s) for s in steps[label])
                checks.extend(dict(r, policy=key) for r in read_rows(log_path / label / "validation.jsonl"))
        audit(checks, protocol, "validation", expected)
        write_json(folder / "selection.json", choices)
        m["selection_sha256"] = sha256(folder / "selection.json")
        write_json(folder / "manifest.json", m)
        unique = unique_steps(choices)
        seeds = protocol["pilot"]["seeds"]
        jobs = []
        for key, step in unique:
            c = choices[key]
            path = root / c["source"] / c["label"] / f"ppo-{step}.zip"
            for profile, task in product(DESIGN["profiles"], DESIGN["tasks"]):
                jobs.extend((folder, path, key, step, seeds[i:i+20], profile, task)
                            for i in range(0, len(seeds), 20))
        print("Locked", len(unique), "policies across", len(jobs), "blocks", flush=True)
        pilot = []
        target = folder / "pilot.jsonl"
        with target.open("x", encoding="utf-8") as out:
            for block, simulator in pool.map(run_block, jobs):
                if list(simulator) != training["versions"]["simulator"]:
                    raise ValueError("Simulator drift")
                for row in block:
                    print(json.dumps(row, allow_nan=False), file=out)
                out.flush()
                pilot.extend(block)
                if len(pilot) % 1000 == 0:
                    print("Evaluated", len(pilot), flush=True)
    audit(pilot, protocol, "pilot", unique)
    m["versions"]["simulator"] = training["versions"]["simulator"]
    m["results"] = dict(validation=len(checks), pilot=len(pilot), unique=len(unique), sha256=sha256(target))
    write_json(folder / "manifest.json", m)
    print(m["results"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--trained", default="finite-v1")
    p.add_argument("--evaluated", default="capacity-eval-v1")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.workers < 1 or any(Path(v).name != v for v in (args.trained, args.evaluated)):
        p.error("Use local run names and positive workers")
    evaluate(args)
