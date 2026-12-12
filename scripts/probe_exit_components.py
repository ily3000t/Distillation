"""Exploratory follow-up: separate the longitudinal and lateral parts of each phase intervention."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
from pathlib import Path

import libsumo as sim

from scripts.calibrate_weaving import prepare
from scripts.diagnose_exit import initialize, replay
from scripts.report_capacity import write_table
from scripts.report_exit import audit, contrast, verify_episodes, verify_probes
from scripts.report_ppo import read_rows
from scripts.repro_common import ROOT, sha256, write_json
from weaving.distillation import read
from weaving.env import WeavingEnv
from weaving.exit_diagnosis import first_conflicts

COMPONENTS = ("acceleration", "lane")


def worker(folder, spec, base):
    import torch

    label = base["policy"]
    env = WeavingEnv(folder)
    refs = dict(teacher=f"{spec['teacher']}-{label.split('-')[1]}", gap="gap")
    triggers = first_conflicts(base["trace"], spec)
    records = []
    try:
        with torch.inference_mode():
            for ref, phase, component in product(spec["references"], spec["phases"], COMPONENTS):
                trigger = triggers.get((ref, phase))
                r, steps = base, 0
                if trigger is not None:
                    r, steps = replay(env, spec, base, refs[ref], ref, phase, "phase", trigger, component)
                records.append(dict(policy=label, task=base["task"], seed=base["seed"], reference=ref,
                                    phase=phase, component=component, trigger=trigger, duration="phase",
                                    steps=steps, outcome=r["outcome"], seconds=r["seconds"],
                                    changes=r["changes"], reward=r["total_reward"]))
        return records, sim.getVersion() if env.active else None
    finally:
        env.close()


def summarize(spec, baseline, branches, results, seeds):
    indexes = {"both": branches}
    for component in COMPONENTS:
        sub = [r for r in results if r["component"] == component]
        # Reuse the original first-conflict grid. A chosen component may initially agree.
        indexes[component] = verify_probes(dict(spec, durations=["phase"]), baseline, sub)
    output = []
    for model, training_seed, ref, phase in product(spec["drivers"], spec["training_seeds"],
                                                      spec["references"], spec["phases"]):
        label = f"{model}-{training_seed}"
        for component, index in indexes.items():
            pairs = [(baseline[label, spec["probe_task"], s], index[label, s, ref, phase, "phase"]) for s in seeds]
            output.append(dict(model=model, training_seed=training_seed, reference=ref,
                               phase=phase, component=component, **contrast(pairs)))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnosed", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not args.diagnosed or Path(args.diagnosed).name != args.diagnosed or args.workers < 1:
        parser.error("Supply a diagnosis run name and a positive worker count")
    source = ROOT / "runs" / "weaving" / args.diagnosed
    audit(source)
    parent = read(source / "manifest.json")
    cfg = parent["config"]
    spec = cfg["protocol"]
    episodes, excluded = verify_episodes(spec, read_rows(source / "episodes.jsonl"))
    branches = verify_probes(spec, episodes, read_rows(source / "branches.jsonl"))
    seeds = sorted(set(spec["seeds"]) - excluded)
    baseline = {k: v for k, v in episodes.items() if k[1] == spec["probe_task"] and
                k[0].split("-")[0] in spec["drivers"] and k[2] in seeds}
    config = dict(stage="exit-components", exploratory=True, diagnosed=args.diagnosed,
                  diagnosis_sha=parent["git_sha"], source_manifest_sha256=sha256(source / "manifest.json"),
                  workers=args.workers, components=COMPONENTS, duration="phase", excluded=sorted(excluded),
                  **{k: cfg[k] for k in ("evaluated", "actors", "protocol", "profiles", "selection_sha256",
                                         "threads", "device", "inference")})
    folder, meta = prepare(args.run, config)
    meta["versions"].update({p: version(p) for p in ("torch", "stable-baselines3")})
    write_json(folder / "manifest.json", meta)
    results, versions = [], set()
    with (folder / "components.jsonl").open("x", encoding="utf-8") as stream, \
            ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=initialize,
                                initargs=(source.parent / cfg["evaluated"], cfg["actors"], spec)) as pool:
        futures = [pool.submit(worker, folder, spec, base) for base in baseline.values()]
        for future in as_completed(futures):
            records, simulator = future.result()
            if simulator:
                versions.add(tuple(simulator))
            for r in records:
                print(json.dumps(r, allow_nan=False), file=stream)
            results.extend(records)
            stream.flush()
    if versions != {tuple(parent["versions"]["simulator"])}:
        raise ValueError("SUMO version changed")
    table = summarize(spec, baseline, branches, results, seeds)
    write_table(folder / "components.csv", table)
    meta["versions"]["simulator"] = versions.pop()
    meta["results"] = dict(pairs=len(results), replays=sum(b["trigger"] is not None for b in results),
                           sha256={k: sha256(folder / k) for k in ("components.jsonl", "components.csv")})
    write_json(folder / "manifest.json", meta)
    print("Completed", folder, meta["results"])


if __name__ == "__main__":
    main()
