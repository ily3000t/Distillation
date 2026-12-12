"""Audit paired development comparisons for two families of SUMO students."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_auxiliary import paired_training
from scripts.report_capacity import write_table
from scripts.report_distill import group_metrics
from scripts.report_ppo import audit_pilot, audit_selection, excluded_blocks
from scripts.repro_common import provenance, sha256, write_json
from weaving.capacity import candidates
from weaving.distillation import read
from weaving.protocol import fixed_config

BOOTSTRAP = dict(seed=4207, draws=10000, unit="traffic seed", fixed_training_seeds=True)


def compare(pilot, cfg, ref, target, profile, task):
    """Use each traffic seed as one block across all paired training seeds and tasks."""
    tasks = cfg["tasks"] if task == "all" else [task]
    pairs, diffs = [], []
    expected = None
    for seed in cfg["training_seeds"]:
        def statuses(name):
            return {(r["seed"], r["task"]): int(r["outcome"] == "success")
                    for r in pilot[f"{name}-{seed}"] if r["profile"] == profile and r["task"] in tasks}
        original, new = statuses(ref), statuses(target)
        if expected is None:
            traffic = sorted({s for s, _ in original})
            expected = set(product(traffic, tasks))
        if not expected or original.keys() != expected or new.keys() != expected:
            raise ValueError("Incomplete paired traffic grid")
        delta = np.array([[new[s, t] - original[s, t] for t in tasks] for s in traffic])
        diffs.append(delta.mean(axis=1))
        pairs.append(dict(seed=seed, n=delta.size, gains=int((delta == 1).sum()), losses=int((delta == -1).sum()),
                          delta_pp=round(100 * float(delta.mean()), 6)))
    by_traffic = np.mean(diffs, axis=0) * 100
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    samples = rng.choice(by_traffic, (BOOTSTRAP["draws"], len(traffic)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    meta = dict(reference=ref, target=target, profile=profile, task=task)
    return [dict(meta, **p) for p in pairs], dict(
        meta, traffic=len(traffic), delta_pp=round(float(by_traffic.mean()), 6),
        lo_pp=round(float(lo), 6), hi_pp=round(float(hi), 6))


def checked(folder, latency):
    m = read(folder / "manifest.json")
    c = m["config"]
    if c["stage"] != "auxiliary-evaluation" or "results" not in m:
        raise ValueError("Supply a completed auxiliary evaluation")
    trained, baseline = (folder.parent / c[k] for k in ("trained", "baseline"))
    meta, old, cfg, frozen, controls, sources = paired_training(trained, baseline)
    if (c["protocol"] != fixed_config(cfg) or c["controls"] != frozen.name or
            c["controls_sha256"] != meta["config"]["selection_sha256"] or c["references"] != ["gap"] or
            c["training_manifest_sha256"] != sha256(trained / "manifest.json") or
            c["baseline_manifest_sha256"] != sha256(baseline / "manifest.json") or
            c["training_sha"] != meta["git_sha"] or c["baseline_sha"] != old["git_sha"] or
            sha256(folder / "selection.json") != m["selection_sha256"] or
            any(c[k] != meta["config"][k] for k in ("road", "control", "actions", "demand"))):
        raise ValueError("Unmatched evaluation lineage")
    selected = read(folder / "selection.json")
    if set(selected) != set(controls) | set(sources):
        raise ValueError("Unexpected selection")
    speed = {}
    if latency:
        timing = read(latency / "manifest.json")["config"]
        speed = read(latency / "summary.json")
        if (timing["selection_sha256"] != m["selection_sha256"] or timing["evaluation_sha"] != m["git_sha"]
                or timing["latency"] != cfg["latency"] or set(speed) != set(selected)):
            raise ValueError("Wrong timing inputs")
    training = {}
    for label, record in selected.items():
        digest = sha256(folder / label / "actor.pt")
        if (digest != record["actor_sha256"] or label != f"{record['name']}-{record['training_seed']}" or
                record["parameters"] != c["protocol"]["actor_parameters"][record["name"]] or
                (latency and speed[label]["sha256"] != digest)):
            raise ValueError(f"Wrong deployed actor {label}")
        if label in controls:
            if record != controls[label]:
                raise ValueError("Changed locked reference")
        else:
            row = (meta if sources[label] == trained else old)["results"][label]
            if (digest != row["checkpoints"][f"actor-{record['selected']['step']}.pt"] or
                    digest != record["checkpoint_sha256"]):
                raise ValueError("Unexpected checkpoint")
            training[label] = row
    return m, selected, controls, training, speed


def tables(folder, latency=None):
    m, selection, controls, training, speed = checked(folder, latency)
    cfg = m["config"]["protocol"]
    learned = {k: selection[k] for k in training}
    steps = {k: candidates(cfg, r["name"]) for k, r in learned.items()}
    val_n, final = audit_selection(folder, cfg, learned, steps)
    final.update({k: r["selected"]["step"] for k, r in controls.items()})
    final["gap"] = None
    rows, failures = audit_pilot(folder, m, final)
    excluded = excluded_blocks(rows)
    pilot = {k: [] for k in final}
    for r in rows:
        if (r["profile"], r["seed"]) not in excluded:
            pilot[r["policy"]].append(r)
    driving, curves, budgets, pairs, effects = [], [], [], [], []
    for k, step in final.items():
        name, _, seed = k.partition("-")
        base = dict(model=name, seed=seed, selected_step=step)
        if k in training:
            r = training[k]
            aux = r.get("auxiliary", {})
            classes = aux.get("classes", [0, 0, 0])
            budgets.append(dict(base, steps=r["steps"], policy_queries=r["policy_queries"],
                                optimizer_steps=r["optimizer_steps"], label_reads=aux.get("label_reads", 0),
                                exit_steps=aux.get("exit_steps"), rule_queries=aux.get("rule_queries", 0),
                                reentry_excluded=aux.get("reentry_excluded"), changed=aux.get("changed", 0),
                                low=classes[0], middle=classes[1], high=classes[2],
                                initial_sha256=r["initial_sha256"], actor_sha256=selection[k]["actor_sha256"]))
            for s in selection[k]["scores"]:
                curves.append(dict(base, step=s["step"], n=s["n"], success=s["success"],
                                   collision=s["collision"], mean_return=round(s["mean_return"], 6)))
        for p, task in product(cfg["pilot"]["profiles"], cfg["tasks"]):
            g = [r for r in pilot[k] if r["profile"] == p and r["task"] == task]
            driving.append(dict(base, profile=p, task=task, parameters=selection.get(k, {}).get("parameters"),
                                p50_us=speed.get(k, {}).get("p50_us"), p95_us=speed.get(k, {}).get("p95_us"),
                                **group_metrics(g)))
    for base in cfg["auxiliary"]["bases"]:
        contrasts = [(base, f"{base}_{v}") for v in cfg["auxiliary"]["variants"]]
        contrasts += [(f"{base}_{v}", f"{base}_accel") for v in ("lane", "shuffle")]
        for (ref, target), p, task in product(contrasts, cfg["pilot"]["profiles"], [*cfg["tasks"], "all"]):
            diffs, effect = compare(pilot, cfg, ref, target, p, task)
            pairs.extend(diffs)
            effects.append(effect)
    summary = dict(validation_n=val_n, attempted=len(rows), paired=sum(map(len, pilot.values())),
                   excluded=sorted(excluded), failures=failures)
    return summary, dict(driving=driving, validation=curves, budgets=budgets, pairs=pairs, effects=effects)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--latency", type=Path)
    args = parser.parse_args()
    source = read(args.folder / "manifest.json")
    config = dict(stage="auxiliary-report", bootstrap=BOOTSTRAP, protocol=source["config"]["protocol"],
                  source_manifest_sha256=sha256(args.folder / "manifest.json"),
                  latency_manifest_sha256=sha256(args.latency / "manifest.json") if args.latency else None)
    manifest = provenance(config, ["numpy", "libsumo", "torch", "gymnasium", "stable-baselines3"])
    summary, data = tables(args.folder, args.latency)
    for name, entries in data.items():
        write_table(args.folder / f"{name}.csv", entries)
    write_json(args.folder / "summary.json", summary)
    manifest["sha256"] = {k: sha256(args.folder / f"{k}.csv") for k in data}
    write_json(args.folder / "report_manifest.json", manifest)
    print({k: v for k, v in summary.items() if k != "failures"})


if __name__ == "__main__":
    main()
