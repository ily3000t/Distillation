"""Reselect both unmodified baselines and all exit variants on exactly the same new validation panel."""
import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.evaluate_capacity import evaluate_policy
from scripts.evaluate_distill import select, training
from scripts.report_ppo import audit_selection
from scripts.repro_common import ROOT, sha256, write_json
from weaving.capacity import candidates, extension_stream
from weaving.demand import scenario
from weaving.protocol import fixed_config


def check_pair(row, control, opts, seed):
    if any(row[k] != control[k] for k in ("initial_sha256", "teacher_sha256", "steps", "policy_queries",
                                         "value_queries", "optimizer_steps", "target_reads")):
        raise ValueError("Unpaired student, teacher or optimization budget")
    counts = row["auxiliary"]
    n = counts["rule_queries"]
    if not (0 < n <= counts["exit_steps"] <= row["steps"] and sum(counts["classes"]) == n and
            counts["label_reads"] * row["steps"] == n * row["target_reads"] and
            0 <= counts["changed"] <= n and (opts["variant"] == "shuffle" or not counts["changed"]) and
            counts["shuffle_seed"] == seed + opts["shuffle_seed_offset"]):
        raise ValueError("Invalid rule label accounting")


def paired_training(trained, baseline):
    meta, cfg, frozen, controls = training(trained, auxiliary=True)
    original, old, earlier, locked = training(baseline)
    if (frozen != earlier or controls != locked or cfg["smoke"] != old["smoke"] or
            cfg["training_seeds"] != old["training_seeds"] or
            meta["versions"]["simulator"] != original["versions"]["simulator"] or
            any(cfg[k] != old[k] for k in ("tasks", "train_profiles", "ppo", "total_steps", "checkpoint_every"))):
        raise ValueError("Original and auxiliary training are not comparable")
    sources = {}
    for seed in cfg["training_seeds"]:
        for method, opts in cfg["distill"]["methods"].items():
            label = f"{method}-{seed}"
            base = f"{opts['base']}-{seed}"
            check_pair(meta["results"][label], original["results"][base], opts, seed)
            sources[label] = trained
            sources[base] = baseline
    for label, path in sources.items():
        run, spec = (meta, cfg) if path == trained else (original, old)
        seed = int(label.split("-")[1])
        resets, _ = extension_stream(spec, seed, path / label / "train.jsonl")
        if resets != 1 + sum(run["results"][label]["outcomes"].values()):
            raise ValueError(f"Inconsistent episode count for {label}")
    return meta, original, cfg, frozen, controls, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if any(not k or Path(k).name != k for k in (args.trained, args.baseline)) or args.workers < 1:
        parser.error("Supply two completed training names and a positive worker count")
    root = ROOT / "runs" / "weaving"
    trained, baseline = root / args.trained, root / args.baseline
    meta, original, cfg, frozen, controls, sources = paired_training(trained, baseline)
    config = dict(stage="auxiliary-evaluation", trained=args.trained, baseline=args.baseline,
                  training_sha=meta["git_sha"], baseline_sha=original["git_sha"],
                  training_manifest_sha256=sha256(trained / "manifest.json"),
                  baseline_manifest_sha256=sha256(baseline / "manifest.json"),
                  controls=frozen.name, controls_sha256=meta["config"]["selection_sha256"],
                  profiles={p: asdict(scenario(p)) for p in cfg["pilot"]["profiles"]},
                  protocol=fixed_config(cfg), workers=args.workers, references=["gap"], inference="greedy")
    folder, manifest = prepare(args.run, config)
    manifest["versions"].update({p: version(p) for p in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", manifest)
    for label in controls:
        (folder / label).mkdir()
        shutil.copyfile(frozen / label / "actor.pt", folder / label / "actor.pt")
    methods = [*cfg["auxiliary"]["bases"], *cfg["distill"]["methods"]]
    jobs = [(folder, sources[f"{method}-{s}"], cfg, method, s)
            for method, s in product(methods, cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        students = dict(pool.map(select, jobs))
        steps = {k: candidates(cfg, v["name"]) for k, v in students.items()}
        n, _ = audit_selection(folder, config["protocol"], students, steps)
        selected = {**controls, **students}
        write_json(folder / "selection.json", selected)
        manifest["selection_sha256"] = sha256(folder / "selection.json")
        write_json(folder / "manifest.json", manifest)
        print("Checked validation and locked selection", n, flush=True)
        jobs = [(folder, cfg, k, selected.get(k)) for k in [*selected, *config["references"]]]
        results = dict(pool.map(evaluate_policy, jobs))
    if any(list(r["simulator"]) != meta["versions"]["simulator"] for r in results.values()):
        raise ValueError("Simulator version mismatch")
    manifest["versions"]["simulator"] = meta["versions"]["simulator"]
    manifest["results"] = results
    write_json(folder / "manifest.json", manifest)
    print("Completed", folder)


if __name__ == "__main__":
    main()
