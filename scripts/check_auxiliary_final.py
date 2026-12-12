"""Post-hoc sensitivity check at the last update, without changing any selected actor."""
import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.evaluate_capacity import evaluate_policy
from scripts.report_auxiliary import checked
from scripts.report_capacity import write_table
from scripts.report_distill import group_metrics
from scripts.report_ppo import audit, audit_pilot, excluded_blocks, read_rows
from scripts.repro_common import ROOT, sha256, write_json
from weaving.demand import scenario


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if Path(args.evaluated).name != args.evaluated or args.workers < 1:
        parser.error("Supply a completed evaluation name and positive worker count")
    source = ROOT / "runs" / "weaving" / args.evaluated
    original, selected, _, training, _ = checked(source, None)
    cfg = deepcopy(original["config"]["protocol"])
    cfg["pilot"]["profiles"] = ["extreme"]
    step = cfg["total_steps"]
    config = dict(stage="auxiliary-final", exploratory=True, protocol=cfg, fixed_step=step,
                  profiles=dict(extreme=asdict(scenario("extreme"))), evaluated=args.evaluated,
                  source_manifest_sha256=sha256(source / "manifest.json"), workers=args.workers,
                  selection_sha256=original["selection_sha256"], inference="greedy")
    folder, meta = prepare(args.run, config)
    meta["versions"].update({p: version(p) for p in ("torch", "stable-baselines3")})
    jobs, hashes = [], {}
    for key, row in training.items():
        model = selected[key]["name"]
        run = "baseline" if model in cfg["auxiliary"]["bases"] else "trained"
        filename = f"actor-{step}.pt"
        path = source.parent / original["config"][run] / key / filename
        (folder / key).mkdir()
        shutil.copyfile(path, folder / key / "actor.pt")
        hashes[key] = row["checkpoints"][filename]
        jobs.append((folder, cfg, key, dict(name=model, actor_sha256=hashes[key], selected=dict(step=step))))
    meta["actors"] = hashes
    write_json(folder / "manifest.json", meta)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(evaluate_policy, jobs))
    if any(list(r["simulator"]) != original["versions"]["simulator"] for r in results.values()):
        raise ValueError("Simulator changed")
    meta["versions"]["simulator"] = original["versions"]["simulator"]
    meta["results"] = results
    rows, _ = audit_pilot(folder, meta, dict.fromkeys(training, step))
    prior = [dict(r, policy="prior_" + k) for k in training
             for r in read_rows(source / k / "pilot.jsonl") if r["profile"] == "extreme"]
    expected = [(k, step) for k in training] + [("prior_" + k, selected[k]["selected"]["step"]) for k in training]
    audit(rows + prior, cfg, "pilot", expected)
    excluded = excluded_blocks(rows)
    table = []
    for k in training:
        repeat = selected[k]["selected"]["step"] == step
        if repeat and [r for r in rows if r["policy"] == k] != read_rows_for_extreme(source, k):
            raise ValueError(f"Last-step replay mismatch for {k}")
        for t in cfg["tasks"]:
            g = [r for r in rows if r["policy"] == k and r["task"] == t and (r["profile"], r["seed"]) not in excluded]
            table.append(dict(model=selected[k]["name"], seed=selected[k]["training_seed"],
                              step=step, selected_before=repeat, task=t, **group_metrics(g)))
    write_table(folder / "final.csv", table)
    meta.update(excluded=sorted(excluded), final_sha256=sha256(folder / "final.csv"))
    write_json(folder / "manifest.json", meta)
    print("Checked", len(rows), "final-step episodes. Excluded", sorted(excluded))


def read_rows_for_extreme(source, label):
    return [r for r in read_rows(source / label / "pilot.jsonl") if r["profile"] == "extreme"]


if __name__ == "__main__":
    main()
