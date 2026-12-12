"""Audit paired capacity runs and write compact, per-seed plot source tables."""
import argparse
import csv
import json
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.report_ppo import read_rows, report
from scripts.repro_common import write_json
from weaving.capacity import candidates


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_results(pilot, cfg, reference, target, profile):
    """Match the scenario seed, task and learning seed for each comparison."""
    per_seed = []
    for seed in cfg["training_seeds"]:
        def success(name):
            return {(r["task"], r["seed"]): r["outcome"] == "success"
                    for r in pilot[f"{name}-{seed}"] if r["profile"] == profile}
        ref, new = success(reference), success(target)
        if not ref or ref.keys() != new.keys():
            raise ValueError("Incomplete pairs")
        gains = sum(new[k] and not ref[k] for k in ref)
        losses = sum(ref[k] and not new[k] for k in ref)
        per_seed.append(dict(seed=seed, n=len(ref), gains=gains, losses=losses,
                             delta_pp=100 * (gains - losses) / len(ref)))
    return dict(reference=reference, target=target, profile=profile, per_seed=per_seed,
                mean_delta_pp=statistics.mean(s["delta_pp"] for s in per_seed))


def tables(folder, latency=None):
    manifest = read(folder / "manifest.json")
    if manifest["config"]["stage"] != "capacity-evaluation":
        raise ValueError("Supply a capacity evaluation")
    checked = report(folder)
    selected = read(folder / "selection.json")
    choice = read(folder / "decision.json")
    cfg = manifest["config"]["protocol"]
    if latency:
        speed = read(latency / "summary.json")
        if read(latency / "manifest.json")["config"]["selection_sha256"] != manifest["selection_sha256"]:
            raise ValueError("Benchmark belongs to a different selection")
    excluded = set(map(tuple, checked["excluded_blocks"]))
    pilot = {}
    results, curves = [], []
    for name, seed in product(cfg["widths"], cfg["training_seeds"]):
        label = f"{name}-{seed}"
        model = selected[label]
        base = dict(model=name, width=cfg["widths"][name], seed=seed, actor_parameters=model["parameters"],
                    actor_bytes=model["actor_bytes"], budget=candidates(cfg, name)[-1],
                    selected_step=model["selected"]["step"])
        for score in model["scores"]:
            curves.append(dict(base, step=score["step"], n=score["n"], success=score["success"],
                               return_mean=round(score["mean_return"], 5)))
        if latency:
            sample = speed[label]
            if sample["sha256"] != model["actor_sha256"]:
                raise ValueError(f"Latency hash mismatch for {label}")
            base.update(p50_us=sample["p50_us"], p95_us=sample["p95_us"])
        rows = read_rows(folder / label / "pilot.jsonl")
        pilot[label] = [r for r in rows if (r["profile"], r["seed"]) not in excluded]
        for profile in cfg["pilot"]["profiles"]:
            group = [r for r in pilot[label] if r["profile"] == profile]
            counts = Counter(r["outcome"] for r in group)
            by_task = {t: sum(r["task"] == t and r["outcome"] == "success" for r in group)
                       for t in cfg["tasks"]}
            metrics = {k: round(statistics.mean(r[k] for r in group), 5)
                       for k in ("seconds", "mean_abs_jerk", "mean_speed", "invalid", "unfulfilled",
                                 "requests", "changes", "total_reward", "min_ttc_s")}
            results.append(dict(base, profile=profile, n=len(group), success=counts["success"],
                                success_a=by_task["A"], success_b=by_task["B"], miss=counts["miss"],
                                timeout=counts["timeout"], collision=counts["collision"],
                                teleport=counts["teleport"], **metrics))
    pairs = [("teacher", "extended")]
    pairs += [(choice["teacher"], n) for n in cfg["widths"] if n != choice["teacher"]
              and (choice["teacher"], n) not in pairs]
    checked["comparisons"] = [paired_results(pilot, cfg, ref, target, p)
                              for ref, target in pairs for p in cfg["pilot"]["profiles"]]
    return checked, curves, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--latency", type=Path)
    args = parser.parse_args()
    summary, curves, results = tables(args.folder, args.latency)
    write_json(args.folder / "summary.json", summary)
    write_table(args.folder / "validation.csv", curves)
    write_table(args.folder / "capacity.csv", results)
    print("Validation / attempted / paired", summary["validation_n"], summary["pilot_n"], summary["paired_n"])
    for name in dict.fromkeys(r["model"] for r in results):
        for p in dict.fromkeys(r["profile"] for r in results):
            rates = [r["success"] / r["n"] * 100 for r in results if r["model"] == name and r["profile"] == p]
            print(name, p, round(statistics.mean(rates), 2), [round(x, 2) for x in rates])
