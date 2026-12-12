"""Audit initial conditions and summarize the paired SUMO pilot by learning seed."""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import summarize
from scripts.report_weaving import START_FIELDS
from scripts.repro_common import sha256, write_json
from weaving.capacity import candidates, choose_pair


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit(rows, cfg, split, expected):
    """Require one row per (model, checkpoint, scenario) and identical pre-action starts."""
    grid = set(product(cfg[split]["profiles"], cfg["tasks"], cfg[split]["seeds"]))
    remaining = set(product(expected, grid))
    starts = {}
    for row in rows:
        scenario = row["profile"], row["task"], row["seed"]
        item = (row["policy"], row["checkpoint"]), scenario
        outcomes = {"success", "miss", "timeout", "collision", "teleport"}
        if split == "pilot":
            outcomes.add("not_started")
        if item not in remaining or row["outcome"] not in outcomes:
            raise ValueError(f"Unexpected, invalid or repeated episode: {item}")
        remaining.remove(item)
        start = (("not_started", row["reason"]) if row["outcome"] == "not_started"
                 else tuple(row[key] for key in (*START_FIELDS, "start_hash")))
        if start != starts.setdefault(scenario, start):
            raise ValueError(f"Unmatched initial state: {item}")
    if remaining:
        raise ValueError(f"{len(remaining)} missing {split} episodes")


def excluded_blocks(rows):
    # Keep the same traffic seeds in A and B, exactly as in stage two.
    return {(r["profile"], r["seed"]) for r in rows if r["outcome"] == "not_started"}


def paired(rows, cfg):
    excluded = excluded_blocks(rows)
    by_key = {(r["policy"], r["profile"], r["task"], r["seed"]): r["outcome"] == "success"
              for r in rows}
    reports = {}
    for profile in cfg["pilot"]["profiles"]:
        per_seed = []
        for seed in cfg["training_seeds"]:
            pairs = [(by_key[f"teacher-{seed}", profile, task, s], by_key[f"small-{seed}", profile, task, s])
                     for task, s in product(cfg["tasks"], cfg["pilot"]["seeds"])
                     if (profile, s) not in excluded]
            if not pairs:
                raise ValueError(f"No complete paired seeds for {profile}")
            teacher, student = zip(*pairs)
            per_seed.append(dict(seed=seed, n=len(pairs), teacher=sum(teacher), small=sum(student),
                                 teacher_only=pairs.count((True, False)), small_only=pairs.count((False, True)),
                                 delta_pp=(sum(teacher) - sum(student)) * 100 / len(pairs)))
        group = dict(by_seed=per_seed)
        for metric in ("teacher", "small", "delta_pp"):
            data = [r[metric] if metric == "delta_pp" else 100 * r[metric] / r["n"] for r in per_seed]
            group[metric] = dict(mean=statistics.mean(data),
                                 sd=statistics.stdev(data) if len(data) > 1 else None)
        reports[profile] = group
    return reports


def report(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    stage = manifest["config"]["stage"]
    if stage not in {"ppo-evaluation", "capacity-evaluation"} or "results" not in manifest:
        raise ValueError("Evaluation is incomplete")
    cfg = manifest["config"]["protocol"]
    path = folder / "selection.json"
    if sha256(path) != manifest["selection_sha256"]:
        raise ValueError("Modified selection")
    selected = json.loads(path.read_text(encoding="utf-8"))
    labels = {f"{name}-{seed}" for name, seed in product(cfg["widths"], cfg["training_seeds"])}
    if set(selected) != labels:
        raise ValueError("Missing model")
    if stage == "capacity-evaluation":
        decision = folder / "decision.json"
        if (sha256(decision) != manifest["decision_sha256"] or
                choose_pair(cfg, selected) != json.loads(decision.read_text(encoding="utf-8"))):
            raise ValueError("Inconsistent validation recommendation")
    steps = {k: (candidates(cfg, m["name"]) if stage == "capacity-evaluation" else
                 range(cfg["checkpoint_every"], cfg["total_steps"] + 1, cfg["checkpoint_every"]))
             for k, m in selected.items()}
    validation_n, final = audit_selection(folder, cfg, selected, steps)
    final.update(dict.fromkeys(manifest["config"]["references"]))
    pilot, failures = audit_pilot(folder, manifest, final)
    excluded = excluded_blocks(pilot)
    complete = [r for r in pilot if (r["profile"], r["seed"]) not in excluded]
    return dict(validation_n=validation_n, pilot_n=len(pilot), selected=final,
                not_started=[r for r in pilot if r["outcome"] == "not_started"],
                excluded_blocks=sorted(excluded), paired_n=len(complete),
                paired=paired(pilot, cfg), by_task=summarize(complete),
                all_attempts_by_task=summarize(pilot), failures=failures)


def audit_selection(folder, cfg, selected, steps_by_label):
    """Recompute every validation ranking on matched pre-action states."""
    expected, validation = [], []
    final = {}
    for label, model in selected.items():
        if sha256(folder / label / "actor.pt") != model["actor_sha256"]:
            raise ValueError(f"Modified actor {label}")
        rows = read_rows(folder / label / "validation.jsonl")
        validation.extend(rows)
        scores = []
        steps = steps_by_label[label]
        expected.extend((label, step) for step in steps)
        for step in steps:
            trial = [r for r in rows if r["checkpoint"] == step]
            counts = Counter(r["outcome"] for r in trial)
            scores.append((counts["success"], -counts["collision"],
                           statistics.mean(r["total_reward"] for r in trial), -step))
        saved = [(s["success"], -s["collision"], s["mean_return"], -s["step"]) for s in model["scores"]]
        if scores != saved or any(s["n"] != len(rows) // len(steps) for s in model["scores"]):
            raise ValueError(f"Invalid validation curve: {label}")
        best = max(scores)
        if best != (model["selected"]["success"], -model["selected"]["collision"],
                    model["selected"]["mean_return"], -model["selected"]["step"]):
            raise ValueError(f"Incorrect validation choice: {label}")
        final[label] = -best[-1]
    audit(validation, cfg, "validation", expected)
    return len(validation), final


def audit_pilot(folder, manifest, final):
    cfg = manifest["config"]["protocol"]
    pilot = []
    for label in final:
        rows = read_rows(folder / label / "pilot.jsonl")
        if Counter(r["outcome"] for r in rows) != manifest["results"][label]["counts"]:
            raise ValueError(f"Pilot outcomes differ from manifest: {label}")
        pilot.extend(rows)
    audit(pilot, cfg, "pilot", final.items())
    failures = defaultdict(Counter)
    for label in final:
        for r in read_rows(folder / label / "failures.jsonl"):
            moves = sum(bool(step["actual_delta"]) for step in r["trace"])
            category = "never_changed" if moves == 0 else "changed_once" if moves == 1 else "multiple_changes"
            failures[label][f"{r['profile']}/{r['outcome']}/{category}"] += 1
        actual = sum(r["outcome"] not in {"success", "not_started"} for r in pilot if r["policy"] == label)
        if sum(failures[label].values()) != actual:
            raise ValueError("Failure traces are incomplete")
    return pilot, dict(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    output = report(args.folder)
    write_json(args.folder / "summary.json", output)
    print("Checked", output["validation_n"], "validation and", output["pilot_n"], "pilot episodes")
    for profile, result in output["paired"].items():
        print(profile, {k: v for k, v in result.items() if k != "by_seed"})
