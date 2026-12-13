"""Compare rollout semantics at matched budgets and keep training-seed contrasts visible."""
import argparse
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_timeout import ARMS, DESIGN, check_training, unique_steps
from scripts.ppo_history import points, training_rows
from scripts.report_capacity import write_table
from scripts.report_ppo import audit, read_rows
from scripts.repro_common import provenance, sha256, write_json
from weaving.distillation import read


def pct(n, d):
    return round(100*n/d, 5)


def rates(rows):
    n = len(rows)
    counts = Counter(r["outcome"] for r in rows)
    if not n or counts["not_started"]:
        raise ValueError("Use non-empty paired valid rows")
    lane = sum("lane" in r["events"] for r in rows)
    weave = sum("0" in r["events"] for r in rows)
    if not n >= lane >= weave >= counts["success"]:
        raise ValueError("Invalid stages")
    return dict(n=n, success=counts["success"], lane_pct=pct(lane, n), weave_pct=pct(weave, n),
                success_pct=pct(counts["success"], n), timeout=counts["timeout"], miss=counts["miss"],
                no_valid_request=sum(r["requests"] == 0 for r in rows),
                missed_without_request=sum(r["outcome"] == "miss" and r["requests"] == 0 for r in rows),
                collision=counts["collision"], teleport=counts["teleport"],
                harsh=sum(r["harsh_brake_steps"] for r in rows),
                mean_return=round(statistics.mean(r["total_reward"] for r in rows), 6))


def contrast(left, right, draws):
    """Shape is (learning seeds, traffic seeds, tasks and profiles). Resample traffic only."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("Mismatched panels")
    delta = right.astype(float) - left
    by_traffic = delta.mean(axis=(0, 2))*100
    lo, hi = np.percentile(by_traffic[draws].mean(axis=1), [2.5, 97.5])
    changes = {f"delta_{s}": round(d.mean()*100, 5) for s, d in zip(DESIGN["training_seeds"], delta)}
    return dict(n=delta.size, control_pct=round(100*left.mean(), 5), finite_pct=round(100*right.mean(), 5),
                gain_only=int((delta > 0).sum()), loss_only=int((delta < 0).sum()),
                delta_pp=round(100*delta.mean(), 5), low=round(lo, 5), high=round(hi, 5), **changes)


def comparisons(pilot, choices, seeds):
    by_key = {(r["policy"], r["checkpoint"], r["profile"], r["task"], r["seed"]): r for r in pilot}
    if len(by_key) != len(pilot):
        raise ValueError("Repeated pilot result")
    excluded = {r["seed"] for r in pilot if r["outcome"] == "not_started"}
    valid = [s for s in seeds if s not in excluded]
    if not valid:
        raise ValueError("All traffic blocks excluded")
    spec = DESIGN["bootstrap"]
    draws = np.random.default_rng(spec["seed"]).integers(len(valid), size=(spec["draws"], len(valid)))
    cells = list(product(DESIGN["profiles"], DESIGN["tasks"]))
    drivers, effects = [], []
    for endpoint in ("fixed", "hard_selected"):
        for name, width in DESIGN["widths"].items():
            for group in [[cell] for cell in cells] + [cells]:
                arrays = []
                profile, task = ("all", "all") if len(group) > 1 else group[0]
                common = dict(endpoint=endpoint, width=width, profile=profile, task=task)
                for arm in ARMS:
                    samples = []
                    pooled = []
                    for s in DESIGN["training_seeds"]:
                        key = f"{arm}-{name}-{s}"
                        step = choices[key][endpoint]
                        rows = [by_key[key, step, p, t, seed] for seed in valid for p, t in group]
                        pooled.extend(rows)
                        samples.append(np.array([r["outcome"] == "success" for r in rows]).reshape(len(valid), -1))
                        drivers.append(dict(common, arm=arm, seed=s, step=step, **rates(rows)))
                    drivers.append(dict(common, arm=arm, seed="all", step=None, **rates(pooled)))
                    arrays.append(np.stack(samples))
                effects.append(dict(common, **contrast(*arrays, draws)))
    return drivers, effects, sorted(excluded)


def curves(folder, cfg, refs, choices):
    summaries, learning = [], []
    for key, spec in choices.items():
        label = spec["label"]
        name, s = label.split("-")
        source = folder.parent / spec["source"]
        entry = read(source / "manifest.json")["results"][label]
        train, partial = training_rows(source, cfg, label, entry)
        control = spec["arm"] == ARMS[0]
        if control and sha256(source / label / "train.jsonl") != refs[label]["log"]:
            raise ValueError("Changed training control")
        validation = folder.parent / spec["validation"] / label / "validation.jsonl"
        if sha256(validation) != spec["validation_hash"]:
            raise ValueError("Changed validation record")
        trial = read_rows(validation)
        base = dict(width=DESIGN["widths"][name], seed=int(s), arm=spec["arm"])
        for phase, rows in (("training", train), ("validation", trial)):
            for point in points(rows, 0, DESIGN["steps"], DESIGN["checkpoint_every"],
                                validation=phase == "validation"):
                learning.append(dict(base, phase=phase, **point))
        path = source / label / "timeout.jsonl"
        probes = read_rows(path) if not control and path.exists() else []
        timeout = [r for r in train if r["outcome"] == "timeout"]
        if not control and [(r["step"], r["seed"]) for r in timeout] != [(r["step"], r["seed"]) for r in probes]:
            raise ValueError("Missing or reordered timeout probes")
        adjustments = [p["omitted"] for p in probes]
        summaries.append(dict(base, n=len(train), unfinished=partial, timeout=len(timeout),
                              timeout_pct=pct(len(timeout), len(train)), selected=spec["hard_selected"],
                              prefix_episodes=None if control else entry["prefix_episodes"],
                              positive=sum(v > 0 for v in adjustments) if probes else None,
                              omitted_mean=round(statistics.mean(adjustments), 6) if probes else None,
                              omitted_min=min(adjustments, default=None), omitted_max=max(adjustments, default=None)))
    return summaries, learning


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="Fresh output directory for a new analysis of frozen results")
    args = p.parse_args()
    folder = args.folder.resolve()
    out = args.out or folder
    m = read(folder / "manifest.json")
    c = m["config"]
    trained = folder.parent / c["trained"]
    _, cfg, _, refs = check_training(trained)
    if (c["design"] != DESIGN or c["training_manifest"] != sha256(trained / "manifest.json")
            or m["selection_sha256"] != sha256(folder / "selection.json")
            or m["results"]["sha256"] != sha256(folder / "pilot.jsonl")):
        raise ValueError("Inputs changed")
    meta = provenance(dict(stage="timeout-report", design=DESIGN,
                           evaluation_manifest=sha256(folder / "manifest.json")), ["numpy"])
    choices = read(folder / "selection.json")
    pilot = read_rows(folder / "pilot.jsonl")
    audit(pilot, c["protocol"], "pilot", unique_steps(choices))
    drivers, effects, excluded = comparisons(pilot, choices, c["protocol"]["pilot"]["seeds"])
    summaries, learning = curves(folder, cfg, refs, choices)
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    meta.update(excluded_seed_blocks=excluded, tables={})
    for name, rows in (("drivers", drivers), ("effects", effects), ("curves", learning), ("exposure", summaries)):
        target = out / (name + ".csv")
        write_table(target, rows)
        meta["tables"][name] = sha256(target)
    write_json(out / "report_manifest.json", meta)
    print("Excluded", excluded, "contrasts", len(effects))


if __name__ == "__main__":
    main()
