"""Validate independent run records and aggregate the two upstream evaluations."""
import argparse
import json
import math
import statistics
from collections import Counter

from repro_common import ROOT, sha256, write_json


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(folder, task):
    data = load(folder / "manifest.json")
    expected = load(ROOT / f"configs/upstream/{task}.json")
    check(not data["dirty"] and len(data["git_sha"]) == 40, "Missing committed run revision")
    check(all(data["config"][k] == v for k, v in expected.items()), f"Unexpected {task} protocol")
    return data


def hopper(folder, replay):
    run = manifest(folder, "hopper")
    cfg = run["config"]
    # Original collection hooks observed the teacher during TD rollouts.
    if run["git_sha"] == "6d893e35ed9bc9eec3098d110257af5a98d90159" and not replay:
        raise ValueError("This run requires --td-replay for student-only learning curves")
    if replay:
        rerun = manifest(replay, "hopper")
        check(rerun["teacher_sha"] == run["git_sha"], "Inconsistent source of replayed teachers")
        for name, digest in rerun["input_sha256"].items():
            check(sha256(folder / name) == digest, f"Changed teacher input {name}")
    output = {"git_sha": run["git_sha"], "seeds": cfg["seeds"], "methods": {}}
    if replay:
        output["td_replay_sha"] = rerun["git_sha"]
    for method in ("teacher", "td", "sd", "ppd"):
        spec = cfg["teacher" if method == "teacher" else "student"]
        rollout = cfg["ppd"]["rollout"] if method == "ppd" else spec["rollout"]
        size = cfg["n_envs"] * rollout
        steps = math.ceil(spec["steps"] / size) * size
        scores = []
        curves = []
        for seed in cfg["seeds"]:
            directory = folder / str(seed)
            result = load(directory / "metrics.json")[method]
            if method == "td" and replay:
                directory = replay / str(seed)
                repeat = load(directory / "metrics.json")[method]
                check(repeat["returns"] == result["returns"], f"TD replay mismatch for {seed}")
                result = repeat
            check(result["seed"] == seed and result["steps"] == steps, f"Incomplete {seed}/{method}")
            check(len(result["returns"]) == cfg["eval_episodes"], "Incomplete final evaluation")
            check(result["eval_seed"] == seed + cfg["eval_seed_offset"], "Evaluation seed mismatch")
            scores.append(statistics.mean(result["returns"]))
            curve = [(r["steps"], r["eval_return"]) for r in records(directory / f"{method}.jsonl")
                     if "eval_return" in r]
            check(len(curve) == 4, f"Incomplete curve for {seed}/{method}")
            curves.append(curve)
        averages = []
        for points in zip(*curves):
            check(len({p[0] for p in points}) == 1, "Mismatched curve steps")
            averages.append([points[0][0], round(statistics.mean(p[1] for p in points), 3)])
        if method == "teacher":
            teacher_scores = scores
        retention = statistics.mean(score / teacher for score, teacher in zip(scores, teacher_scores))
        output["methods"][method] = {
            "steps": steps, "actor_params": result["actor_params"],
            "returns": [round(v, 3) for v in scores],
            "mean": round(statistics.mean(scores), 3), "sd": round(statistics.stdev(scores), 3),
            "paired_retention_percent": round(100 * retention, 3),
            "curve_steps_mean": averages,
        }
    return output


def darom(folder):
    run = manifest(folder, "darom")
    cfg = run["config"]
    summaries = load(folder / "summary.json")
    check([s["seed"] for s in summaries] == cfg["seeds"], "Unexpected evaluation seeds")
    totals = Counter()
    for summary in summaries:
        seed = summary["seed"]
        rows = records(folder / f"{seed}.jsonl")
        check(len(rows) == cfg["episodes"], "Missing DAROM episodes")
        check(all(r["episode"] == i and r["seed"] == seed * 10000 + i
                  for i, r in enumerate(rows)), "Repeated or missing episode seed")
        counts = Counter(row["outcome"] for row in rows)
        check(counts == summary["counts"], "Outcome count mismatch")
        totals.update(counts)
        for metric in ("return", "velocity", "acceleration", "jerk"):
            check(math.isclose(statistics.mean(row[metric] for row in rows), summary[metric]),
                  f"Incorrect mean {metric}")
    total = sum(totals.values())
    return {
        "git_sha": run["git_sha"], "seeds": cfg["seeds"], "episodes": total,
        "outcomes": dict(totals),
        "success_percent": round(100 * totals["Arrived"] / total, 4),
        "collision_percent": round(100 * totals["Collision"] / total, 4),
        "mean_return": round(statistics.mean(s["return"] for s in summaries), 4),
        "mean_velocity": round(statistics.mean(s["velocity"] for s in summaries), 4),
        "mean_jerk": round(statistics.mean(s["jerk"] for s in summaries), 4),
        "groups": summaries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hopper")
    parser.add_argument("--td-replay")
    parser.add_argument("--darom")
    args = parser.parse_args()
    if not (args.hopper or args.darom) or (args.td_replay and not args.hopper):
        parser.error("Specify --hopper [--td-replay] and/or --darom")
    if args.hopper:
        folder = ROOT / "runs/hopper" / args.hopper
        replay = ROOT / "runs/hopper" / args.td_replay if args.td_replay else None
        result = hopper(folder, replay)
        write_json(folder / "validated.json", result)
        print(json.dumps(result, indent=2))
    if args.darom:
        folder = ROOT / "runs/darom" / args.darom
        result = darom(folder)
        write_json(folder / "validated.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
