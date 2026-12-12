"""Audit student-state forks and summarize paired changes within each training seed."""
import argparse
import math
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.report_capacity import write_table
from scripts.report_distill import checked_inputs
from scripts.report_ppo import read_rows
from scripts.report_weaving import START_FIELDS
from scripts.repro_common import provenance, sha256, write_json
from weaving.distillation import read
from weaving.exit_diagnosis import first_conflicts, probes, protocol
from weaving.observations import ACTIONS

OUTCOMES = ("success", "miss", "timeout", "collision", "teleport")


def verify_episodes(spec, rows):
    expected = set(product(spec["labels"], spec["tasks"], spec["seeds"]))
    starts, episodes, excluded = {}, {}, set()
    for r in rows:
        key = r["policy"], r["task"], r["seed"]
        if key not in expected or r["profile"] != spec["profile"]:
            raise ValueError(f"Unexpected episode {key}")
        expected.remove(key)
        if r["outcome"] == "not_started":
            start = ("not_started", r["reason"])
            excluded.add(r["seed"])
        else:
            t = r["trace"]
            if (r["outcome"] not in OUTCOMES or t[0]["hash"] != r["start_hash"] or
                    not math.isclose(sum(s["dt"] for s in t), r["seconds"])):
                raise ValueError(f"Inconsistent episode {key}")
            start = tuple(r[k] for k in (*START_FIELDS, "start_hash"))
            for s in t:
                after = r["entered_at"] is not None and s["t"] >= r["entered_at"]
                if s["phase"] != ("after" if after else "before") or s["dt"] <= 0:
                    raise ValueError(f"Inconsistent phase {key}")
            episodes[key] = r
        if start != starts.setdefault(key[1:], start):
            raise ValueError(f"Different starting states {key}")
    if expected:
        raise ValueError("Incomplete episode grid")
    return episodes, excluded


def verify_probes(spec, episodes, branches):
    task = spec["probe_task"]
    expected = {}
    for (label, t, seed), r in episodes.items():
        if t != task or label.split("-")[0] not in spec["drivers"]:
            continue
        triggers = first_conflicts(r["trace"], spec)
        for ref, phase, duration in probes(spec):
            expected[label, seed, ref, phase, duration] = triggers.get((ref, phase))
    checked = {}
    for b in branches:
        key = b["policy"], b["seed"], b["reference"], b["phase"], b["duration"]
        if (b["task"] != task or key not in expected or b["trigger"] != expected.pop(key)
                or b["outcome"] not in OUTCOMES):
            raise ValueError(f"Unexpected probe {key}")
        if b["trigger"] is None:
            original = episodes[b["policy"], task, b["seed"]]
            if b["steps"] or any(original[k] != b[k] for k in ("outcome", "seconds", "changes")):
                raise ValueError("A no-op changed the baseline")
        elif b["steps"] < 1 or (b["duration"] == "once" and b["steps"] != 1):
            raise ValueError("Wrong probe duration")
        checked[key] = b
    if expected:
        raise ValueError("Missing probes")
    return checked


def average(values):
    return round(statistics.mean(values), 6) if values else None


def movement(r):
    trace = r["trace"]
    pre = [s for s in trace if s["phase"] == "before"]
    post = [s for s in trace if s["phase"] == "after"]
    direction = 1 if r["task"] == "A" else -1
    first_gap = next((s for s in pre if s["opening"]), None)
    first_request = next((s for s in pre if not s["invalid"] and ACTIONS[s["action"]][1] == direction), None)
    return dict(
        first_gap_s=first_gap["t"] if first_gap else None,
        first_request_s=first_request["t"] if first_request else None,
        entry_s=r["entered_at"], entry_remaining_m=r["entered_remaining"],
        entry_before_opening=r["entered_at"] is not None and first_gap is None,
        post_slow_s=sum(s["dt"] for s in post if s["slow"]),
        post_queue_s=sum(s["dt"] for s in post if s["queue"]),
        post_s=sum(s["dt"] for s in post),
        pre_queue_s=sum(s["dt"] for s in pre if s["queue"]))


def outcomes(group):
    counts = Counter(r["outcome"] for r in group)
    return dict(n=len(group), **{k: counts[k] for k in OUTCOMES})


def movement_summary(group):
    data = [movement(r) for r in group]
    def measured(key):
        return [r[key] for r in data if r[key] is not None]
    entered = [r for r in data if r["entry_s"] is not None]
    return dict(**outcomes(group), entered=len(entered), opening_seen=len(measured("first_gap_s")),
                request_seen=len(measured("first_request_s")),
                entry_before_opening=sum(r["entry_before_opening"] for r in data),
                first_gap_s=average(measured("first_gap_s")), first_request_s=average(measured("first_request_s")),
                entry_s=average(measured("entry_s")), entry_remaining_m=average(measured("entry_remaining_m")),
                post_queue_s=average([r["post_queue_s"] for r in entered]),
                post_slow_s=average([r["post_slow_s"] for r in entered]),
                post_s=average([r["post_s"] for r in entered]),
                pre_queue_s=average(measured("pre_queue_s")),
                timeout_after=sum(r["outcome"] == "timeout" and r["entered_at"] is not None for r in group),
                miss_before=sum(r["outcome"] == "miss" and r["entered_at"] is None for r in group))


def contrast(pairs):
    """Include both unchanged and harmed cases. Positive deltas favor the intervention."""
    gains = sum(a["outcome"] != "success" and b["outcome"] == "success" for a, b in pairs)
    losses = sum(a["outcome"] == "success" and b["outcome"] != "success" for a, b in pairs)
    changes = [b for a, b in pairs]
    return dict(**outcomes(changes), baseline_success=sum(a["outcome"] == "success" for a, b in pairs),
                gains=gains, losses=losses, delta_pp=round(100 * (gains - losses) / len(pairs), 6) if pairs else None)


def tables(spec, episodes, branches, seeds):
    if not seeds:
        raise ValueError("No complete traffic blocks")
    driving, effects, decisions, trust = [], [], [], []
    for label, task in product(spec["labels"], spec["tasks"]):
        model, _, seed = label.partition("-")
        base = dict(model=model, training_seed=seed, task=task)
        group = [episodes[label, task, s] for s in seeds]
        driving.append(dict(base, subset="all", **movement_summary(group)))
        if task != spec["probe_task"]:
            continue
        for outcome in ("success", "timeout", "miss"):
            driving.append(dict(base, subset=outcome,
                                **movement_summary([r for r in group if r["outcome"] == outcome])))
        if model not in spec["drivers"]:
            continue
        for ref, phase in product(spec["references"], spec["phases"]):
            points = [s[ref] for r in group for s in r["trace"] if s["phase"] == phase]
            decisions.append(dict(base, reference=ref, phase=phase, decisions=len(points),
                                  different=sum(s["different"] for s in points),
                                  lateral=sum(s["lateral"] for s in points),
                                  longitudinal=sum(s["longitudinal"] for s in points)))
        for ref, phase, duration in probes(spec):
            pairs = [(r, branches[label, r["seed"], ref, phase, duration]) for r in group]
            meta = dict(base, reference=ref, phase=phase, duration=duration)
            effects.append(dict(meta, triggered=sum(b["trigger"] is not None for a, b in pairs),
                                **contrast(pairs)))
            if ref == "teacher":
                for high in (False, True):
                    subset = [(a, b) for a, b in pairs if b["trigger"] is not None and
                              (a["trace"][b["trigger"]][ref]["confidence"] >= spec["high_confidence"]) == high]
                    trust.append(dict(meta, high=high, **contrast(subset)))
    return dict(driving=driving, effects=effects, decisions=decisions, confidence=trust)


def audit(folder):
    m = read(folder / "manifest.json")
    c = m["config"]
    if c["stage"] != "exit-diagnosis" or "results" not in m:
        raise ValueError("Incomplete run")
    prior = folder.parent / c["evaluated"]
    old, _, selected, _, _ = checked_inputs(prior, None)
    spec = protocol(c["protocol"]["smoke"])
    if (spec != c["protocol"] or c["evaluation_manifest_sha256"] != sha256(prior / "manifest.json")
            or old["selection_sha256"] != c["selection_sha256"]
            or c["actors"] != {k: selected[k]["actor_sha256"] for k in spec["labels"] if k != "gap"}
            or any(c[k] != old["config"][k] for k in ("road", "control", "demand", "actions"))):
        raise ValueError("Protocol or deployment lineage changed")
    for name in ("episodes", "branches"):
        if sha256(folder / f"{name}.jsonl") != m["results"]["sha256"][name]:
            raise ValueError(f"Changed {name}")
    rows = read_rows(folder / "episodes.jsonl")
    episodes, excluded = verify_episodes(spec, rows)
    branches = verify_probes(spec, episodes, read_rows(folder / "branches.jsonl"))
    counts = dict(episodes=len(rows), branches=len(branches),
                  replays=sum(r["trigger"] is not None for r in branches.values()))
    if any(m["results"][k] != v for k, v in counts.items()):
        raise ValueError("Unexpected record count")
    seeds = sorted(set(spec["seeds"]) - excluded)
    return dict(counts, excluded=sorted(excluded), paired_seeds=len(seeds)), tables(spec, episodes, branches, seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    source = read(folder / "manifest.json")
    config = dict(stage="exit-report", protocol=source["config"]["protocol"],
                  source_manifest_sha256=sha256(folder / "manifest.json"), run_sha=source["git_sha"])
    meta = provenance(config, ["numpy", "torch", "libsumo", "gymnasium"])
    results, data = audit(folder)
    for name, records in data.items():
        write_table(folder / f"{name}.csv", records)
    meta["results"] = results
    meta["sha256"] = {k: sha256(folder / f"{k}.csv") for k in data}
    write_json(folder / "report_manifest.json", meta)
    print(results)


if __name__ == "__main__":
    main()
