"""Paired stage, time, behavior and demand summaries for recorded audit runs."""
import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.audit_weaving import cases, check_row
from scripts.report_capacity import write_table
from scripts.repro_common import provenance, sha256, write_json
from weaving.distillation import read
from weaving.env import REWARD

TIMES = (30, 45, 60, 75, 90)
EVENTS = ("lane", "0", "10", "25", "50")
RESAMPLE = dict(seed=4217, draws=10000, unit="traffic seed", fixed_training_seeds=True)


def pct(a, n):
    return round(100*a/n, 5) if n else None


def avg(xs):
    return round(st.mean(xs), 5) if xs else None


def reached(row, event="50", deadline=45):
    return row["events"].get(event, math.inf) <= deadline


def outcome(row):
    return row["original"]["outcome"]


def verify(r):
    if outcome(r) == "not_started":
        return
    events = [r["events"].get(k, math.inf) for k in EVENTS]
    if (events != sorted(events) or (reached(r) != (outcome(r) == "success"))
            or reached(r, "50", 90) != (r["last"] == "success")
            or r["seconds"] > 90 or r["original"]["seconds"] > 45
            or (outcome(r) != "timeout" and r["last"] != outcome(r))):
        raise ValueError("Inconsistent stage order or outcome")
    c = Counter(r["counts"])
    if (c["accel"] + c["neutral"] + c["brake"] != c["pre"]
            or not c["blocked"] <= c["denied"] <= c["direct"] <= r["original"]["requests"]
            or not c["conflict_zero"] <= c["conflict"] <= c["adjacent"] <= c["pre"]
            or not math.isclose(sum(r["rewards"].values()), r["original"]["total_reward"], abs_tol=1e-8)):
        raise ValueError("Inconsistent exposure or reward totals")


def stages(rows):
    valid = [r for r in rows if outcome(r) != "not_started"]
    n = len(valid)
    results = Counter(map(outcome, valid))
    timeouts = [r for r in valid if outcome(r) == "timeout"]
    entered = [r for r in valid if reached(r, "lane")]
    late = [r for r in timeouts if reached(r, "lane")]
    tail = [r for r in timeouts if reached(r, "0")]
    record = dict(attempted=len(rows), valid=n, not_started=len(rows)-n, lane=len(entered),
                  weave=sum(reached(r, "0") for r in valid), complete=results["success"],
                  after_lane_timeout=len(late), miss=results["miss"])
    for name in ("lane", "weave", "complete", "after_lane_timeout", "miss"):
        record[name+"_pct"] = pct(record[name], n)
    record.update(timeout=len(timeouts), collision=results["collision"], teleport=results["teleport"],
                  timeout_given_lane_pct=pct(len(late), len(entered)), on_road_timeout=len(tail),
                  recovered=sum(r["last"] == "success" for r in timeouts),
                  recovered_lane=sum(r["last"] == "success" for r in late),
                  recovered_road=sum(r["last"] == "success" for r in tail),
                  recovered_by50s=sum(reached(r, "50", 50) for r in timeouts),
                  timeout90=sum(r["last"] == "timeout" for r in valid),
                  miss90=sum(r["last"] == "miss" for r in valid),
                  teleport90=sum(r["last"] == "teleport" for r in valid),
                  collision90=sum(r["last"] == "collision" for r in valid),
                  early_timeout=sum(reached(r, "lane", 10) for r in timeouts),
                  off_target_timeout=sum((r["original"]["final_lane"] > 0) != (r["task"] == "A")
                                         for r in late),
                  schedule_exceeded=sum(r["beyond_schedule"] for r in valid),
                  delay_after_lane_s=avg([r["original"]["seconds"]-r["events"]["lane"] for r in entered]))
    for t in TIMES:
        record[f"sr{t}"] = pct(sum(reached(r, "50", t) for r in valid), n)
    for d in ("10", "25"):
        record[f"sr_{d}m"] = pct(sum(reached(r, d) for r in valid), n)
    return record


def behavior(rows):
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    c = counts
    return dict(n=len(rows), pre=c["pre"], adjacent=c["adjacent"],
                accel_pct=pct(c["accel"], c["pre"]), neutral_pct=pct(c["neutral"], c["pre"]),
                brake_pct=pct(c["brake"], c["pre"]), remaining_m=avg_ratio(c["remaining"], c["pre"]),
                front_n=c["front"], front_m=avg_ratio(c["front_m"], c["front"]),
                rear_n=c["rear"], rear_m=avg_ratio(c["rear_m"], c["rear"]),
                tight=c["tight"], tight_accel_pct=pct(c["tight_accel"], c["tight"]),
                tight_brake_pct=pct(c["tight_brake"], c["tight"]),
                requests=sum(r["original"]["requests"] for r in rows),
                requested=sum(r["original"]["requests"] > 0 for r in rows),
                changed=sum(r["original"]["changes"] > 0 for r in rows),
                direct=c["direct"], tried=sum(bool(r["counts"].get("direct")) for r in rows),
                first_request_m=avg([r["counts"]["first_request_m"] for r in rows if r["counts"].get("direct")]),
                denied=c["denied"], blocked=c["blocked"], leader=c["leader"], follower=c["follower"],
                short=c["short"], overlap=c["overlap"], conflict=c["conflict"],
                clear_here=c["conflict_clear_here"], risk_zero=c["conflict_zero"],
                steps=c["decisions"], queue=c["queued"], post=c["post"], queue_after=c["queued_after"],
                any_queue=sum(bool(r["counts"].get("queued")) for r in rows),
                any_queue_after=sum(bool(r["counts"].get("queued_after")) for r in rows),
                slow=c["slow"], harsh=sum(r["original"]["harsh_brake_steps"] for r in rows),
                emergency=sum(r["original"]["emergency_stops"] for r in rows))


def avg_ratio(x, n):
    return round(x/n, 5) if n else None


def shared(rows):
    by_seed = defaultdict(list)
    for r in rows:
        if outcome(r) != "not_started":
            by_seed[r["seed"]].append(r)
    out = dict(valid_seeds=len(by_seed))
    for t in TIMES:
        none = [s for s, group in by_seed.items() if not any(reached(r, "50", t) for r in group)]
        out[f"none{t}"] = len(none)
        out[f"all{t}"] = sum(all(reached(r, "50", t) for r in group) for group in by_seed.values())
        if t in (45, 90):
            out[f"seeds{t}"] = " ".join(map(str, sorted(none)))
    starts = [g[0]["original"] for g in by_seed.values()]
    main = sum(r["inserted"].get(k, 0) for r in starts for k in ("F1", "F2"))
    out.update(vehicles=avg([r["vehicles_at_start"] for r in starts]),
               halted=avg([r["halted_at_start"] for r in starts]),
               start_s=avg([r["start_s"] for r in starts]),
               inserted_pct=pct(sum(sum(r["inserted"].values()) for r in starts),
                                sum(sum(r["scheduled"].values()) for r in starts)),
               exit_pct=pct(sum(r["inserted"].get("F2", 0) for r in starts), main))
    return out


def paired(groups, seeds):
    """Cluster bootstrap of paired contrasts on the same traffic states, conditional on fitted actors."""
    rng = np.random.default_rng(RESAMPLE["seed"])
    draws = rng.integers(len(seeds), size=(RESAMPLE["draws"], len(seeds)))
    out = []
    for name in ("ppd", "sd10"):
        left, right = (groups["extreme", "B", name + suffix] for suffix in ("", "_accel"))
        for event, deadline in [("lane", 45), ("0", 45)] + [("50", t) for t in TIMES]:
            vectors = []
            for g in (left, right):
                by_seed = defaultdict(list)
                for r in g:
                    if outcome(r) != "not_started":
                        by_seed[r["seed"]].append(reached(r, event, deadline))
                vectors.append({s: st.mean(v) for s, v in by_seed.items()})
            if vectors[0].keys() != vectors[1].keys():
                raise ValueError("Unpaired traffic")
            diff = np.array([vectors[1][s]-vectors[0][s] for s in seeds if s in vectors[0]]) * 100
            if not len(diff):
                continue
            indices = draws if len(diff) == len(seeds) else rng.integers(len(diff), size=(len(draws), len(diff)))
            lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            out.append(dict(base=name, event=event, deadline=deadline, seeds=len(diff),
                            change_pp=round(diff.mean(), 5), lo=round(lo, 5), hi=round(hi, 5)))
    return out


def summarize(rows, cfg):
    groups, drivers, traffic = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        verify(r)
        p, t, k = r["profile"], r["task"], r["policy"]
        groups[p, t, cfg["actors"][k]["model"]].append(r)
        drivers[p, t, k].append(r)
        traffic[p, t].append(r)
    tables = defaultdict(list)
    for (p, t, k), group in drivers.items():
        tables["drivers"].append(dict(profile=p, task=t, policy=k, **stages(group)))
    for (p, t), group in traffic.items():
        tables["traffic"].append(dict(profile=p, task=t, drivers=len({r["policy"] for r in group}),
                                      **shared(group)))
    passed = {(p, t, r["seed"]) for (p, t), group in traffic.items()
              for r in group if outcome(r) == "success"}
    for (p, t, m), group in groups.items():
        base = dict(profile=p, task=t, model=m)
        tables["stages"].append(dict(base, **stages(group)))
        valid = [r for r in group if outcome(r) != "not_started"]
        if not valid:
            continue
        subsets = {"all": valid}
        if (p, t) == ("extreme", "B"):
            subsets.update(miss=[r for r in valid if outcome(r) == "miss"],
                           timeout=[r for r in valid if outcome(r) == "timeout"],
                           success=[r for r in valid if outcome(r) == "success"])
        for label, subset in subsets.items():
            if subset:
                other = sum((p, t, r["seed"]) in passed and outcome(r) != "success" for r in subset)
                tables["behavior"].append(dict(base, subset=label, failures_with_passing_peer=other,
                                               **behavior(subset)))
        for phase in ("pre_rewards", "rewards"):
            parts = {k: avg([r[phase].get(k, 0) for r in valid]) for k in REWARD}
            tables["rewards"].append(dict(base, phase=phase, **parts,
                                          total=avg([sum(r[phase].values()) for r in valid])))
    if not cfg["smoke"]:
        tables["paired"] = paired(groups, cfg["seeds"])
    return tables


def report(folder):
    meta = read(folder / "manifest.json")
    cfg = meta["config"]
    raw = folder / "episodes.jsonl"
    if (cfg["stage"] != "weaving-audit" or meta["results"]["sha256"] != sha256(raw)
            or cfg["deadlines"] != list(TIMES) or cfg["distances"] != [0, 10, 25, 50]):
        raise ValueError("Unexpected audit source or protocol")
    m = provenance(dict(stage="audit-report", source_sha=meta["git_sha"], bootstrap=RESAMPLE,
                        source_manifest=sha256(folder / "manifest.json")), ["numpy"])
    remaining = set(cases(cfg))
    starts, rows = {}, []
    with raw.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            remaining.remove(check_row(row, {}, starts))
            rows.append(row)
    if remaining or len(rows) != meta["results"]["attempted"]:
        raise ValueError("Incomplete audit")
    tables = summarize(rows, cfg)
    m["tables"] = {}
    for name, data in tables.items():
        target = folder / (name + ".csv")
        write_table(target, data)
        m["tables"][name] = sha256(target)
    write_json(folder / "report_manifest.json", m)
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
