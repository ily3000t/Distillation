"""Rebuild historical PPO decision-step curves without running a simulator or learner."""
import argparse
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.evaluate_capacity import inputs
from scripts.report_capacity import write_table
from scripts.report_ppo import audit_selection, read_rows
from scripts.repro_common import ROOT, provenance, sha256, write_json
from weaving.capacity import candidates, extension_stream
from weaving.distillation import read
from weaving.observations import CONTROL
from weaving.protocol import fixed_config, protocol, training_stream

BIN = 4096


def decisions(seconds):
    ticks = round(seconds / CONTROL["step_s"])
    if not 0 < seconds <= CONTROL["deadline_s"] or abs(ticks * CONTROL["step_s"] - seconds) > 1e-6:
        raise ValueError("Time off simulation grid")
    interval = CONTROL["decision_steps"]
    return (ticks + interval - 1) // interval


def timeline(log, stream, start, stop, counts):
    """An episode belongs to the bin of its last action. The trailing reset may be partial."""
    active, cursor, rows = None, start, []
    for r in read_rows(log):
        case = tuple(r[k] for k in ("profile", "task", "seed"))
        if r["event"] == "reset":
            if active or case != next(stream):
                raise ValueError("Different traffic sequence or repeated reset")
            active = case
        elif r["event"] == "end" and case == active:
            cursor += decisions(r["seconds"])
            rows.append(dict(r, step=cursor))
            active = None
        else:
            raise ValueError("Unmatched episode")
    if (not rows or active is None or not 0 <= stop-cursor < decisions(CONTROL["deadline_s"])
            or Counter(r["outcome"] for r in rows) != Counter(counts)):
        raise ValueError("Incomplete episode log or budget mismatch")
    return rows, stop-cursor


def training_rows(folder, cfg, label, record, base=None):
    name, seed = label.split("-")
    stream = training_stream(cfg, int(seed))
    start = 0
    if name == "extended":
        _, stream = extension_stream(cfg, int(seed), base / f"teacher-{seed}" / "train.jsonl")
        start = cfg["total_steps"]
    return timeline(folder / label / "train.jsonl", stream, start, record["steps"], record["outcomes"])


def summarize(rows):
    if not rows:
        raise ValueError("Empty interval")
    results = {}
    for task in ("all", "A", "B"):
        subset = [r for r in rows if task == "all" or r["task"] == task]
        if not subset:
            raise ValueError("Missing task")
        n = len(subset)
        c = Counter(r["outcome"] for r in subset)
        if sum(c[k] for k in ("success", "miss", "timeout", "collision", "teleport")) != n:
            raise ValueError("Unknown outcome")
        results[task] = dict(n=n, success=c["success"], miss=c["miss"], timeout=c["timeout"],
                             collision=c["collision"], teleport=c["teleport"],
                             success_pct=round(100*c["success"]/n, 6),
                             mean_return=round(statistics.mean(r["total_reward"] for r in subset), 7))
    return results


def points(rows, start, stop, interval, *, validation=False):
    for step in range(start + interval, stop + 1, interval):
        block = ([r for r in rows if r["checkpoint"] == step] if validation else
                 [r for r in rows if step-interval < r["step"] <= step])
        for task, stats in summarize(block).items():
            yield dict(step=step, task=task, **stats)


def validated(path, cfg, training, capacity):
    m = read(path / "manifest.json")
    c = m["config"]
    if (not m.get("results") or c["protocol"] != fixed_config(cfg)
            or c["training_manifest_sha256"] != sha256(training / "manifest.json")
            or sha256(path / "selection.json") != m["selection_sha256"]):
        raise ValueError("Unexpected validation lineage")
    selection = read(path / "selection.json")
    steps = {f"{name}-{s}": (candidates(cfg, name) if capacity else
             list(range(cfg["checkpoint_every"], cfg["total_steps"]+1, cfg["checkpoint_every"])))
             for name, s in product(cfg["widths"], cfg["training_seeds"])}
    if selection.keys() != steps.keys():
        raise ValueError("Missing validation driver")
    audit_selection(path, c["protocol"], selection, steps)
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--capacity", default="capacity-eval-v1")
    p.add_argument("--pilot", default="ppo-pilot-eval-v2")
    args = p.parse_args()
    if any(not v or Path(v).name != v or v in (".", "..") for v in vars(args).values()):
        p.error("Use local run names")
    root = ROOT / "runs" / "weaving"
    cap, pilot, out = (root / v for v in (args.capacity, args.pilot, args.run))
    trained = root / read(cap / "manifest.json")["config"]["trained"]
    sources, cfg, meta = inputs(trained)
    base = root / meta["config"]["base"]
    panels = [(cap, cfg, trained, "capacity"), (pilot, protocol(), base, "pilot")]
    config = dict(stage="ppo-history", window=BIN, protocol=fixed_config(cfg),
                  sources={x.name: sha256(x / "manifest.json") for x in (trained, base, cap, pilot)})
    m = provenance(config, ["numpy", "gymnasium", "libsumo"])
    logs, train, validation, checks = {}, [], [], []
    for label, folder in sorted(sources.items()):
        entry = read(folder / "manifest.json")["results"][label]
        rows, unfinished = training_rows(folder, cfg, label, entry, base)
        name, seed = label.split("-")
        fields = dict(model=name, width=cfg["widths"][name], seed=int(seed))
        start = entry["steps"]-cfg["total_steps"]
        logs[f"{folder.name}/{label}"] = sha256(folder / label / "train.jsonl")
        train.extend(dict(fields, **point) for point in points(rows, start, entry["steps"], BIN))
        checks.append(dict(fields, episodes=len(rows), unfinished_steps=unfinished,
                           timeouts=sum(r["outcome"] == "timeout" for r in rows)))
    for path, panel, source, panel_name in panels:
        for label, steps in validated(path, panel, source, panel_name == "capacity").items():
            name, seed = label.split("-")
            log = path / label / "validation.jsonl"
            logs[f"{path.name}/{label}"] = sha256(log)
            fields = dict(panel=panel_name, model=name, width=cfg["widths"][name], seed=int(seed))
            for point in points(read_rows(log), steps[0]-panel["checkpoint_every"], steps[-1],
                                panel["checkpoint_every"], validation=True):
                validation.append(dict(fields, **point))
    out.mkdir()
    m["logs"] = logs
    m["tables"] = {}
    for name, rows in (("training", train), ("validation", validation), ("coverage", checks)):
        file = out / f"{name}.csv"
        write_table(file, rows)
        m["tables"][file.name] = sha256(file)
    write_json(out / "manifest.json", m)
    print("Episodes", sum(r["episodes"] for r in checks), "validation",
          sum(r["n"] for r in validation if r["task"] == "all"))


if __name__ == "__main__":
    main()
