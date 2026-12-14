"""Summaries for the ten matched PPO arms. Primary endpoint is fixed, no checkpoint search."""
import argparse
from collections import defaultdict
from itertools import combinations, product
from statistics import mean, stdev

import numpy as np

from scripts.formal_panel import join_config, joined_panel, sources
from scripts.report_budget import paired, trends
from scripts.report_capacity import write_table
from scripts.repro_common import provenance, sha256, write_json
from scripts.train_budget import PACKAGES, run_dir
from weaving.formal import SPEC


def aggregate(rows, seeds):
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"], r["step"], r["panel"], r["profile"], r["task"]].append(r)
    table = []
    for (arm, step, panel, profile, task), group in sorted(groups.items()):
        by_seed = {r["seed"]: r for r in group}
        if set(by_seed) != set(seeds) or len(group) != len(seeds):
            raise ValueError("Require one observation per training seed")
        if panel != "training" and len({r["n"] for r in group}) != 1:
            raise ValueError("Unequal validation cell sizes")
        rates = {s: 100*r["success"]/r["n"] for s, r in by_seed.items()}
        counts = {k: sum(r[k] for r in group) for k in
                  ("n", "success", "lane", "weave", "timeout", "miss", "collision", "teleport")}
        if not counts["n"] >= counts["lane"] >= counts["weave"] >= counts["success"]:
            raise ValueError("Invalid stage sequence")
        stages = {k+"_pct": round(mean(100*r[k]/r["n"] for r in group), 5)
                  for k in ("lane", "weave", "success")}
        table.append(dict(arm=arm, step=step, panel=panel, profile=profile, task=task, **counts,
                          **stages, mean_return=round(mean(r["mean_return"] for r in group), 6),
                          sd_pp=round(stdev(rates.values()), 5),
                          **{f"sr_{s}": round(rates[s], 5) for s in seeds}))
    return table


def effects(cfg, through, outcomes):
    """Reuse the 4.3.3 paired traffic blocks and draw order, including training-seed effects."""
    seeds = cfg["training_seeds"]
    if seeds != [11, 22, 33]:
        raise ValueError("These contrasts are specific to the 4.3.4 matched panel")
    traffic = range(*cfg["panels"]["confirm"])
    cells = list(product(cfg["profiles"], cfg["tasks"]))
    spec = SPEC["bootstrap"]
    draws = np.random.default_rng(spec["seed"]).integers(len(traffic), size=(spec["draws"], len(traffic)))
    widths = SPEC["widths"]
    result = []
    for i, step in enumerate(cfg["budgets"]):
        if step > through:
            break
        pairs = [("timeout", f"truncated-{w}", step, f"terminated-{w}") for w in widths]
        pairs += [("width", f"terminated-{a}", step, f"terminated-{b}") for a, b in combinations(widths, 2)]
        if i:
            pairs += [("budget", arm, cfg["budgets"][i-1], arm) for arm in cfg["widths"]]
        for kind, left, earlier, right in pairs:
            def sample(arm, at):
                return np.array([[[outcomes[arm, at, s, t, p, task] for p, task in cells]
                                  for t in traffic] for s in seeds])
            a, b = sample(left, earlier), sample(right, step)
            for j, (p, task) in enumerate([("all", "all"), *cells]):
                idx = slice(None) if j == 0 else slice(j-1, j)
                result.append(dict(kind=kind, left=left, left_step=earlier, right=right,
                                   step=step, profile=p, task=task, **paired(a[:, :, idx], b[:, :, idx], draws)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--through", type=int, default=SPEC["primary_step"])
    args = parser.parse_args()
    ref, folder = sources(run_dir(args.run))
    cfg, out = join_config(), run_dir(args.out)
    record = provenance(dict(protocol=cfg, stage=SPEC, through=args.through,
                             reference=ref.name, supplement=args.run), PACKAGES)
    out.mkdir()
    write_json(out / "manifest.json", record)
    rows, outcomes = joined_panel(ref, folder, args.through, record)
    summary = aggregate(rows, cfg["training_seeds"])
    tables = dict(confirm=[r for r in summary if r["panel"] == "confirm"],
                  curves=[r for r in summary if r["panel"] != "confirm" and r["arm"].startswith("terminated")],
                  seeds=[r for r in rows if r["panel"] == "confirm"],
                  effects=effects(cfg, args.through, outcomes), trends=trends(cfg, rows, args.through))
    record["outputs"] = {}
    for name, table in tables.items():
        path = out / (name+".csv")
        write_table(path, table)
        record["outputs"][name] = sha256(path)
    record["counts"] = {}
    for arm in cfg["widths"]:
        group = [r for r in summary if r["arm"] == arm and r["task"] == "all"]
        record["counts"][arm] = {panel: sum(r["n"] for r in group if r["panel"] == panel)
                                 for panel in ("training", "dense", "confirm")}
    print("Checkpoints", sum(len(d["inputs"]) for d in record["panels"].values()))
    for key in ("training", "dense", "confirm"):
        print(key, sum(r[key] for r in record["counts"].values()))
    write_json(out / "manifest.json", record)


if __name__ == "__main__":
    main()
