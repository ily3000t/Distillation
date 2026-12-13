"""Matched development curves and fixed-budget contrasts. Never rank unequal prefixes."""
import argparse
from collections import Counter
from itertools import product

import numpy as np

from scripts.budget_store import point, read, verify
from scripts.report_capacity import write_table
from scripts.report_ppo import read_rows
from scripts.repro_common import provenance, sha256, write_json
from scripts.train_budget import PACKAGES, run_dir
from scripts.validate_budget import match, panel_data
from weaving.budget import drivers, metrics, plan
from weaving.protocol import training_stream

RESAMPLE = dict(seed=4302, draws=10000, unit="traffic seed, conditional on the three training seeds")


def summarize(rows):
    counts = Counter(r["outcome"] for r in rows)
    if not rows or counts["not_started"]:
        raise ValueError("Require nonempty, complete traffic blocks")
    for r in rows:
        if not (r["lane"] >= r["weave"] >= (r["outcome"] == "success")
                and r["lane"] == ("lane" in r["events"]) and r["weave"] == ("0" in r["events"])
                and (r["outcome"] == "success") == ("50" in r["events"])):
            raise ValueError("Inconsistent task stages")
    keys = ("success", "timeout", "miss", "collision", "teleport")
    if sum(counts[k] for k in keys) != len(rows):
        raise ValueError("Unknown outcome")
    m = metrics(rows)
    return dict(n=len(rows), **{k: counts[k] for k in keys},
                lane=sum(r["lane"] for r in rows), weave=sum(r["weave"] for r in rows),
                mean_return=round(m["total_reward"], 6), success_pct=round(100*m["success"], 6),
                harsh=sum(r["harsh_brake_steps"] for r in rows),
                conflicts=sum(r["conflicts"] for r in rows), adjacent=m["adjacent_decisions"])


def audit_training(path, cfg, step, mode, stream, before):
    rows = read_rows(path / "episodes.jsonl")
    position, count = before
    for r in rows:
        if next(stream) != (r["profile"], r["task"], r["seed"]):
            raise ValueError("Different exogenous stream")
        position += r["decisions"]
        count += 1
        if position != r["step"] or position <= step - cfg["checkpoint_every"]:
            raise ValueError("Incorrect end-of-episode accounting")
        if r["outcome"] == "timeout":
            expected = cfg["ppo"]["gamma"]*r["terminal_value"] if mode == "truncated" else 0.
            if expected != r["bootstrap"]:
                raise ValueError("Incorrect terminal adjustment")
    state = read(path / "state.json")
    active = state["episode"]
    if (position + len(active["actions"]) != step or active["resets"] != count+1
            or state["steps"] != step or state["updates"] != step//cfg["ppo"]["n_steps"]*cfg["ppo"]["n_epochs"]):
        raise ValueError("Incomplete training prefix")
    if read(path / "metrics.json")["all"] != metrics(rows):
        raise ValueError("Training summary mismatch")
    return rows, (position, count)


def paired(left, right, draws):
    """Arrays are indexed by learning seed, traffic seed and condition, in this order."""
    if left.ndim != 3 or left.shape != right.shape:
        raise ValueError("Incompatible panels")
    delta = right.astype(float)-left
    change = delta.mean(axis=(0, 2))*100
    lo, hi = np.percentile(change[draws].mean(axis=1), [2.5, 97.5])
    by_seed = delta.mean(axis=(1, 2))*100
    return dict(n=delta.size, left_pct=round(100*left.mean(), 5), right_pct=round(100*right.mean(), 5),
                delta_pp=round(100*delta.mean(), 5), lo_pp=round(lo, 5), hi_pp=round(hi, 5),
                gain=int((delta > 0).sum()), loss=int((delta < 0).sum()),
                **{f"delta_{s}": round(x, 5) for s, x in zip((11, 22, 33), by_seed)})


def contrasts(cfg, through, outcomes):
    n = len(range(*cfg["panels"]["confirm"]))
    draws = np.random.default_rng(RESAMPLE["seed"]).integers(n, size=(RESAMPLE["draws"], n))
    pairs = [(f"truncated-{s}", f"truncated-{t}") for s, t in product((16, 32, 64), (112, 256))]
    pairs += [("terminated-16", "terminated-112")]
    pairs += [(f"truncated-{w}", f"terminated-{w}") for w in (16, 112)]
    cells = list(product(cfg["profiles"], cfg["tasks"]))
    result = []
    for i, step in enumerate(cfg["budgets"]):
        if step > through:
            break
        tests = [(a, step, b) for a, b in pairs]
        if i:
            tests.extend((arm, cfg["budgets"][i-1], arm) for arm in cfg["widths"])
        for left, earlier, right in tests:
            for group in [cells] + [[c] for c in cells]:
                def sample(arm, at):
                    return np.array([[[outcomes[arm, at, s, seed, p, t] for p, t in group]
                                      for seed in range(*cfg["panels"]["confirm"])]
                                     for s in cfg["training_seeds"]])
                p, t = group[0] if len(group) == 1 else ("all", "all")
                result.append(dict(left=left, left_step=earlier, right=right, step=step, profile=p, task=t,
                                   **paired(sample(left, earlier), sample(right, step), draws)))
    return result


def trends(cfg, rows, through):
    result = []
    for arm, budget in product(cfg["widths"], cfg["budgets"]):
        if budget > through:
            continue
        for panel in ("training", "dense"):
            subset = [r for r in rows if r["arm"] == arm and r["panel"] == panel
                      and r["task"] == "all" and r["step"] <= budget]
            seeds = cfg["training_seeds"]
            seq = [[r for r in subset if r["seed"] == seed] for seed in seeds]
            if any(len(g) != budget//cfg["checkpoint_every"] for g in seq):
                raise ValueError("Incomplete learning curve")
            def series(key):
                return np.array([[r[key] for r in g] for g in seq])
            sr, reward = series("success_pct"), series("mean_return")
            gain = sr[:, -4:].mean(1)-sr[:, -8:-4].mean(1)
            result.append(dict(arm=arm, step=budget, panel=panel, points=sr.shape[1],
                               mean_curve_pct=round(sr.mean(), 5), last_four_pct=round(sr[:, -4:].mean(), 5),
                               last_four_sd=round(sr[:, -4:].mean(1).std(ddof=1), 5),
                               late_gain_pp=round(gain.mean(), 5),
                               late_return_change=round(reward[:, -4:].mean()-reward[:, -8:-4].mean(), 6),
                               **{f"gain_{s}": round(v, 5) for s, v in zip(seeds, gain)}))
    return result


def collect(folder, cfg, through, manifest):
    rows, outcomes, signatures, inputs = [], {}, {}, {}
    for label, (mode, width, seed) in drivers(cfg).items():
        stream = training_stream(cfg, seed)
        before = 0, 0
        for step in range(cfg["checkpoint_every"], through+1, cfg["checkpoint_every"]):
            model, val = [point(folder, kind, label, step) for kind in ("models", "validation")]
            source = verify(model, label=label, step=step)
            saved = verify(val, label=label, step=step, actor=source["files"]["actor.pt"])
            inputs[f"{label}/{step}"] = [sha256(p / "done.json") for p in (model, val)]
            training, before = audit_training(model, cfg, step, mode, stream, before)
            trial = read_rows(val / "episodes.jsonl")
            stats, digests = panel_data(cfg, step, trial)
            if saved["starts"] != digests or stats != read(val / "metrics.json"):
                raise ValueError("Validation summary mismatch")
            match(signatures, digests)
            arm = f"{mode}-{width}"
            base = dict(arm=arm, seed=seed, step=step)
            rows.append(dict(base, panel="training", profile="all", task="all", **summarize(training)))
            for panel in sorted({r["panel"] for r in trial}):
                group = [r for r in trial if r["panel"] == panel]
                if panel == "confirm":
                    for r in group:
                        outcomes[arm, step, seed, r["seed"], r["profile"], r["task"]] = r["outcome"] == "success"
                rows.append(dict(base, panel=panel, profile="all", task="all", **summarize(group)))
                for p, t in product(cfg["profiles"], cfg["tasks"]):
                    subset = [r for r in group if r["profile"] == p and r["task"] == t]
                    rows.append(dict(base, panel=panel, profile=p, task=t, **summarize(subset)))
    manifest.update(inputs=inputs, starts=signatures)
    return rows, outcomes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--through", type=int, default=262144)
    args = p.parse_args()
    folder, out = run_dir(args.run), run_dir(args.out)
    source = folder / "manifest.json"
    cfg = read(source)["config"]["protocol"]
    if (cfg != plan() or args.through not in cfg["budgets"]
            or args.through > read(folder / "status.json")["paired_through"]):
        raise ValueError("Require a complete prespecified budget across all drivers")
    config = dict(protocol=cfg, bootstrap=RESAMPLE, through=args.through, run=args.run,
                  manifest=sha256(source), validator=sha256(folder / "validator.json"))
    manifest = provenance(config, PACKAGES)
    out.mkdir()
    write_json(out / "manifest.json", manifest)
    rows, outcomes = collect(folder, cfg, args.through, manifest)
    tables = {"curves": [r for r in rows if r["panel"] != "confirm"],
              "confirm": [r for r in rows if r["panel"] == "confirm"],
              "effects": contrasts(cfg, args.through, outcomes), "trends": trends(cfg, rows, args.through)}
    manifest["outputs"] = {}
    for key, data in tables.items():
        path = out / f"{key}.csv"
        write_table(path, data)
        manifest["outputs"][key] = sha256(path)
    print("Matched checkpoints", len(manifest["inputs"]))
    for panel in ("training", "dense", "confirm"):
        print(panel, sum(r["n"] for r in rows if r["panel"] == panel and r["task"] == "all"))
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
