"""Plot development trajectories and paired differences from the small CSV reports."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import BLUE, INK, ORANGE, STYLE, records
from scripts.plot_ppo_history import axes_grid, export, top_legend

SEEDS = (11, 22, 33)
BUDGETS = (65536, 131072, 262144)
WIDTHS = (16, 32, 64, 112, 256)
PALETTE = (BLUE, "#98578A", "#30785B", ORANGE, "#4C568E")
STEPS = np.arange(8192, 262145, 8192)
CELLS = (("all", "all"), ("hard", "A"), ("hard", "B"), ("extreme", "A"), ("extreme", "B"))


def index_curves(rows):
    index = {}
    for r in rows:
        key = r["arm"], int(r["seed"]), int(r["step"]), r["panel"], r["profile"], r["task"]
        total = sum(int(r[k]) for k in ("success", "miss", "timeout", "collision", "teleport"))
        if (total != int(r["n"]) or total < 1 or key in index or
                abs(100*int(r["success"])/total-float(r["success_pct"])) > 1e-6):
            raise ValueError(f"Invalid or duplicate curve cell {key}")
        index[key] = r
    return index


def series(index, arm, panel, cell, key):
    try:
        return np.array([[float(index[(arm, seed, step, panel, *cell)][key]) for step in STEPS]
                         for seed in SEEDS])
    except KeyError as exc:
        raise ValueError("Expected all 32 observations for each training seed") from exc


def format_curve(ax, metric):
    for budget in BUDGETS[:2]:
        ax.axvline(budget/1024, color="#A1B5C1", lw=.6, linestyle=":", zorder=0)
    ax.set_xlim(0, 261)
    ax.set_xticks([0, 64, 128, 192, 256])
    if metric == "success_pct":
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Success (%)")
    else:
        ax.set_ylabel("Mean return")


def learning(index, out, audit):
    # Main comparison uses the five widths under the original timeout convention.
    fig, axes = axes_grid(["Training return", "Training success", "Validation return",
                           "Validation success", "Extreme merge (A)", "Extreme exit (B)"])
    for i, ax in enumerate(axes):
        panel = "training" if i < 2 else "dense"
        metric = "mean_return" if i in (0, 2) else "success_pct"
        cell = CELLS[0] if i < 4 else CELLS[i-1]
        for width, color, marker in zip(WIDTHS, PALETTE, "ov^sD"):
            y = series(index, f"truncated-{width}", panel, cell, metric)
            ax.plot(STEPS/1024, y.mean(0), color=color, lw=1.0, label=f"PPO {width}",
                    marker=marker, ms=3.3, markevery=[7, 15, 31], mew=.5)
        format_curve(ax, metric)
    top_legend(fig, axes[0], len(WIDTHS))
    export(fig, out, "learning", audit)


def seeds(index, out, audit):
    fig, axes = axes_grid(["PPO 16, truncated", "PPO 112, truncated",
                           "PPO 16, terminated", "PPO 112, terminated"], rows=2)
    for ax, (mode, width) in zip(axes, product(("truncated", "terminated"), (16, 112))):
        data = series(index, f"{mode}-{width}", "dense", ("extreme", "B"), "success_pct")
        for seed, y, c, marker in zip(SEEDS, data, (BLUE, ORANGE, "#726099"), "os^"):
            ax.plot(STEPS/1024, y, color=c, label=f"Seed {seed}", lw=.95, marker=marker, ms=3.2,
                    markevery=[7, 15, 31], mew=.55)
        format_curve(ax, "success_pct")
    top_legend(fig, axes[0], 3)
    export(fig, out, "exit-seeds", audit)


def differences(rows, out, audit):
    pairs = list(product((16, 64), (112, 256)))
    effects = {}
    for r in rows:
        if not (r["left"].startswith("truncated-") and r["right"].startswith("truncated-")):
            continue
        a, b = (int(r[s].split("-")[1]) for s in ("left", "right"))
        if (a, b) not in pairs:
            continue
        key = (a, b), int(r["step"]), (r["profile"], r["task"])
        if key in effects or r["left_step"] != r["step"]:
            raise ValueError("Require one fixed-budget contrast")
        effects[key] = tuple(float(r[k]) for k in ("delta_pp", "lo_pp", "hi_pp"))
    if set(effects) != set(product(pairs, BUDGETS, CELLS)):
        raise ValueError("Missing paired contrast")
    limit = 5 * np.ceil((np.abs(list(effects.values())).max()+1)/5)
    stride = 5 if limit <= 20 else 10
    limit = stride * np.ceil(limit/stride)
    fig, axes = axes_grid([f"PPO {b} minus PPO {a}" for a, b in pairs], rows=2)
    fig.subplots_adjust(left=.135, right=.97, wspace=.43, bottom=.123, hspace=.53)
    for ax, pair in zip(axes, pairs):
        ax.grid(False)
        ax.xaxis.grid(True, lw=.45, color="#DFE6EB")
        ax.axvline(0, color=INK, lw=.7, zorder=1)
        for step, offset, color, marker in zip(BUDGETS, (.22, 0, -.22), (BLUE, ORANGE, "#726099"), "os^"):
            x, low, high = np.asarray([effects[pair, step, cell] for cell in CELLS]).T
            ax.errorbar(x, np.arange(4, -1, -1)+offset, xerr=[x-low, high-x], fmt=marker, ms=3.1,
                        color=color, elinewidth=.95, markeredgewidth=.55, capsize=1.4,
                        label=f"{step:,} steps")
        ax.set_yticks(range(5), ["Extreme B", "Extreme A", "Hard B", "Hard A", "Overall"])
        ax.set_ylim(-.53, 4.53)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel("Success difference (percentage points)")
        ax.set_xticks(np.arange(-limit, limit+1, stride))
    top_legend(fig, axes[0], 3)
    export(fig, out, "advantage", audit)


def render(source, out, audit):
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "ppo-budget"})
    index = index_curves(records(source / "curves.csv"))
    out.mkdir(parents=True, exist_ok=True)
    learning(index, out, audit)
    seeds(index, out, audit)
    differences(records(source / "effects.csv"), out, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Check final panel alignment with nature-figure")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
