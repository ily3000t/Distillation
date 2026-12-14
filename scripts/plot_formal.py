"""Development curves, seed dispersion and paired protocol changes for phase 4.3.4."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_budget import BUDGETS, CELLS, PALETTE, SEEDS, STEPS, WIDTHS, format_curve
from scripts.plot_capacity import BLUE, INK, ORANGE, STYLE, records
from scripts.plot_ppo_history import axes_grid, export, top_legend

TASKS = ["Hard merge (A)", "Hard exit (B)", "Extreme merge (A)", "Extreme exit (B)"]
COLORS = (BLUE, ORANGE, "#726099")


def index(rows, panel, steps):
    data = {}
    for r in rows:
        if r["panel"] != panel or not r["arm"].startswith("terminated-"):
            continue
        k = int(r["arm"].split("-")[1]), int(r["step"]), (r["profile"], r["task"])
        if k in data or not 0 < int(r["n"]) or not 0 <= float(r["success_pct"]) <= 100:
            raise ValueError("Invalid plotted cell")
        data[k] = r
    cells = CELLS[:1] if panel == "training" else CELLS
    if set(data) != {(w, s, c) for w in WIDTHS for s in steps for c in cells}:
        raise ValueError("Incomplete formal learning panel")
    return data


def learning(rows, out, audit):
    training, dense = [index(rows, p, STEPS) for p in ("training", "dense")]
    fig, axes = axes_grid(["Training return", "Training success", "Validation return",
                           "Validation success", "Extreme merge (A)", "Extreme exit (B)"])
    for i, ax in enumerate(axes):
        panel = training if i < 2 else dense
        metric = "mean_return" if i in (0, 2) else "success_pct"
        cell = CELLS[0] if i < 4 else CELLS[i-1]
        for w, color, marker in zip(WIDTHS, PALETTE, "ov^sD"):
            y = [float(panel[w, step, cell][metric]) for step in STEPS]
            ax.plot(STEPS/1024, y, color=color, lw=1.0, label=f"PPO {w}", marker=marker, ms=3.3,
                    markevery=[7, 15, 31], mew=.5)
        format_curve(ax, metric)
    top_legend(fig, axes[0], 5)
    export(fig, out, "learning", audit)


def seed_panel(data, out, audit):
    fig, axes = axes_grid(TASKS, rows=2)
    x = np.arange(len(WIDTHS))
    lower = min(float(r[f"sr_{s}"]) for (_, step, _), r in data.items()
                if step in BUDGETS[1:] for s in SEEDS)
    floor = max(0, 10*np.floor((lower-1)/10))
    for ax, cell in zip(axes, CELLS[1:]):
        for j, (step, c, marker) in enumerate(zip(BUDGETS[1:], COLORS, "os")):
            group = [data[w, step, cell] for w in WIDTHS]
            y = np.array([[float(r[f"sr_{seed}"]) for seed in SEEDS] for r in group])
            pos = x+(j-.5)*.46-.165
            ax.vlines(pos, y.min(1), y.max(1), lw=.75, color=c, alpha=.7)
            for k in range(3):
                ax.scatter(pos+(k+1)*.11, y[:, k], s=9, marker=marker, edgecolors=c, facecolors="white",
                           lw=.65, zorder=2)
            ax.scatter(pos, y.mean(1), s=14, marker=marker, color=c, lw=.6, zorder=3,
                       label=f"{step:,} steps")
        ax.set_xticks(x, WIDTHS)
        ax.set_xlim(-.52, 4.52)
        ax.set_ylim(floor-1, 103)
        ax.set_yticks(np.arange(floor, 101, 10))
        ax.set_ylabel("Success (%)")
        ax.set_xlabel("PPO width")
    top_legend(fig, axes[0], 2)
    export(fig, out, "seed-tasks", audit)


def protocol(rows, out, audit):
    data = {}
    for r in rows:
        if r["kind"] == "timeout":
            w = int(r["right"].split("-")[1])
            k = w, int(r["step"]), (r["profile"], r["task"])
            if k in data or r["left"] != f"truncated-{w}" or r["right"] != f"terminated-{w}":
                raise ValueError("Expected one equal-width protocol comparison")
            data[k] = [float(r[f]) for f in ("delta_pp", "lo_pp", "hi_pp")]
    if set(data) != {(w, s, c) for w in WIDTHS for s in BUDGETS for c in CELLS}:
        raise ValueError("Incomplete protocol comparisons")
    fig, axes = axes_grid(["Overall", *TASKS, "Final task stages"])
    fig.subplots_adjust(left=.115, right=.97, wspace=.36, bottom=.089, hspace=.62)
    limits = np.array(list(data.values()))
    xmin = 10*np.floor((limits[:, 1].min()-1)/10)
    xmax = 10*np.ceil((limits[:, 2].max()+1)/10)
    for ax, cell in zip(axes, CELLS):
        ax.grid(False)
        ax.xaxis.grid(True, lw=.45, color="#DFE6EB")
        ax.axvline(0, color=INK, lw=.7, zorder=1)
        for step, off, c, m in zip(BUDGETS, (.22, 0, -.22), COLORS, "os^"):
            x, lo, hi = np.asarray([data[w, step, cell] for w in WIDTHS]).T
            ax.errorbar(x, np.arange(4, -1, -1)+off, xerr=[x-lo, hi-x], fmt=m, ms=3.1,
                        color=c, elinewidth=.95, markeredgewidth=.55, capsize=1.4, label=f"{step:,} steps")
        ax.set_yticks(range(5), [f"PPO {w}" for w in reversed(WIDTHS)])
        ax.set_ylim(-.55, 4.55)
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(np.arange(xmin, xmax+1, 10))
        ax.set_xlabel("Success difference (percentage points)")
    top_legend(fig, axes[0], 3)
    return fig, axes[-1]


def render(source, out, audit):
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "formal-ppo"})
    out.mkdir(parents=True, exist_ok=True)
    data = index(records(source / "confirm.csv"), "confirm", BUDGETS)
    learning(records(source / "curves.csv"), out, audit)
    seed_panel(data, out, audit)
    fig, ax = protocol(records(source / "effects.csv"), out, audit)
    for w, c, m in zip(WIDTHS, PALETTE, "ov^sD"):
        row = data[w, BUDGETS[-1], CELLS[0]]
        y = [float(row[f+"_pct"]) for f in ("lane", "weave", "success")]
        ax.plot(range(3), y, color=c, marker=m, ms=3, lw=1., label=str(w))
    ax.set_xticks(range(3), ["Lane", "Weave", "Complete"])
    ax.set_xlabel("Task stage")
    ax.set_xlim(-.2, 2.2)
    ax.set_ylabel("Success (%)")
    ax.set_ylim(min(70, 5*np.floor((ax.get_ylim()[0]-6)/5)), 101)
    ax.legend(ncol=5, loc="lower center", columnspacing=.7, handlelength=1., handletextpad=.3)
    export(fig, out, "timeout", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
