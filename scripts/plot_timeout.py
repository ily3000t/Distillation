"""Separate the fixed-budget timeout contrast from the checkpoint selection sensitivity."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import BLUE, ORANGE, STYLE, records
from scripts.plot_ppo_history import axes_grid, export

GROUPS = [("hard", "A"), ("hard", "B"), ("extreme", "A"), ("extreme", "B"), ("all", "all")]


def render(source, out, audit=False):
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "timeout-ppo"})
    curves = [r for r in records(source / "curves.csv") if r["task"] == "all"]
    effects = records(source / "effects.csv")
    fig, axes = axes_grid(["Training return", "Hard validation success", "Fixed at 65,536 decisions",
                           "Hard-selected checkpoint"], 2)
    fig.subplots_adjust(left=.136, right=.98, bottom=.142, top=.858, wspace=.40, hspace=.66)
    low = 5*np.floor((min(0, min(float(r["low"]) for r in effects))-2)/5)
    high = 5*np.ceil((max(0, max(float(r["high"]) for r in effects))+2)/5)
    for i, (width, color, marker) in enumerate((("16", BLUE, "o"), ("112", ORANGE, "s"))):
        for j, (phase, metric) in enumerate((("training", "mean_return"), ("validation", "success_pct"))):
            ax = axes[j]
            for arm, style in (("truncated", "--"), ("terminated", "-")):
                data = [r for r in curves if r["phase"] == phase and r["width"] == width and r["arm"] == arm]
                y = []
                for k in range(1, 5):
                    vals = [float(r[metric]) for r in data if int(r["step"]) == k*16384]
                    if len(vals) != 3:
                        raise ValueError("Missing seed or duplicate checkpoint")
                    y.append(np.mean(vals))
                ax.plot([16, 32, 48, 64], y, marker=marker, color=color, ls=style, ms=3.3,
                        mfc=color if style == "-" else "white", lw=1, label=f"PPO {width} · {arm}")
            ax.set_xticks([16, 32, 48, 64])
            ax.set_xlim(13, 67)
            ax.set_xlabel("PPO decisions (×1,024)")
            ax.set_ylabel("Mean return" if j == 0 else "Success (%)")
            if j == 1:
                ax.set_ylim(-3, 104)
        for ax, endpoint in zip(axes[2:], ("fixed", "hard_selected")):
            ax.yaxis.grid(False)
            if not i:
                ax.axvline(0, lw=.7, color="#9CAAB1")
                ax.axhline(3.5, lw=.55, color="#B1BEC8")
            for k, (profile, task) in enumerate(GROUPS):
                row, = (r for r in effects if r["width"] == width and r["endpoint"] == endpoint
                        and (r["profile"], r["task"]) == (profile, task))
                lo, mid, hi = [float(row[v]) for v in ("low", "delta_pp", "high")]
                if not lo <= mid <= hi:
                    raise ValueError("Inconsistent paired interval")
                ax.errorbar(mid, k+(i-.5)*.32, xerr=[[mid-lo], [hi-mid]], color=color, fmt=marker,
                            ms=3.4, elinewidth=.85, capsize=1.6, capthick=.75)
            ax.set_xlim(low, high)
            ax.set_ylim(4.53, -.53)
            ax.set_yticks(range(5), ["Hard A", "Hard B", "Extreme A", "Extreme B", "Overall"])
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5, integer=True))
            ax.set_xlabel("Terminated − truncated (pp)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .994),
               ncol=4, columnspacing=1.4, handlelength=2)
    out.mkdir(parents=True, exist_ok=True)
    export(fig, out, "timeout", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
