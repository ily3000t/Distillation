"""Plot absolute success and matched gains over the same-size PPO on the SUMO pilot."""
import argparse
import math
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import SERIES, STYLE, records

STUDENTS = {"td": "TD", "sd": "SD", "ppd": "PPD", "td10": "TD ×10", "sd10": "SD ×10"}
LABELS = {"small": "PPO 112", "w16": "PPO 16", **STUDENTS, "eager": "Eager", "gap": "Gap"}
SEEDS = ("11", "22", "33")


def values(rows):
    """Use every matched block. Keep single-run rules separate from training replicates."""
    cells = {(r["model"], r["profile"], r["task"], r["seed"]): (int(r["success"]), int(r["n"]))
             for r in rows}
    grid = {(m, p, t, s) for m, p, t in product(LABELS, ("hard", "extreme"), ("A", "B"))
            for s in (("",) if m in ("eager", "gap") else SEEDS)}
    if len(cells) != len(rows) or cells.keys() != grid:
        raise ValueError("Require a complete three-seed pilot plus the two rules")
    for p in ("hard", "extreme"):
        sizes = {n for (_, profile, _, _), (_, n) in cells.items() if profile == p}
        if len(sizes) != 1 or min(sizes) <= 0:
            raise ValueError("Unpaired traffic seeds")
    if any(not 0 <= k <= n for k, n in cells.values()):
        raise ValueError("Invalid success count")

    def rates(m, p, tasks):
        return np.array([100 * sum(cells[m, p, t, s][0] for t in tasks)
                         / sum(cells[m, p, t, s][1] for t in tasks)
                         for s in (("",) if m in ("eager", "gap") else SEEDS)])

    groups = []
    for i, tasks in enumerate(("AB", "AB", "A", "B")):
        group = {}
        for m, (p, *_) in product(STUDENTS if i else LABELS, SERIES):
            point = rates(m, p, tasks)
            group[m, p] = point - rates("w16", p, tasks) if i else point
        groups.append(group)
    return groups


def render(source, out, audit=False):
    panels = values(records(source / "pilot.csv"))
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "weaving-distill",
    })
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 127 / 25.4))
    fig.subplots_adjust(left=.103, right=.973, bottom=.092, top=.84, wspace=.30, hspace=.56)
    titles = ("Closed-loop success", "Both tasks", "A   Merge onto the mainline", "B   Take the exit")
    effects = np.concatenate([v for panel in panels[1:] for v in panel.values()])
    lo = min(-5, 5 * math.floor((effects.min() - 2) / 5))
    hi = max(5, 5 * math.ceil((effects.max() + 2) / 5))
    low = max(0, 10 * math.floor((min(x.min() for x in panels[0].values()) - 3) / 10))
    for i, (ax, title, panel) in enumerate(zip(axes.flat, titles, panels)):
        ax.annotate("abcd"[i], (0, 1), xycoords="axes fraction", xytext=(-40, 8),
                    textcoords="offset points", weight="bold", fontsize=9)
        ax.set_title(title, loc="left", pad=8)
        names = list(STUDENTS if i else LABELS)
        y = np.arange(len(names))
        ax.set_yticks(y, [LABELS[m] for m in names])
        ax.set_ylim(len(y) - .47, -.53)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2.5, width=.65)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, linewidth=.45, color="#DFE6EB")
        if i:
            ax.axvline(0, color="#798695", linewidth=.9)
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(6, integer=True))
            ax.set_xlabel("Change vs PPO 16 (percentage points)")
        else:
            ax.set_xlim(low - 1, 102)
            ax.set_xticks(np.arange(low, 101, 10 if low >= 40 else 20))
            ax.set_xlabel("Pilot success (%)")
        for shift, (p, name, color, marker) in zip((-.18, .18), SERIES):
            for j, m in enumerate(names):
                x = panel[m, p]
                mid = j + shift
                mean = x.mean()
                spread = np.maximum(0, [[mean - x.min()], [x.max() - mean]])
                ax.errorbar(mean, mid, xerr=spread, color=color, marker=marker, markersize=3.7,
                            linestyle="none", elinewidth=.85, label=name if j == 0 else None)
                if i:
                    ax.vlines(x, mid + .07, mid + .16, color=color, linewidth=.85, zorder=4)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.51, .995),
               ncol=2, columnspacing=2.2, handlelength=1, handletextpad=.5)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=out / "distill.alignment.json", overlay_svg=out / "distill.alignment.svg",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / "distill.svg", metadata={"Date": None})
    fig.savefig(out / "distill.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "distill.png", dpi=300)
    fig.savefig(out / "distill.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Use an installed panel alignment checker")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
