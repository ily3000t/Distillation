"""Compare longitudinal and lane-command interventions before and after the first exit lane entry."""
import argparse
import math
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import BLUE, ORANGE, STYLE, records

MODELS = (("ppd", "PPD", BLUE, "o"), ("sd10", "SD ×10", ORANGE, "s"))
PHASES = ("before", "after")
REFERENCES = ("teacher", "gap")
VARIANTS = ("once", "acceleration", "lane", "both")
SEEDS = ("11", "22", "33")


def values(source):
    data = {}
    for table in ("effects", "components"):
        for r in records(source / f"{table}.csv"):
            if table == "effects":
                variant = "once" if r["duration"] == "once" else "both"
            else:
                variant = r["component"]
            key = r["model"], r["phase"], r["reference"], variant, r["training_seed"]
            n = int(r["n"])
            if n <= 0 or int(r["success"]) - int(r["baseline_success"]) != int(r["gains"]) - int(r["losses"]):
                raise ValueError("Inconsistent paired counts")
            score = 100 * (int(r["gains"]) - int(r["losses"])) / n
            if key in data:
                if table == "components" and variant == "both" and data[key] == score:
                    continue
                raise ValueError("Unexpected duplicate")
            data[key] = score
    if data.keys() != set(product([m[0] for m in MODELS], PHASES, REFERENCES, VARIANTS, SEEDS)):
        raise ValueError("Incomplete three-seed intervention grid")
    return data


def render(source, out, audit=False):
    data = values(source)
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "weaving-exit",
    })
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 104 / 25.4))
    fig.subplots_adjust(left=.246, bottom=.14, top=.817, right=.97, wspace=.13)
    y = np.array([0, 1, 2, 3, 4.65, 5.65, 6.65, 7.65])
    ticks = ["One decision", "Acceleration only", "Lane request only", "Both commands"] * 2
    low = min(-5, math.floor((min(data.values()) - 1) / 5) * 5)
    high = max(5, math.ceil((max(data.values()) + 1) / 5) * 5)
    for i, (ax, phase) in enumerate(zip(axes, PHASES)):
        ax.annotate("ab"[i], (0, 1), xycoords="axes fraction", xytext=(-12, 9),
                    textcoords="offset points", weight="bold", fontsize=9)
        ax.set_title(("Before entering the auxiliary lane", "After entering the auxiliary lane")[i],
                     loc="left", pad=9)
        ax.set_ylim(8.22, -.57)
        ax.set_xlim(low, high)
        ax.set_xticks(np.arange(low, high + 1, 5))
        ax.set_yticks(y, ticks if i == 0 else [""] * len(y))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.5, width=.65)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, linewidth=.45, color="#DFE6EB")
        ax.axvline(0, color="#74828D", linewidth=.85)
        ax.axhline(3.825, linewidth=.65, color="#B5C3CD")
        ax.set_xlabel("Change in exit success (percentage points)", labelpad=5)
        for offset, (m, label, color, marker) in zip((-.185, .185), MODELS):
            samples = np.array([[data[m, phase, ref, variant, seed] for seed in SEEDS]
                                for ref, variant in product(REFERENCES, VARIANTS)])
            means = samples.mean(axis=1)
            ranges = np.maximum(0, [means - samples.min(axis=1), samples.max(axis=1) - means])
            ax.errorbar(means, y + offset, xerr=ranges, color=color, marker=marker, markersize=4.1,
                        linestyle="none", elinewidth=.95, capsize=1.7, capthick=.85, label=label)
    for y0, name in ((1.5, "Teacher"), (6.15, "Gap rule")):
        axes[0].text(-.635, y0, name, transform=axes[0].get_yaxis_transform(), weight="bold",
                     va="center", ha="left", fontsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.60, .99),
               ncol=2, columnspacing=2.3, handlelength=1.35)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / "exit.alignment.json",
                                          overlay_svg=out / "exit.alignment.svg", tolerance_pt=1.5,
                                          gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / "exit.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "exit.svg", metadata={"Date": None})
    fig.savefig(out / "exit.png", dpi=300)
    fig.savefig(out / "exit.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Check final-size panel alignment before export")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
