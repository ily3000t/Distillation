"""Render the capacity and continuation comparisons from per-seed CSV summaries."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#086580", "#BA541E"
INK = "#172A3B"
SERIES = [("hard", "Hard", BLUE, "o"), ("extreme", "Extreme", ORANGE, "s")]
ORDER = ("w16", "w32", "w64", "small", "teacher")
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.right": False,
    "axes.spines.top": False, "axes.linewidth": 0.65, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "weaving-capacity",
}


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def success(row):
    return 100 * int(row["success"]) / int(row["n"])


def series(ax, x, samples, label, color, marker, *, latency=False):
    """Mean success or median timing, with the observed range across three seeds."""
    y = np.asarray(samples, dtype=float)
    if y.shape != (len(x), 3) or not np.isfinite(y).all():
        raise ValueError("Require all three seeds for every point")
    center = np.median(y, axis=1) if latency else y.mean(axis=1)
    spread = [center - y.min(axis=1), y.max(axis=1) - center]
    ax.errorbar(x, center, yerr=np.maximum(0, spread), color=color, marker=marker,
                markersize=3.6, linewidth=1.25, elinewidth=0.85, capsize=2, capthick=.8,
                label=label, zorder=3)


def render(source, out, audit=False):
    pilot = records(source / "capacity.csv")
    validation = records(source / "validation.csv")
    seeds = sorted({int(r["seed"]) for r in pilot})
    data = {(r["model"], r["profile"], int(r["seed"])): r for r in pilot}
    if len(data) != len(pilot) or len(seeds) != 3 or len(data) != 36 or len(validation) != 72:
        raise ValueError("Expected complete three-seed capacity results")
    x = np.array([int(data[m, "hard", seeds[0]]["actor_parameters"]) for m in ORDER])
    if (x <= 0).any() or (np.diff(x) <= 0).any():
        raise ValueError("Invalid parameter order")
    mpl.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 128 / 25.4))
    fig.subplots_adjust(left=.092, right=.976, bottom=.105, top=.877, wspace=.29, hspace=.64)
    a, b, c, d = axes.flat
    titles = ("Driving performance", "CPU inference", "PPO training at width 256", "Extra training at width 256")
    for ax, letter, title in zip(axes.flat, "abcd", titles):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-31, 27),
                    textcoords="offset points", weight="bold", fontsize=9, va="baseline")
        ax.set_title(title, loc="left", pad=27)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linewidth=.45, color="#DFE6EB")
        ax.tick_params(length=2.5, width=.65, pad=3)
    for profile, label, color, marker in SERIES:
        series(a, x, [[success(data[m, profile, seed]) for seed in seeds] for m in ORDER],
               label, color, marker)
    a.set_ylabel("Pilot success (%)")
    for metric, label, color, marker in (("p50_us", "50th percentile", "#475B70", "o"),
                                         ("p95_us", "95th percentile", "#7654A3", "D")):
        series(b, x, [[float(data[m, "hard", seed][metric]) for seed in seeds] for m in ORDER],
               label, color, marker, latency=True)
    b.set_ylabel("Latency (µs)")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlim(x[0] / 1.28, x[-1] * 1.3)
        ax.set_xticks(x, [f"{v:,}" for v in x])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("Actor parameters (log scale)")
    check = [r for r in validation if r["model"] in ("teacher", "extended")]
    steps = sorted({int(r["step"]) for r in check})
    if len(steps) != 8:
        raise ValueError("Expected both four-checkpoint budget windows")
    positions = [s / 1024 for s in steps]
    series(c, positions, [[success(r) for r in check if int(r["step"]) == step] for step in steps],
           "Hard validation", BLUE, "o")
    c.axvline(64, linestyle="--", linewidth=.8, color="#637488", label="Training resumed")
    c.set_xticks(positions, [str(int(p)) for p in positions])
    c.set_xlabel("Cumulative steps (×1,024)")
    c.set_ylabel("Validation success (%)")
    for ax in (a, c):
        low = max(0, 10 * math.floor((ax.dataLim.ymin - 3) / 10))
        ax.set_ylim(low, 104)
        ax.set_yticks(np.arange(low, 101, 10 if low >= 40 else 20))
    d.axhline(0, linewidth=.8, color="#728092")
    positions = np.arange(len(seeds))
    for offset, (profile, label, color, marker) in zip((-.11, .11), SERIES):
        diffs = [success(data["extended", profile, s]) - success(data["teacher", profile, s])
                 for s in seeds]
        d.vlines(positions + offset, 0, diffs, linewidth=1.3, color=color)
        d.plot(positions + offset, diffs, linestyle="none", marker=marker, markersize=4.2,
               color=color, label=label)
    d.set_xticks(positions, [str(s) for s in seeds])
    d.set_xlim(-.45, 2.45)
    d.set_xlabel("Training seed")
    d.set_ylabel("Paired change (percentage points)")
    d.yaxis.set_major_locator(mpl.ticker.MaxNLocator(6, integer=True))
    d.margins(y=.18)
    for ax in axes.flat:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), ncol=2, handlelength=1.6,
                  fontsize=7, columnspacing=1.6, borderaxespad=0, borderpad=.15)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=out / "capacity.alignment.json", overlay_svg=out / "capacity.alignment.svg",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / "capacity.svg", metadata={"Date": None})
    fig.savefig(out / "capacity.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "capacity.png", dpi=300)
    fig.savefig(out / "capacity.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Run the optional installed panel alignment checker")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
