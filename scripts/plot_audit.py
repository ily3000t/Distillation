"""Extreme exit: separate the task stage at 45 s from the time allowed to reach 50 m."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import INK, STYLE, records

LABELS = {"small": "PPO 112", "w16": "PPO 16", "gap": "Gap rule",
          "sd10": "SD ×10", "sd10_accel": "SD + accel.", "sd10_lane": "SD + lane",
          "sd10_shuffle": "SD + shuffled", "ppd": "PPD", "ppd_accel": "PPD + accel.",
          "ppd_lane": "PPD + lane", "ppd_shuffle": "PPD + shuffled"}


def values(source):
    rows = [r for r in records(source / "stages.csv") if r["profile"] == "extreme" and r["task"] == "B"]
    lookup = {r["model"]: r for r in rows}
    if len(rows) != len(LABELS) or lookup.keys() != LABELS.keys():
        raise ValueError("Incomplete model grid")
    for k, r in lookup.items():
        if int(r["valid"]) != (100 if k == "gap" else 300):
            raise ValueError("Unexpected sample size")
    stages = ["lane_pct", "weave_pct", "sr_10m", "sr_25m", "complete_pct"]
    times = ["sr30", "sr45", "sr60", "sr75", "sr90"]
    a, b = [np.array([[float(lookup[k][v]) for v in fields] for k in LABELS]) for fields in (stages, times)]
    if not (np.all((a <= 100) & (b >= 0) & (b <= 100)) and np.all(np.diff(a) <= 0)
            and np.all(np.diff(b) >= 0) and np.array_equal(a[:, -1], b[:, 1])):
        raise ValueError("Inconsistent rates")
    return a, b


def render(source, out, audit=False):
    a, b = values(source)
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "weaving-audit"})
    palette = mpl.colors.LinearSegmentedColormap.from_list("rates", ["#F7FAFC", "#AAD7DA", "#086278"])
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 107/25.4))
    fig.subplots_adjust(left=.131, right=.982, top=.895, bottom=.131, wspace=.113)
    panels = (("a", "Stage reached by 45 s (%)", a, ["Lane", "Exit", "+10 m", "+25 m", "+50 m"], 4),
              ("b", "Reached 50 m by deadline (%)", b, ["30 s", "45 s", "60 s", "75 s", "90 s"], 1))
    for ax, (letter, title, data, labels, highlight) in zip(axes, panels):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-11, 9),
                    textcoords="offset points", weight="bold", fontsize=9)
        ax.set_title(title, loc="left", pad=9)
        ax.pcolormesh(data, cmap=palette, vmin=0, vmax=100, linewidth=.65, edgecolors="white")
        ax.set_ylim(len(LABELS), 0)
        ax.set_xticks(np.arange(5)+.5, labels)
        ax.set_yticks(np.arange(len(LABELS))+.5, list(LABELS.values()) if letter == "a" else [])
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.get_xticklabels()[highlight].set_weight("bold")
        for y in (3, 7):
            ax.axhline(y, color="white", linewidth=2.4)
        for (i, j), value in np.ndenumerate(data):
            ax.text(j+.5, i+.5, f"{value:.1f}", ha="center", va="center",
                    color="white" if value >= 77 else INK, weight="bold" if j == highlight else "normal")
    fig.text(.13, .023, "Extreme exit (B)    |    100 traffic seeds per driver    |    Bold columns show the original endpoint.",
             fontsize=6.5)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / "audit.alignment.json",
                                          overlay_svg=out / "audit.alignment.svg", tolerance_pt=1.5,
                                          gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / "audit.pdf", metadata={"CreationDate": None})
    svg = out / "audit.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
    fig.savefig(out / "audit.png", dpi=300)
    fig.savefig(out / "audit.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    render(args.source, args.out, args.audit)
