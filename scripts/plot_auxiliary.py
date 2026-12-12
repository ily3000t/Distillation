"""Extreme validation transfer and the paired effect of acceleration supervision."""
import argparse
import math
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import BLUE, ORANGE, STYLE, records

NAMES = {
    "small": "PPO 112", "w16": "PPO 16", "gap": "Gap rule",
    "sd10": "SD ×10", "sd10_accel": "+ Acceleration", "sd10_lane": "+ Lane", "sd10_shuffle": "+ Shuffled",
    "ppd": "PPD", "ppd_accel": "+ Acceleration", "ppd_lane": "+ Lane", "ppd_shuffle": "+ Shuffled",
}
TASKS = (("A", "Merge (A)", BLUE, "o"), ("B", "Exit (B)", ORANGE, "s"))
COMPARISONS = [(ref, base + "_accel") for base in ("sd10", "ppd")
               for ref in (base, base + "_lane", base + "_shuffle")]


def values(source):
    driving = [r for r in records(source / "driving.csv") if r["profile"] == "extreme"]
    cells = {(r["model"], r["task"], r["seed"]): (int(r["success"]), int(r["n"])) for r in driving}
    expected = {(name, task, s) for name, task in product(NAMES, "AB")
                for s in (("",) if name == "gap" else ("11", "22", "33"))}
    if (len(cells) != len(driving) or cells.keys() != expected or len({n for k, n in cells.values()}) != 1
            or any(not 0 <= k <= n or not n for k, n in cells.values())):
        raise ValueError("Require paired Extreme driving results")
    rates = {(m, t): np.array([100 * k / n for (name, task, _), (k, n) in cells.items()
                              if m == name and t == task]) for m, t in product(NAMES, "AB")}
    effects = {}
    for row in records(source / "effects.csv"):
        key = row["reference"], row["target"], row["task"]
        if row["profile"] != "extreme" or key[:2] not in COMPARISONS or key[2] == "all":
            continue
        ref, target, task = key
        lo, mid, hi = [float(row[k]) for k in ("lo_pp", "delta_pp", "hi_pp")]
        expected_delta = rates[target, task].mean() - rates[ref, task].mean()
        if key in effects or not lo <= mid <= hi or not math.isclose(mid, expected_delta, abs_tol=1e-5):
            raise ValueError("Unexpected or inconsistent paired effect")
        effects[key] = lo, mid, hi
    if len(effects) != 12:
        raise ValueError("Missing comparisons")
    return rates, effects


def draw(ax, x, y, color, marker, name=None):
    lo, mid, hi = x
    ax.errorbar(mid, y, xerr=[[max(0., mid - lo)], [max(0., hi - mid)]], fmt=marker, color=color,
                capsize=1.55, capthick=.8, elinewidth=.9, markersize=3.9, label=name)


def render(source, out, audit=False):
    rates, effects = values(source)
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "weaving-auxiliary",
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(180 / 25.4, 123 / 25.4))
    fig.subplots_adjust(left=.152, bottom=.133, top=.842, right=.975, wspace=.46)
    for ax, letter, title in ((a, "a", "Independent driving in Extreme"),
                              (b, "b", "Acceleration vs controls in Extreme")):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-13, 9),
                    textcoords="offset points", weight="bold", fontsize=9)
        ax.set_title(title, loc="left", pad=9)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, linewidth=.45, color="#DFE6EB")
        ax.tick_params(axis="x", length=2.5, width=.65)
        ax.tick_params(axis="y", length=0, pad=5)
    ay = np.array([0, 1, 2, 3.45, 4.45, 5.45, 6.45, 7.9, 8.9, 9.9, 10.9])
    a.set_ylim(11.45, -.55)
    a.set_yticks(ay, list(NAMES.values()))
    for line in (2.72, 7.17):
        a.axhline(line, color="#BAC9D3", linewidth=.65)
    low = max(0, 10 * math.floor((min(x.min() for x in rates.values()) - 2) / 10))
    a.set_xlim(low - 1, 102)
    a.set_xticks(np.arange(low, 101, 20 if low < 30 else 10))
    a.set_xlabel("Success (%, mean and seed range)")
    by = np.array([0., 1., 2., 3.6, 4.6, 5.6])
    b.set_yticks(by, ["SD ×10", "SD ×10 + lane", "SD ×10 + shuffled",
                      "PPD", "PPD + lane", "PPD + shuffled"])
    b.set_ylim(6.15, -.55)
    b.axhline(2.8, color="#BAC9D3", linewidth=.65)
    b.axvline(0, color="#788A97", linewidth=.8)
    b.set_xlim(5 * math.floor((min(v[0] for v in effects.values()) - 1) / 5),
               5 * math.ceil((max(v[2] for v in effects.values()) + 1) / 5))
    b.xaxis.set_major_locator(mpl.ticker.MaxNLocator(6, integer=True))
    b.set_xlabel("Paired change (percentage points, 95% interval)")
    for sign, (task, title, color, marker) in zip((-1, 1), TASKS):
        for i, name in enumerate(NAMES):
            x = rates[name, task]
            draw(a, (x.min(), x.mean(), x.max()), ay[i] + sign * .18,
                 color, marker, title if i == 0 else None)
        for y, (ref, target) in zip(by, COMPARISONS):
            draw(b, effects[ref, target, task], y + sign * .155, color, marker)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .986),
               ncol=2, columnspacing=2, handlelength=1.35)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / "auxiliary.alignment.json",
                                          overlay_svg=out / "auxiliary.alignment.svg", tolerance_pt=1.5,
                                          gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / "auxiliary.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "auxiliary.svg", metadata={"Date": None})
    fig.savefig(out / "auxiliary.png", dpi=300)
    fig.savefig(out / "auxiliary.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Run panel alignment checks before export")
    args = parser.parse_args()
    render(args.source, args.out, args.audit)
