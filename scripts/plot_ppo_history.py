"""PPO history. Plot only observed checkpoints, with continuation separate from initial training."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_capacity import BLUE, INK, ORANGE, STYLE, records

MODELS = {"w16": ("16", BLUE, "o"), "w32": ("32", "#98578A", "v"),
          "w64": ("64", "#30785B", "^"), "small": ("112", ORANGE, "s"),
          "teacher": ("256", "#4C568E", "D"), "extended": ("256 resumed", "#4C568E", "D")}
SEEDS = (11, 22, 33)


def series(rows, model, task, metric, panel="capacity"):
    subset = [r for r in rows if r["model"] == model and r["task"] == task and r.get("panel", panel) == panel]
    offset = 65536 if model == "extended" else 0
    interval = 16384 if "panel" in rows[0] else 4096
    steps = np.arange(interval, 65537, interval) + offset
    values = {}
    for r in subset:
        key = int(r["seed"]), int(r["step"])
        n = int(r["n"])
        if n <= 0 or key in values or sum(int(r[f]) for f in ("success", "miss", "timeout", "collision", "teleport")) != n:
            raise ValueError("Repeated or invalid point")
        values[key] = float(r[metric]) if metric == "mean_return" else int(r[metric])*100/n
    if set(values) != {(s, x) for s in SEEDS for x in steps}:
        raise ValueError("Incomplete seed trajectory")
    return steps / 1024, np.array([[values[s, x] for x in steps] for s in SEEDS])


def axes_grid(titles, rows=3):
    fig, axes = plt.subplots(rows, 2, figsize=(180/25.4, (rows*48 + 23)/25.4))
    fig.subplots_adjust(left=.108, right=.975, bottom=.104 if rows == 2 else .08,
                        top=.873 if rows == 2 else .902, hspace=.55, wspace=.295)
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        ax.annotate("abcdef"[i], (0, 1), xycoords="axes fraction", xytext=(-14, 7),
                    textcoords="offset points", weight="bold", fontsize=9)
        ax.set_title(title, pad=7, loc="left")
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linewidth=.45, color="#DFE6EB")
        ax.tick_params(length=2.5, width=.65, pad=3)
        if i >= (rows-1)*2:
            ax.set_xlabel("PPO decisions (×1,024)")
    return fig, axes.ravel()


def comparison(ax, rows, task, metric, ylabel):
    ax.axvline(64, color="#A3B1BD", lw=.65, ls=":")
    for key, (name, color, marker) in MODELS.items():
        x, results = series(rows, key, task, metric)
        ax.plot(x, results.mean(0), color=color, marker=marker, lw=1.05,
                ms=2.5 if len(x) > 4 else 3.6, label=name, linestyle="--" if key == "extended" else "-",
                mfc="white" if key == "extended" else color, mew=.75)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_xlim(0, 131)
    ax.set_ylabel(ylabel)
    if metric == "success":
        ax.set_ylim(0 if "panel" not in rows[0] else 25, 103)
    if metric in ("miss", "timeout"):
        ax.set_ylim(bottom=-.035*ax.get_ylim()[1])


def top_legend(fig, ax, count):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=count,
               columnspacing=1.8, handlelength=1.9, bbox_to_anchor=(.54, .995))


def export(fig, out, name, audit):
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / (name + ".alignment.json"),
                                          overlay_svg=out / (name + ".alignment.svg"), tolerance_pt=1.5,
                                          gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
    svg = out / (name + ".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
    fig.savefig(out / (name + ".png"), dpi=300)
    fig.savefig(out / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def render(source, out, audit=False):
    mpl.rcParams.update(STYLE)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "ppo-history"})
    train, val = (records(source / f"{name}.csv") for name in ("training", "validation"))
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = axes_grid(["Training return", "Training success", "Hard validation return",
                           "Hard validation success", "Hard merge (A)", "Hard exit (B)"])
    for i, ax in enumerate(axes):
        ret = i in (0, 2)
        comparison(ax, train if i < 2 else val, "AB"[i-4] if i >= 4 else "all",
                   "mean_return" if ret else "success", "Mean return" if ret else "Success (%)")
    top_legend(fig, axes[0], 6)
    export(fig, out, "learning", audit)

    fig, axes = axes_grid([f"Hard validation · PPO {name}" for name, _, _ in MODELS.values()])
    for ax, key in zip(axes, MODELS):
        x, results = series(val, key, "all", "success")
        for i, (s, color, marker) in enumerate(zip(SEEDS, (BLUE, ORANGE, "#80568B"), ("o", "s", "^"))):
            ax.plot(x, results[i], color=color, marker=marker, lw=1, ms=3.3, label=f"Seed {s}")
        ax.set_xticks(x)
        ax.set_xlim(x[0]-2, x[-1]+2)
        ax.set_ylabel("Success (%)")
        ax.set_ylim(-3, 103)
    top_legend(fig, axes[0], 3)
    export(fig, out, "seeds", audit)

    fig, axes = axes_grid(["Training misses", "Training timeouts",
                           "Hard advantage of PPO 112 over 16", "Earlier Hard validation panel"], 2)
    comparison(axes[0], train, "all", "miss", "Miss (%)")
    comparison(axes[1], train, "all", "timeout", "Timeout (%)")
    axes[2].axhline(0, lw=.65, color=INK, ls=":")
    for task, color, marker, name in zip(("all", "A", "B"), (INK, BLUE, ORANGE), ("o", "^", "s"),
                                         ("Mean", "Merge", "Exit")):
        x, teacher = series(val, "small", task, "success")
        _, student = series(val, "w16", task, "success")
        axes[2].plot(x, (teacher-student).mean(0), color=color, marker=marker, lw=1, ms=3.3, label=name)
    axes[2].set_ylabel("Difference (pp)")
    axes[2].set_ylim(-6, 91)
    axes[2].yaxis.grid(False)
    axes[2].legend(loc="upper right", ncol=3, handlelength=1.2, columnspacing=1.1, fontsize=6.5)
    for key in ("small", "teacher"):
        name, color, marker = MODELS[key]
        x, res = series(val, key, "all", "success", "pilot")
        axes[3].fill_between(x, res.min(0), res.max(0), color=color, alpha=.13, linewidth=0)
        axes[3].plot(x, res.mean(0), color=color, marker=marker, lw=1, ms=3.3, label=name)
    axes[3].set_ylim(65, 103)
    axes[3].set_ylabel("Success (%)")
    for ax in axes[2:]:
        ax.set_xticks([16, 32, 48, 64])
        ax.set_xlim(14, 66)
    top_legend(fig, axes[0], 6)
    export(fig, out, "diagnostics", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    render(args.source, args.out, args.audit)
