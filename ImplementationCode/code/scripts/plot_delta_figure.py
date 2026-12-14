"""Per-seed change in test MSE from L=96 to L=336, for the report's results figure.

Reads ImplementationCode/result/report_bundle/paired_length_differences.csv and
writes ImplementationCode/result/figures/delta_per_seed.{pdf,png}.

Run from the repository root:
    uv run --with matplotlib python ImplementationCode/code/scripts/plot_delta_figure.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "result" / "report_bundle" / "paired_length_differences.csv"
OUT = ROOT / "result" / "figures"

ARMS = [("default", "Default"), ("tuned", "Tuned"), ("extended", "Extended"),
        ("delayed", "Delayed"), ("DLinear", "DLinear")]
DATASETS = [("ETTh1", "ETTh1"), ("electricity", "Electricity")]
SEEDS = ["2021", "2022", "2023"]
JITTER = {"2021": -0.11, "2022": 0.0, "2023": 0.11}
X = [0, 1, 2, 3, 4.5]  # extra gap before the DLinear control

# Reference palette (light): slot 1 blue for the Transformer, slot 2 orange for DLinear.
TRANSFORMER = "#257de0"
DLINEAR = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelcolor": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load():
    delta = defaultdict(dict)
    with open(SRC, newline="") as f:
        for row in csv.DictReader(f):
            delta[(row["dataset"], row["condition"])][row["seed"]] = float(row["mse_long_minus_short"])
    return delta


def main():
    delta = load()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))

    for ax, (key, title) in zip(axes, DATASETS):
        ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
        for x, (arm, _) in zip(X, ARMS):
            color = DLINEAR if arm == "DLinear" else TRANSFORMER
            vals = [delta[(key, arm)][s] for s in SEEDS]
            ax.scatter([x + JITTER[s] for s in SEEDS], vals, s=22, color=color,
                       edgecolors="white", linewidths=1.0, alpha=0.9, zorder=3)
            mean = sum(vals) / len(vals)
            ax.hlines(mean, x - 0.26, x + 0.26, color=INK, lw=1.6, zorder=4)

        ax.set_title(title, color=INK, fontsize=9, loc="left")
        ax.set_xticks(X)
        ax.set_xticklabels([label for _, label in ARMS], fontsize=7)
        ax.set_xlim(-0.6, 5.1)
        ax.tick_params(axis="both", length=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Δ = MSE(L=336) − MSE(L=96)")
    axes[0].set_ylim(-0.13, 0.18)
    axes[1].set_ylim(-0.055, 0.045)

    # Direction cue, once, in the first panel.
    axes[0].text(5.05, 0.172, "↑ worse at L=336", color=INK_2, fontsize=7, va="top", ha="right")
    axes[0].text(5.05, -0.124, "↓ better at L=336", color=INK_2, fontsize=7, va="bottom", ha="right")

    handles = [
        Line2D([], [], marker="o", ls="", color=TRANSFORMER, markeredgecolor="white", markersize=5,
               label="Transformer, one seed"),
        Line2D([], [], marker="o", ls="", color=DLINEAR, markeredgecolor="white", markersize=5,
               label="DLinear, one seed"),
        Line2D([], [], color=INK, lw=1.6, label="mean of 3 seeds"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.995, 1.0), handlelength=1.4, handletextpad=0.5, columnspacing=1.4)

    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "delta_per_seed.pdf")
    fig.savefig(OUT / "delta_per_seed.png", dpi=300)
    print("wrote", OUT / "delta_per_seed.pdf")


if __name__ == "__main__":
    main()
