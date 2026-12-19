"""Draw the result figures of the paper from the finished runs.

Purpose : Figure 2 (accuracy of every model, mean and standard deviation over seeds)
          and Figure 3 (mean learned gate map of DuoGen-STAG on the unseen test signer).
Inputs  : argv[1] = runs directory, argv[2] = output directory, argv[3] (optional) = tag
Outputs : <out>/fig2_accuracy.pdf, <out>/fig3_gate_maps.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from make_tables import seed_table

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
ROWS = [("stag", "DuoGen-STAG (1.50 M)", BLUE), ("chanpre", "Post-pooling gate (1.50 M)", BLUE),
        ("channel", "Channel gating (1.50 M)", BLUE), ("nogate", "Pre-pooling, no gate (1.46 M)", BLUE),
        ("score", "Score fusion (1.43 M)", BLUE), ("resnet12", "ResNet-12 (12.42 M)", ORANGE),
        ("conv4", "Conv4 (0.11 M)", ORANGE), ("liteformer", "SignLiteFormer (1.32 M)", ORANGE),
        ("resnet18", "ResNet-18 (11.18 M)", ORANGE)]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42})


def fig_accuracy(runs, out, tag):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (d, title) in zip(axes, (("isl", "ISL"), ("asl", "ASL"))):
        t = seed_table(runs / d / tag, 42)
        for i, (m, label, color) in enumerate(ROWS):
            if m not in t:
                continue
            v = np.array([r["overall"] for r in t[m].values()])
            y = len(ROWS) - 1 - i
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt="o", ms=5, color=color, ecolor=color, elinewidth=1.2, capsize=0)
            ax.text(v.mean() + v.std(ddof=1) + 0.35, y, f"{v.mean():.1f}", va="center", ha="left", fontsize=7, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(74, 97)
        ax.set_xlabel("60-cell average accuracy (%)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[1] for r in ROWS][::-1])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="Conv4 + SignLiteFormer fusion"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=5, label="Single encoder")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.6, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "fig2_accuracy.pdf")


def fig_gate(runs, out, tag):
    cmap = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.3))
    for ax, (d, title, job) in zip(axes, (("isl", "ISL (full scene)", "CS_5w"), ("asl", "ASL (hand crop)", "CS_all"))):
        maps = []
        for f in sorted((runs / d / tag).glob(f"stag_seed*_split42_{job}.json")):
            maps.append(np.array(json.loads(f.read_text())["gate_maps"]["unseen_signers|5"]))
        g = np.mean(maps, axis=0)
        im = ax.imshow(g, cmap=cmap, vmin=0.4, vmax=0.7)
        for (r, c), v in np.ndenumerate(g):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="#ffffff" if v > 0.55 else INK)
        ax.set_xticks(np.arange(-0.5, 7), minor=True)
        ax.set_yticks(np.arange(-0.5, 7), minor=True)
        ax.grid(which="minor", color="#ffffff", lw=1.5)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{title}, mean of {len(maps)} seeds", fontsize=8.5, color=INK, loc="left")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06, aspect=40)
    cb.set_label("Mean gate value G (1 = CNN branch only, 0 = transformer branch only)", fontsize=7)
    cb.outline.set_visible(False)
    fig.savefig(out / "fig3_gate_maps.pdf", bbox_inches="tight")


if __name__ == "__main__":
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else "adamw3000cos_val"
    out.mkdir(parents=True, exist_ok=True)
    fig_accuracy(runs, out, tag)
    fig_gate(runs, out, tag)
    print("figures written")
