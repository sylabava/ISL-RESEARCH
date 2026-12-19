"""Draw the example figures of the paper from trained models and cached images.

Purpose : (a) gate maps of single images next to the image and the MediaPipe hand outline;
          (b) what the occlusion test feeds to the models;
          (c) accuracy against computation (GFLOPs) for the compared models.
Inputs  : argv[1] = runs directory, argv[2] = output directory; expects cache_<d>.npz,
          hands_<d>.npz and cost.json (from measure_cost.py) in the working directory.
Outputs : <out>/fig4_gate_examples.pdf, fig5_occlusion_examples.pdf, fig6_cost.pdf
Notes   : nothing is hand-picked. The seed shown is the one whose gate-vs-hand AUROC is
          closest to the mean over seeds. Images are the first image with a detected hand
          of the first, middle and last class (alphabetical) of the unseen test signer.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

import duogen_exp as D
from make_tables import seed_table

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
CMAP = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])
TAG = "adamw3000cos_val"
SETS = (("isl", "ISL", "CS_5w"), ("asl", "ASL", "CS_all"))
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42})


def pick(runs, d, job):
    """Representative seed, three image indices, data, hand masks."""
    rows = json.loads((runs / d / TAG / "gate_vs_hand.json").read_text())["stag"]
    mean = np.mean([r["gate_auroc"] for r in rows])
    seed = min(rows, key=lambda r: abs(r["gate_auroc"] - mean))["seed"]
    data = D.Data(f"cache_{d}.npz", torch.device("cpu"))
    h = np.load(f"hands_{d}.npz")
    signer = data.signers[-1]
    classes = sorted({data.cls[i] for i in range(len(data.cls)) if data.signer[i] == signer and h["det"][i]})
    idx = []
    for c in (classes[0], classes[len(classes) // 2], classes[-1]):
        idx.append(next(i for i in range(len(data.cls)) if data.signer[i] == signer and data.cls[i] == c and h["det"][i]))
    model = D.ProtoModel("stag")
    model.load_state_dict(torch.load(runs / d / TAG / f"stag_seed{seed}_split42_{job}.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        zc, zt = model.features(*data.batch(idx, False))
        g = model.gate_values(zc, zt).float().mean(1).numpy()
    print(d, "seed", seed, "classes", [data.cls[i] for i in idx], "gate range", g.min().round(2), g.max().round(2), flush=True)
    return seed, idx, data, h["mask112"], g


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fig_gate_examples(picked, out):
    fig, axes = plt.subplots(3, 6, figsize=(7.2, 4.25))
    for b, (d, title, _) in enumerate(SETS):
        seed, idx, data, mask, g = picked[d]
        for j, i in enumerate(idx):
            col = 3 * b + j
            img = data.x112[i].permute(1, 2, 0).numpy()
            ax = axes[0, col]
            ax.imshow(img)
            ax.contour(mask[i], levels=[0.5], colors=[ORANGE], linewidths=1.2)
            ax.set_title(f"{title}: {data.cls[i]}", fontsize=7.5, color=INK, loc="left", pad=3)
            ax = axes[1, col]
            im = ax.imshow(g[j], cmap=CMAP, vmin=0.3, vmax=0.9)
            ax.set_xticks(np.arange(-0.5, 7), minor=True); ax.set_yticks(np.arange(-0.5, 7), minor=True)
            ax.grid(which="minor", color="#ffffff", lw=0.8); ax.tick_params(which="both", length=0)
            ax = axes[2, col]
            ax.imshow(img.mean(2), cmap="gray", vmin=0, vmax=255)
            ax.imshow(np.kron(g[j], np.ones((16, 16))), cmap=CMAP, vmin=0.3, vmax=0.9, alpha=0.6)
            ax.contour(mask[i], levels=[0.5], colors=[ORANGE], linewidths=1.2)
    for ax in axes.ravel():
        clean(ax)
    for r, lab in enumerate(("Input and hand outline", "Gate G (7×7)", "Gate over input")):
        axes[r, 0].set_ylabel(lab, fontsize=7.5, color=INK)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.95, bottom=0.17, wspace=0.05, hspace=0.06)
    cax = fig.add_axes([0.25, 0.115, 0.5, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Gate value G, mean over channels (1 = CNN branch only, 0 = transformer branch only)", fontsize=7)
    cb.outline.set_visible(False)
    fig.savefig(out / "fig4_gate_examples.pdf")


def fig_occlusion_examples(picked, out):
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.05))
    ar = torch.arange(112)
    for r, (d, title, _) in enumerate(SETS):
        _, idx, data, mask, _ = picked[d]
        i = idx[1]
        x = data.x112[i][None].float() / 255.0
        m = torch.from_numpy(mask[i]).float()[None, None]
        keep = F.max_pool2d(m, 25, stride=1, padding=12)
        rows, cols = ar[m[0, 0].amax(1) > 0], ar[m[0, 0].amax(0) > 0]
        box = torch.zeros_like(m)
        box[..., max(int(rows.min()) - 6, 0):int(rows.max()) + 7, max(int(cols.min()) - 6, 0):int(cols.max()) + 7] = 1
        mean = x.mean((2, 3), keepdim=True)
        variants = (x, x * (1 - m) + mean * m, x * (1 - box) + mean * box, 0.5 + 0.0 * x - 0.3 * m,
                    x * keep + mean * (1 - keep))
        for c, v in enumerate(variants):
            axes[r, c].imshow(v[0].permute(1, 2, 0).numpy())
            clean(axes[r, c])
        axes[r, 0].set_ylabel(f"{title}: {data.cls[i]}", fontsize=7.5, color=INK)
    for c, lab in enumerate(("Clean", "Hand erased", "Hand box erased", "Hand shape only", "Background erased")):
        axes[0, c].set_title(lab, fontsize=7.5, color=INK)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.93, bottom=0.01, wspace=0.04, hspace=0.04)
    fig.savefig(out / "fig5_occlusion_examples.pdf")


def fig_cost(runs, out):
    cost = json.load(open("cost.json"))
    rows = [("stag", "DuoGen-STAG", BLUE, (6, 6)), ("score", "Score fusion", BLUE, (7, -8)),
            ("conv4", "Conv4", ORANGE, (-6, -3)), ("liteformer", "SignLiteFormer", ORANGE, (-6, -3)),
            ("resnet18", "ResNet-18", ORANGE, (6, -3)), ("resnet12", "ResNet-12", ORANGE, (-6, 7))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (d, title, _) in zip(axes, SETS):
        t = seed_table(runs / d / TAG, 42)
        for m, label, color, off in rows:
            v = np.array([r["overall"] for r in t[m].values()])
            x = cost[m]["gflops"]
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=5.5 if m != "stag" else 7, color=color,
                        ecolor=color, elinewidth=1.1, capsize=0, mec="#ffffff", mew=0.8)
            ax.annotate(label, (x, v.mean()), xytext=off, textcoords="offset points", fontsize=7, color=INK,
                        ha="left" if off[0] > 0 else "right", fontweight="bold" if m == "stag" else "normal")
        ax.set_xscale("log"); ax.set_xlim(0.035, 14)
        ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
        ax.set_xlabel("GFLOPs per image (log scale)")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("60-cell average accuracy (%)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="Conv4 + SignLiteFormer fusion"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=5, label="Single encoder")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig6_cost.pdf")


if __name__ == "__main__":
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    picked = {d: pick(runs, d, job) for d, _, job in SETS}
    fig_gate_examples(picked, out)
    fig_occlusion_examples(picked, out)
    fig_cost(runs, out)
    print("figures written")
