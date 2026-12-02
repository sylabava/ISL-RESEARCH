"""Regenerate 300-DPI Dual-Dataset Pareto Figure with zero label or marker collisions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIRS = [
    Path(r"C:\Users\SYLA\Desktop\RESEARCH\Q1_Figures"),
    Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments\revision_outputs\figures"),
]

# (Display label, Params_M, Acc_60, Group, xytext=(dx, dy), ha, va)
isl_pts = [
    ("Conv4 (87.15%)",               0.11, 87.15, "CNN",               (6, -13),   "left",   "center"),
    ("ISLMobileHybrid (80.18%)",     0.51, 80.18, "Scratch Tr",        (8, -2),    "left",   "center"),
    ("ISLLiteFormer (82.02%)",       1.32, 82.02, "Scratch Tr",        (8, -2),    "left",   "center"),
    ("DuoGen-STAG (1.50M)\n(88.55%)",1.50, 88.55, "Edge Winner",       (-4, 15),   "center", "bottom"),
    ("Conv4+LiteFormer (Ch)\n(86.69%)", 1.50, 86.69, "Edge Fusion",    (10, -10),  "left",   "top"),
    ("ResNet-12 (84.34%)",          12.42, 84.34, "CNN",               (9, -2),    "left",   "center"),
    ("ResNet-18 (78.73%)",          11.18, 78.73, "CNN",               (8, -2),    "left",   "center"),
    ("ResNet-34 (75.45%)",          21.28, 75.45, "CNN",               (8, -2),    "left",   "center"),
    ("Conv4+Swin-T (Score)\n(90.93%)", 27.63, 90.93, "Pretrained Fusion", (-14, 10), "right", "bottom"),
    ("Swin-T (89.37%)",             27.52, 89.37, "Pretrained Tr",     (-12, -1),  "right",  "center"),
    ("MaxViT-T (87.65%)",           30.14, 87.65, "Pretrained Tr",     (-10, -14), "right",  "top"),
    ("Conv4+ViT-B/16 (Score)\n(93.38%)", 85.91, 93.38, "Server Winner", (-10, 12), "right",  "bottom"),
    ("ViT-B/16 (92.23%)",           85.80, 92.23, "Pretrained Tr",     (14, 8),    "left",   "bottom"),
    ("Conv4+ViT-B/32 (Score)\n(91.94%)", 87.57, 91.94, "Pretrained Fusion", (14, -12), "left", "top"),
    ("ViT-B/32 (89.13%)",           87.46, 89.13, "Pretrained Tr",     (12, -14),  "left",   "top"),
]

asl_pts = [
    ("Conv4 (78.60%)",               0.11, 78.60, "CNN",               (6, -13),   "left",   "center"),
    ("ISLLiteFormer (72.51%)",       1.32, 72.51, "Scratch Tr",        (8, -2),    "left",   "center"),
    ("Conv4+LiteFormer (Ch)\n(81.61%)", 1.50, 81.61, "Edge Winner",    (8, 13),    "left",   "bottom"),
    ("DuoGen-STAG (Spatial) (80.12%)", 1.50, 80.12, "Edge Fusion",     (11, -1),   "left",   "center"),
    ("Conv4+LiteFormer (PAGF) (79.23%)", 1.50, 79.23, "Edge Fusion",   (11, -14),  "left",   "top"),
    ("ResNet-12 (80.91%)",          12.42, 80.91, "CNN",               (8, 12),    "left",   "bottom"),
    ("Swin-T (90.63%)",             27.52, 90.63, "Pretrained Tr",     (-10, 14),  "right",  "bottom"),
    ("Conv4+Swin-T (Score) (90.61%)", 27.63, 90.61, "Pretrained Fusion", (-12, -1),"right",  "center"),
    ("Conv4+Swin-T (Gated) (89.94%)", 27.80, 89.94, "Pretrained Fusion", (-12, -16),"right", "top"),
    ("ViT-B/16 (90.73%)",           85.80, 90.73, "Server Winner",     (0, 14),    "center", "bottom"),
    ("Conv4+ViT-B/16 (Gated)\n(89.22%)", 86.10, 89.22, "Pretrained Fusion", (14, 1), "left", "center"),
    ("Conv4+ViT-B/16 (Score)\n(88.28%)", 85.91, 88.28, "Pretrained Fusion", (-12, -18), "right", "top"),
]

styles = {
    "CNN":               ("#5B9BD5", "s", 65),
    "Scratch Tr":        ("#A5A5A5", "^", 65),
    "Edge Fusion":       ("#ED7D31", "D", 75),
    "Edge Winner":       ("#2E7D32", "*", 220),
    "Pretrained Tr":     ("#7030A0", "o", 75),
    "Pretrained Fusion": ("#C00000", "P", 85),
    "Server Winner":     ("#B71C1C", "*", 230),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300)

for ax, pts, title, ylim, xlim in [
    (ax1, isl_pts, "(a) Mendeley ISL (Full-Scene, 20 Words, 6 Signers)", (73.5, 96.2), (0.06, 950)),
    (ax2, asl_pts, "(b) ASL Dataset A (Hand-Cropped, 24 Letters, 5 Signers)", (70.5, 93.6), (0.06, 950)),
]:
    sorted_pts = sorted(pts, key=lambda x: x[1])
    frontier = []
    best_y = -1
    for item in sorted_pts:
        p, acc = item[1], item[2]
        if acc > best_y:
            frontier.append((p, acc))
            best_y = acc
    fx, fy = zip(*frontier)
    ax.plot(fx, fy, "--", color="#333333", linewidth=1.3, alpha=0.65, label="Pareto Frontier", zorder=2)

    seen_grp = set()
    for lbl_txt, p, acc, grp, (dx, dy), ha, va in pts:
        col, mk, sz = styles[grp]
        leg_lbl = grp if grp not in seen_grp else None
        seen_grp.add(grp)
        ax.scatter(p, acc, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4, label=leg_lbl)
        use_arrow = abs(dx) >= 10 or abs(dy) >= 12
        arrow_kw = dict(arrowstyle="-", color="#666666", lw=0.6, shrinkA=0, shrinkB=4) if use_arrow else None
        ax.annotate(
            lbl_txt,
            (p, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if "Winner" in grp else "normal",
            ha=ha, va=va, color="#111111", arrowprops=arrow_kw,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Parameters (Millions, Log Scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("60-Cell Mean Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.4, frameon=True, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Cross-Language Accuracy vs. Parameter Pareto Frontier (ISL & ASL, 60-Cell Averages)", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout(rect=[0, 0.06, 1, 0.98])

for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)
    out = d / "fig_cross_dataset_pareto_isl_asl.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved: {out} ({out.stat().st_size/1024:.1f} KB)")
plt.close(fig)
