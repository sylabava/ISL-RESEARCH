r"""
Q1 Manuscript Polish Suite:
  PART 1: 300-DPI 7x7 Spatial Gate Interpretability Heatmaps (DuoGen-STAG on ISL & ASL)
          + 300-DPI Dual-Dataset Accuracy-vs-Params Pareto Frontier Figure
  PART 2: Complete Multi-Fold Leave-One-Signer-Out (LOSO) Validation on BOTH Datasets:
          - 6-Fold Sanitized LOSO on Mendeley ISL (User_1..User_6; excludes the 150 known
            exact MD5 duplicate frames in `doctor` between User_5 and User_6 for strict zero leakage!)
          - 5-Fold LOSO on ASL Finger Spelling Dataset A (Signers A..E)
          Models (5 flagship benchmarks):
            1. Conv4 (0.11 M)
            2. Conv4 + ISLLiteFormer [ChannelGated] (1.50 M)
            3. Conv4 + ISLLiteFormer [SpatialGated / DuoGen-STAG] (1.50 M)
            4. ViT-B/16 (85.8 M)
            5. Conv4 + ViT-B/16 [Weighted Score Fusion] (85.9 M)

Auto-resumes cleanly after every (Dataset, Fold, Model) entry!
"""

import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
FIG_DIR = OUT_DIR / "q1_figures"
DEST_FIG_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\Q1_Figures")
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
ISL_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
ASL_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\ASL_PUGEAULT\rgb_data")

OUT_LOSO_CSV = "q1_loso_isl6_asl5_winners.csv"
OUT_GATE_JSON = "q1_stag_spatial_gate_stats.json"

FIG_DIR.mkdir(parents=True, exist_ok=True)
DEST_FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import run_simultaneous_all_transformers as sim_tr
import run_all_cnn_transformer_fusions_master as fus_mod
import run_duogen_pagf_ablation as pagf_mod
import run_asl_pugeault_q1_validation as asl_mod


# =====================================================================
# PART 1A: 300-DPI 7x7 SPATIAL GATE HEATMAPS (DUOGEN-STAG)
# =====================================================================
@torch.no_grad()
def extract_spatial_gate_map(model: pagf_mod.DuoGenPAGFProtoNet, img_path: str, store84, store112, device):
    model.eval()
    x84 = store84.get(img_path).unsqueeze(0).to(device).float() / 255.0
    x112 = store112.get(img_path).unsqueeze(0).to(device).float() / 255.0
    fc_map, ft_map = model._extract_spatial(x84, x112)
    zc = model.proj_cnn_sp(fc_map.float())
    zt = model.proj_tr_sp(ft_map.float())
    g = model.spatial_gate(torch.cat([zc, zt], dim=1))  # (1, 128, 7, 7)
    g_mean = g[0].mean(dim=0).cpu().numpy()             # (7, 7) mean CNN gate weight in (0, 1)
    return g_mean


def generate_stag_heatmaps(device):
    print("\n=== PART 1A: Generating 300-DPI DuoGen-STAG 7x7 Spatial Gate Heatmaps ===", flush=True)
    store84 = exp_mod.FastImageStore(target_size=84)
    store112 = exp_mod.FastImageStore(target_size=112)

    # 1. Train DuoGen-STAG on ISL Simultaneous 14/3/3 (Train U1-U4 x 14, Test U6 x {afraid, bad, pain})
    (isl_tr, isl_tr_cm), _, (isl_u6, isl_u6_cm) = pagf_mod.build_simultaneous_splits(ISL_ROOT, 3)
    exp_mod.set_seed(42)
    m_isl = pagf_mod.DuoGenPAGFProtoNet("Spatial_Gated")
    m_isl = pagf_mod.train_variant(m_isl, isl_tr, isl_tr_cm, store84, store112, 3, 5, 15, device, meta_iters=200, seed=42)

    # Pick representative unseen User_6 frames for each unseen class
    isl_vis_classes = ["afraid", "bad", "pain"]
    isl_panels = []
    isl_center_vals, isl_border_vals = [], []
    for cls in isl_vis_classes:
        c_samples = [s[0] for s in isl_u6 if s[1] == cls]
        pick = c_samples[len(c_samples) // 2]
        gmap = extract_spatial_gate_map(m_isl, pick, store84, store112, device)
        isl_panels.append((f"ISL Unseen: '{cls}' (User_6)", pick, gmap))
        # Aggregate quantitative center (3x3 inner) vs border (outer ring) across 30 frames/class
        for sp in c_samples[::5]:
            gm = extract_spatial_gate_map(m_isl, sp, store84, store112, device)
            isl_center_vals.append(float(gm[2:5, 2:5].mean()))
            mask = np.ones((7, 7), dtype=bool); mask[1:6, 1:6] = False
            isl_border_vals.append(float(gm[mask].mean()))
    del m_isl; gc.collect(); torch.cuda.empty_cache()

    # 2. Train DuoGen-STAG on ASL Simultaneous 14/5/5 (Train A,B,C x 14, Test E x 5 unseen letters)
    _, _, (asl_tr, asl_tr_cm, _, _, asl_e, _) = asl_mod.build_asl_splits(ASL_ROOT)
    exp_mod.set_seed(42)
    m_asl = pagf_mod.DuoGenPAGFProtoNet("Spatial_Gated")
    m_asl = pagf_mod.train_variant(m_asl, asl_tr, asl_tr_cm, store84, store112, 5, 5, 15, device, meta_iters=200, seed=42)

    asl_vis_classes = ["a", "h", "v"]
    asl_panels = []
    asl_center_vals, asl_border_vals = [], []
    for cls in asl_vis_classes:
        c_samples = [s[0] for s in asl_e if s[1] == cls]
        pick = c_samples[len(c_samples) // 2]
        gmap = extract_spatial_gate_map(m_asl, pick, store84, store112, device)
        asl_panels.append((f"ASL Unseen: '{cls.upper()}' (Signer E)", pick, gmap))
        for sp in c_samples[::5]:
            gm = extract_spatial_gate_map(m_asl, sp, store84, store112, device)
            asl_center_vals.append(float(gm[2:5, 2:5].mean()))
            mask = np.ones((7, 7), dtype=bool); mask[1:6, 1:6] = False
            asl_border_vals.append(float(gm[mask].mean()))
    del m_asl; gc.collect(); torch.cuda.empty_cache()

    stats_out = {
        "ISL_Unseen_U6": {
            "center_3x3_G_cnn_mean": round(float(np.mean(isl_center_vals)), 4),
            "border_ring_G_cnn_mean": round(float(np.mean(isl_border_vals)), 4),
            "center_minus_border": round(float(np.mean(isl_center_vals) - np.mean(isl_border_vals)), 4),
        },
        "ASL_Unseen_E": {
            "center_3x3_G_cnn_mean": round(float(np.mean(asl_center_vals)), 4),
            "border_ring_G_cnn_mean": round(float(np.mean(asl_border_vals)), 4),
            "center_minus_border": round(float(np.mean(asl_center_vals) - np.mean(asl_border_vals)), 4),
        },
    }
    (OUT_DIR / OUT_GATE_JSON).write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print("  Spatial gate center-vs-border stats:", json.dumps(stats_out), flush=True)

    # Plot 6 rows (3 ISL + 3 ASL) x 4 cols: Original | Conv4 Gate G(h,w) | LiteFormer Gate 1-G(h,w) | Bilinear Overlay
    all_panels = isl_panels + asl_panels
    fig, axes = plt.subplots(len(all_panels), 4, figsize=(11.5, 14.2), dpi=300)
    col_titles = [
        "Input Frame (Unseen Signer & Sign)",
        "Conv4 Local Gate  G(h,w)  (7×7)",
        "LiteFormer Global Gate  1−G(h,w)",
        "Spatial Gate Overlay (Red = Conv4)",
    ]
    for ci, ct in enumerate(col_titles):
        axes[0, ci].set_title(ct, fontsize=10, fontweight="bold", pad=8)

    for ri, (label, img_path, gmap) in enumerate(all_panels):
        im = Image.open(img_path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=float) / 255.0
        g_up = np.asarray(
            Image.fromarray((np.clip(gmap, 0, 1) * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR),
            dtype=float,
        ) / 255.0

        # Col 0: Input
        axes[ri, 0].imshow(arr)
        axes[ri, 0].set_ylabel(label, fontsize=9, fontweight="bold", rotation=90, labelpad=6)

        # Col 1: Conv4 gate G(h,w)
        im1 = axes[ri, 1].imshow(gmap, cmap="inferno", vmin=0.25, vmax=0.85, interpolation="nearest")
        for y in range(7):
            for x in range(7):
                axes[ri, 1].text(x, y, f"{gmap[y,x]:.2f}", ha="center", va="center", fontsize=5.2,
                                 color="white" if gmap[y, x] < 0.60 else "black")

        # Col 2: LiteFormer gate 1-G(h,w)
        im2 = axes[ri, 2].imshow(1.0 - gmap, cmap="viridis", vmin=0.15, vmax=0.75, interpolation="nearest")

        # Col 3: Overlay
        axes[ri, 3].imshow(arr)
        axes[ri, 3].imshow(g_up, cmap="jet", alpha=0.45, vmin=0.25, vmax=0.85)

        for ci in range(4):
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])

    fig.suptitle(
        "DuoGen-STAG (1.50 M) Learned 7×7 Spatial Gate Interpretability on Unseen Signers & Unseen Signs\n"
        f"ISL Full-Scene (Center={stats_out['ISL_Unseen_U6']['center_3x3_G_cnn_mean']:.3f} vs Border={stats_out['ISL_Unseen_U6']['border_ring_G_cnn_mean']:.3f})  |  "
        f"ASL Hand-Cropped (Center={stats_out['ASL_Unseen_E']['center_3x3_G_cnn_mean']:.3f} vs Border={stats_out['ASL_Unseen_E']['border_ring_G_cnn_mean']:.3f})",
        fontsize=11, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    for d in [FIG_DIR, DEST_FIG_DIR]:
        fig.savefig(d / "fig_stag_spatial_gate_isl_vs_asl.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved 300-DPI heatmap: {DEST_FIG_DIR / 'fig_stag_spatial_gate_isl_vs_asl.png'}", flush=True)


# =====================================================================
# PART 1B: 300-DPI DUAL-DATASET ACCURACY-VS-PARAMETERS PARETO FIGURE
# =====================================================================
def generate_pareto_figure():
    print("\n=== PART 1B: Generating 300-DPI Dual-Dataset Accuracy-vs-Params Pareto Figure ===", flush=True)
    # Exact verified 60-cell averages from our completed CSVs
    isl_pts = [
        ("Conv4", 0.11, 87.15, "CNN"),
        ("ResNet-12", 12.42, 84.34, "CNN"),
        ("ResNet-18", 11.18, 78.73, "CNN"),
        ("ResNet-34", 21.28, 75.45, "CNN"),
        ("ISLMobileHybrid", 0.51, 80.18, "Scratch Tr"),
        ("ISLLiteFormer", 1.32, 82.02, "Scratch Tr"),
        ("DuoGen-STAG (Spatial)", 1.50, 88.55, "Edge Winner"),
        ("Conv4+LiteFormer (Ch)", 1.50, 86.69, "Edge Fusion"),
        ("Swin-T", 27.52, 89.37, "Pretrained Tr"),
        ("MaxViT-T", 30.14, 87.65, "Pretrained Tr"),
        ("ViT-B/32", 87.46, 89.13, "Pretrained Tr"),
        ("ViT-B/16", 85.80, 92.23, "Pretrained Tr"),
        ("Conv4+Swin-T (Score)", 27.63, 90.93, "Pretrained Fusion"),
        ("Conv4+ViT-B/32 (Score)", 87.57, 91.94, "Pretrained Fusion"),
        ("Conv4+ViT-B/16 (Score)", 85.91, 93.38, "Server Winner"),
    ]
    asl_pts = [
        ("Conv4", 0.11, 78.60, "CNN"),
        ("ResNet-12", 12.42, 80.91, "CNN"),
        ("ISLLiteFormer", 1.32, 72.51, "Scratch Tr"),
        ("Conv4+LiteFormer (Ch)", 1.50, 81.61, "Edge Winner"),
        ("DuoGen-STAG (Spatial)", 1.50, 80.12, "Edge Fusion"),
        ("Conv4+LiteFormer (PAGF)", 1.50, 79.23, "Edge Fusion"),
        ("Swin-T", 27.52, 90.63, "Pretrained Tr"),
        ("ViT-B/16", 85.80, 90.73, "Server Winner"),
        ("Conv4+Swin-T (Score)", 27.63, 90.61, "Pretrained Fusion"),
        ("Conv4+Swin-T (Gated)", 27.80, 89.94, "Pretrained Fusion"),
        ("Conv4+ViT-B/16 (Gated)", 86.10, 89.22, "Pretrained Fusion"),
        ("Conv4+ViT-B/16 (Score)", 85.91, 88.28, "Pretrained Fusion"),
    ]

    styles = {
        "CNN":               ("#5B9BD5", "s", 65),
        "Scratch Tr":        ("#A5A5A5", "^", 65),
        "Edge Fusion":       ("#ED7D31", "D", 75),
        "Edge Winner":       ("#2E7D32", "*", 210),
        "Pretrained Tr":     ("#7030A0", "o", 75),
        "Pretrained Fusion": ("#C00000", "P", 85),
        "Server Winner":     ("#B71C1C", "*", 220),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    for ax, pts, title, ylim in [
        (ax1, isl_pts, "(a) Mendeley ISL (Full-Scene, 20 Words, 6 Signers)", (73.5, 95.2)),
        (ax2, asl_pts, "(b) ASL Dataset A (Hand-Cropped, 24 Letters, 5 Signers)", (70.5, 93.0)),
    ]:
        # Pareto frontier curve
        sorted_pts = sorted(pts, key=lambda x: x[1])
        frontier = []
        best_y = -1
        for name, p, acc, grp in sorted_pts:
            if acc > best_y:
                frontier.append((p, acc))
                best_y = acc
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, "--", color="#333333", linewidth=1.3, alpha=0.65, label="Pareto Frontier")

        seen_grp = set()
        for name, p, acc, grp in pts:
            col, mk, sz = styles[grp]
            lbl = grp if grp not in seen_grp else None
            seen_grp.add(grp)
            ax.scatter(p, acc, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4, label=lbl)
            dx = 6 if p < 40 else -6
            ha = "left" if p < 40 else "right"
            dy = 5
            if "Spatial" in name and "ASL" in title:
                dy = -12
            if "PAGF" in name:
                dy = -14
            if "ViT-B/32" in name and "Conv4" not in name:
                dy = -13
            if "Conv4+Swin-T (Score)" in name and "ASL" in title:
                dy = -12
            if "Conv4+ViT-B/16 (Score)" in name and "ASL" in title:
                dy = -13
            ax.annotate(
                f"{name}\n({acc:.2f}%)",
                (p, acc), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.2, fontweight="bold" if "Winner" in grp else "normal",
                ha=ha, color="#111111",
            )
        ax.set_xscale("log")
        ax.set_xlim(0.07, 160)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Parameters (Millions, Log Scale)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("60-Cell Mean Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(True, which="both", linestyle=":", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Cross-Language Accuracy vs. Parameter Pareto Frontier (ISL & ASL, 60-Cell Averages)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    for d in [FIG_DIR, DEST_FIG_DIR]:
        fig.savefig(d / "fig_cross_dataset_pareto_isl_asl.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved 300-DPI Pareto figure: {DEST_FIG_DIR / 'fig_cross_dataset_pareto_isl_asl.png'}", flush=True)


# =====================================================================
# PART 2: 6-FOLD SANITIZED ISL LOSO + 5-FOLD ASL LOSO ON FLAGSHIP MODELS
# =====================================================================
def build_isl_loso_fold(held_out_signer: str):
    """6-fold LOSO on Mendeley ISL with MD5 sanitization for User_5/User_6 doctor duplicates."""
    all_classes = sorted([p.name for p in ISL_ROOT.iterdir() if p.is_dir() and any(d.is_dir() for d in p.iterdir())])
    all_signers = ["User_1", "User_2", "User_3", "User_4", "User_5", "User_6"]
    tr_signers = [u for u in all_signers if u != held_out_signer]

    tr_s = exp_mod.load_split_samples(ISL_ROOT, all_classes, tr_signers)
    te_s = exp_mod.load_split_samples(ISL_ROOT, all_classes, [held_out_signer])

    # Strict MD5 sanitization: drop any training sample whose exact MD5 exists in test signer!
    te_md5 = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in te_s}
    tr_clean = [s for s in tr_s if hashlib.md5(Path(s[0]).read_bytes()).hexdigest() not in te_md5]
    dropped = len(tr_s) - len(tr_clean)

    cmap = {c: i for i, c in enumerate(all_classes)}
    return tr_clean, exp_mod.build_classmap(tr_clean, cmap), te_s, exp_mod.build_classmap(te_s, cmap), dropped


def build_asl_loso_fold(held_out_signer: str):
    """5-fold LOSO on ASL Dataset A (150 temporally strided frames/signer/class)."""
    all_classes = sorted([p.name for p in ASL_ROOT.iterdir() if p.is_dir()])
    all_signers = ["A", "B", "C", "D", "E"]
    tr_signers = [u for u in all_signers if u != held_out_signer]

    tr_s = asl_mod.load_asl_strided_samples(ASL_ROOT, all_classes, tr_signers, 150)
    te_s = asl_mod.load_asl_strided_samples(ASL_ROOT, all_classes, [held_out_signer], 150)
    cmap = {c: i for i, c in enumerate(all_classes)}
    return tr_s, exp_mod.build_classmap(tr_s, cmap), te_s, exp_mod.build_classmap(te_s, cmap), 0


def run_loso_benchmarks(device):
    print("\n=== PART 2: Running 6-Fold Sanitized ISL LOSO + 5-Fold ASL LOSO ===", flush=True)
    csv_path = OUT_DIR / OUT_LOSO_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_done(ds: str, fold_u: str, mname: str) -> bool:
        return any(r["Dataset"] == ds and r["Test_Signer"] == fold_u and r["Model"] == mname for r in rows)

    def save_loso():
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)
        if GIT_RES.exists():
            try:
                df.to_csv(GIT_RES / OUT_LOSO_CSV, index=False)
            except Exception:
                pass

    stores = {
        84:  exp_mod.FastImageStore(target_size=84),
        112: exp_mod.FastImageStore(target_size=112),
        224: exp_mod.FastImageStore(target_size=224),
    }

    flagship_models = [
        "Conv4",
        "Conv4+LiteFormer_ChannelGated",
        "Conv4+LiteFormer_SpatialGated_STAG",
        "ViT-B/16",
        "Conv4+ViTB16_Score",
    ]

    datasets = [
        ("Mendeley_ISL_6Fold_Sanitized", ["User_1", "User_2", "User_3", "User_4", "User_5", "User_6"], build_isl_loso_fold),
        ("ASL_Pugeault_5Fold",           ["A", "B", "C", "D", "E"],                                     build_asl_loso_fold),
    ]

    for ds_name, signers, fold_builder in datasets:
        print(f"\n--- {ds_name} ({len(signers)} Folds) ---", flush=True)
        for f_idx, held_u in enumerate(signers):
            tr_s, tr_cm, te_s, te_cm, dropped = fold_builder(held_u)
            if dropped > 0:
                print(f"  [Sanitized Fold {held_u}] Excluded {dropped} exact MD5 duplicate frames from training set!", flush=True)

            # Fixed paired episodes for this fold (100 episodes each for 3w-10s & 5w-10s)
            rng_3w = random.Random(7700 + f_idx * 41)
            eps_3w = [exp_mod.sample_episode_indices(te_cm, 3, 10, 15, rng_3w) for _ in range(100)]
            rng_5w = random.Random(7800 + f_idx * 41)
            eps_5w = [exp_mod.sample_episode_indices(te_cm, 5, 10, 15, rng_5w) for _ in range(100)]

            for mname in flagship_models:
                if is_done(ds_name, held_u, mname):
                    print(f"  [SKIP DONE] {ds_name:28s} | {held_u:6s} | {mname}", flush=True)
                    continue
                t0 = time.time()
                model, mode_info = asl_mod.build_and_train_model(mname, tr_s, tr_cm, stores, device, seed=42 + f_idx)
                acc3 = np.asarray(asl_mod.eval_model_episodes(model, mode_info, te_s, stores, eps_3w, 3, device), dtype=float)
                acc5 = np.asarray(asl_mod.eval_model_episodes(model, mode_info, te_s, stores, eps_5w, 5, device), dtype=float)

                rows.append({
                    "Dataset": ds_name,
                    "Test_Signer": held_u,
                    "Sanitized_Dropped": int(dropped),
                    "Model": mname,
                    "Acc_3w10s_Mean": round(float(acc3.mean()), 2),
                    "Acc_3w10s_Std": round(float(acc3.std(ddof=1)), 2),
                    "Acc_5w10s_Mean": round(float(acc5.mean()), 2),
                    "Acc_5w10s_Std": round(float(acc5.std(ddof=1)), 2),
                    "Episodes_Per_Setting": 100,
                })
                save_loso()
                print(
                    f"  [DONE] {held_u:6s} | {mname:34s} | 3w-10s={acc3.mean():5.2f}±{acc3.std(ddof=1):4.2f}% | "
                    f"5w-10s={acc5.mean():5.2f}±{acc5.std(ddof=1):4.2f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )
                del model; gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    df = pd.read_csv(csv_path)
    print("\n=== COMPLETE LOSO SUMMARY (MEAN ± FOLD-STD ACROSS ALL SIGNERS) ===", flush=True)
    for ds_name in df["Dataset"].unique():
        sub = df[df["Dataset"] == ds_name]
        grp = sub.groupby("Model").agg(
            Mean_3w10s=("Acc_3w10s_Mean", "mean"),
            FoldStd_3w10s=("Acc_3w10s_Mean", "std"),
            Mean_5w10s=("Acc_5w10s_Mean", "mean"),
            FoldStd_5w10s=("Acc_5w10s_Mean", "std"),
        ).round(2).sort_values("Mean_5w10s", ascending=False)
        print(f"\n[{ds_name}]")
        print(grp.to_string(), flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Q1 POLISH SUITE (HEATMAPS + PARETO + 6-FOLD ISL / 5-FOLD ASL LOSO) ON {device} ===", flush=True)
    generate_stag_heatmaps(device)
    generate_pareto_figure()
    run_loso_benchmarks(device)
    print(f"\nALL Q1 POLISH ITEMS COMPLETED in {(time.time()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
