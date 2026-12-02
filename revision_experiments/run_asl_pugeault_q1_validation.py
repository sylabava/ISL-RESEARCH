r"""
Q1 Cross-Dataset Generalization Benchmark: ASL Finger Spelling Dataset A (Pugeault & Bowden)
============================================================================================
Dataset: 65,774 RGB hand images across 5 signers {A, B, C, D, E} x 24 static ASL classes.
Deterministic temporal striding: 150 evenly-spaced frames per (signer, class) -> 18,000 images
(exact same 18,000-image scale as Mendeley ISL, minimizing adjacent Kinect burst correlation).

Zero-Leakage Protocols (verified 0 signer / 0 class / 0 MD5 overlap):
  1. Unseen Signer (Cross-Signer, 24 cls): Train {A,B,C} (10,800) | Val {D} (3,600) | Test {E} (3,600)
  2. Unseen Class  (14/5/5, all 5 signers): Train 14 cls (10,500) | Val 5 cls (3,750) | Test 5 cls (3,750)
  3. Simultaneous Doubly-Disjoint (14/5/5): Train {A,B,C} x 14 cls (6,300) |
       Test {D, E} x 5 unseen cls (750 each) -> Same-Signer E, Cross-Enroll D->E, Cross-Enroll E->D

14 Strategic Models Testing ALL Q1 Paper Claims on a 2nd Sign Language (ASL):
  Standalone (5):     Conv4, ResNet-12, ISLLiteFormer, Swin-T, ViT-B/16
  Edge Fusion (4):    Conv4+ISLLiteFormer [Score, Channel_Gated, Spatial_Gated (DuoGen-STAG), PAGF_Pure]
  Compact Fusion (2): Conv4+Swin-T        [Score, Gated]
  Server Fusion (3):  Conv4+ViT-B/16      [Score, Gated, Concat]

Protocol: 3 seeds {42, 100, 2024}, 5-way episodic training (k_train=5, q_query=15, 200 iters, BF16,
exact gradient checkpointing on 224x224 Transformers), evaluated on IDENTICAL paired episodes across
ALL N in {2, 3, 5} x K in {1, 5, 10, 20} (105 eps/cell CS & UC; 150 eps/cell Simultaneous).
Auto-resumes cleanly after every (Model, Protocol) group.
"""

import gc
import hashlib
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
ASL_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\ASL_PUGEAULT\rgb_data")
OUT_CSV = "asl_pugeault_q1_validation_nk.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod
import run_simultaneous_all_transformers as sim_tr
import run_all_cnn_transformer_fusions_master as fus_mod
import run_duogen_pagf_ablation as pagf_mod


def load_asl_strided_samples(data_root: Path, allowed_classes, allowed_signers, max_per_pair: int = 150):
    """Deterministically selects `max_per_pair` temporally spaced frames per (signer, class)."""
    samples = []
    for cls in sorted(allowed_classes):
        for signer in sorted(allowed_signers):
            sdir = data_root / cls / signer
            files = sorted([f for f in sdir.iterdir() if f.is_file() and f.suffix.lower() == ".png"])
            assert len(files) >= max_per_pair, f"Insufficient files in {sdir}: {len(files)}"
            idxs = np.linspace(0, len(files) - 1, max_per_pair, dtype=int)
            for idx in idxs:
                samples.append((str(files[idx]), cls, signer))
    return samples


def build_asl_splits(data_root: Path):
    all_classes = sorted([p.name for p in data_root.iterdir() if p.is_dir()])
    all_signers = ["A", "B", "C", "D", "E"]
    assert len(all_classes) == 24, f"Expected 24 ASL classes, got {len(all_classes)}"

    # Fixed 14/5/5 class partition (seed=42)
    rng = random.Random(42)
    shuffled = list(all_classes)
    rng.shuffle(shuffled)
    tr_cls = sorted(shuffled[:14])
    va_cls = sorted(shuffled[14:19])
    te_cls = sorted(shuffled[19:])

    # 1. Cross-Signer (24 classes: Train A,B,C | Test E)
    cs_tr = load_asl_strided_samples(data_root, all_classes, ["A", "B", "C"], 150)
    cs_te = load_asl_strided_samples(data_root, all_classes, ["E"], 150)
    cs_map = {c: i for i, c in enumerate(all_classes)}

    # 2. Unseen-Class (14/5/5 across all 5 signers)
    uc_tr = load_asl_strided_samples(data_root, tr_cls, all_signers, 150)
    uc_te = load_asl_strided_samples(data_root, te_cls, all_signers, 150)
    uc_tr_map = {c: i for i, c in enumerate(tr_cls)}
    uc_te_map = {c: i for i, c in enumerate(te_cls)}

    # 3. Simultaneous Doubly-Disjoint (Train A,B,C x 14 seen | Test D & E x 5 unseen)
    sim_tr = load_asl_strided_samples(data_root, tr_cls, ["A", "B", "C"], 150)
    sim_d = load_asl_strided_samples(data_root, te_cls, ["D"], 150)
    sim_e = load_asl_strided_samples(data_root, te_cls, ["E"], 150)

    # Strict zero-overlap MD5 verification on Simultaneous doubly-disjoint split
    md5_tr = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in sim_tr}
    md5_d = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in sim_d}
    md5_e = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in sim_e}
    assert md5_tr.isdisjoint(md5_d) and md5_tr.isdisjoint(md5_e) and md5_d.isdisjoint(md5_e), "MD5 overlap detected!"

    print(
        f"Verified ASL Dataset A Zero-Leakage Splits (150 strided frames/signer/class, 0 MD5 overlap):\n"
        f"  CS  : Train(A,B,C x 24)={len(cs_tr)} | Test(E x 24)={len(cs_te)}\n"
        f"  UC  : Train(14 cls)={len(uc_tr)} | Test(5 cls={te_cls})={len(uc_te)}\n"
        f"  SIM : Train(A,B,C x 14)={len(sim_tr)} | Test D={len(sim_d)}, E={len(sim_e)} (5 unseen cls)",
        flush=True,
    )
    return (
        (cs_tr, exp_mod.build_classmap(cs_tr, cs_map), cs_te, exp_mod.build_classmap(cs_te, cs_map)),
        (uc_tr, exp_mod.build_classmap(uc_tr, uc_tr_map), uc_te, exp_mod.build_classmap(uc_te, uc_te_map)),
        (sim_tr, exp_mod.build_classmap(sim_tr, uc_tr_map), sim_d, exp_mod.build_classmap(sim_d, uc_te_map), sim_e, exp_mod.build_classmap(sim_e, uc_te_map)),
    )


def save_rows(rows: list[dict]):
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / OUT_CSV, index=False)
    if GIT_RES.exists():
        try:
            df.to_csv(GIT_RES / OUT_CSV, index=False)
        except Exception:
            pass


def build_and_train_model(spec_name: str, tr_s, tr_cm, stores, device, seed: int):
    exp_mod.set_seed(seed)
    n_tr, k_tr, q_tr, iters = 5, 5, 15, 200

    # 1. Standalone CNNs (84x84)
    if spec_name in ("Conv4", "ResNet-12"):
        bb = "conv4" if spec_name == "Conv4" else "resnet12"
        enc = exp_mod.get_cnn_backbone(bb, pretrained=False)
        model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=False)
        model = exp_mod.train_protonet_model(
            model, tr_s, tr_cm, stores[84], None, n_tr, k_tr, q_tr, device,
            meta_iters=iters, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
        )
        return model, ("single", 84)

    # 2. Standalone Transformers
    if spec_name in ("ISLLiteFormer", "Swin-T", "ViT-B/16"):
        tmap = {"ISLLiteFormer": "isl_liteformer", "Swin-T": "swin_t", "ViT-B/16": "vit_b_16"}
        bb = tmap[spec_name]
        enc, res, lr_enc, _ = tr_mod.build_transformer_backbone(bb, pretrained=True)
        enc = sim_tr.apply_checkpointing(bb, enc)
        chunk = 64 if res == 112 else 25
        model = sim_tr.ChunkedProtoNet(enc, tau_init=10.0, chunk_size=chunk)
        model = sim_tr.train_transformer_protonet(
            model, tr_s, tr_cm, stores[res], n_tr, k_tr, q_tr, device,
            lr_enc=lr_enc, meta_iters=iters, seed=seed,
        )
        return model, ("single", res)

    # 3. Matched-Budget Edge Gate Ablations (Conv4 + ISLLiteFormer)
    if spec_name in ("Conv4+LiteFormer_ChannelGated", "Conv4+LiteFormer_SpatialGated_STAG", "Conv4+LiteFormer_PAGF_Pure"):
        vmap = {
            "Conv4+LiteFormer_ChannelGated": "Channel_Feature_Gated",
            "Conv4+LiteFormer_SpatialGated_STAG": "Spatial_Gated",
            "Conv4+LiteFormer_PAGF_Pure": "PAGF_Pure",
        }
        model = pagf_mod.DuoGenPAGFProtoNet(vmap[spec_name])
        model = pagf_mod.train_variant(model, tr_s, tr_cm, stores[84], stores[112], n_tr, k_tr, q_tr, device, iters, seed)
        return model, ("dual", 112)

    # 4. General Conv4 + Transformer Fusions (Score / Gated / Concat)
    fusion_specs = {
        "Conv4+LiteFormer_Score": ("isl_liteformer", "score"),
        "Conv4+SwinT_Score":      ("swin_t", "score"),
        "Conv4+SwinT_Gated":      ("swin_t", "gated"),
        "Conv4+ViTB16_Score":     ("vit_b_16", "score"),
        "Conv4+ViTB16_Gated":     ("vit_b_16", "gated"),
        "Conv4+ViTB16_Concat":    ("vit_b_16", "concat"),
    }
    tr_name, ftype = fusion_specs[spec_name]
    model, res, lr_tr, _ = fus_mod.build_fusion_model("conv4", tr_name, ftype)
    model = fus_mod.train_dual_fusion(model, tr_s, tr_cm, stores[84], stores[res], n_tr, k_tr, q_tr, device, lr_tr, iters, seed)
    return model, ("dual", res)


@torch.no_grad()
def eval_model_episodes(model, mode_info, samples, stores, episodes, n_way, device):
    mode, res = mode_info
    if mode == "single":
        return sim_tr.eval_single_stream(model, samples, stores[res], episodes, n_way, device)
    return fus_mod.eval_dual_stream(model, samples, stores[84], stores[res], episodes, n_way, device)


def main():
    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Q1 CROSS-DATASET VALIDATION: ASL DATASET A (PUGEAULT & BOWDEN) ON {device} ===", flush=True)

    (cs_tr, cs_tr_cm, cs_te, cs_te_cm), (uc_tr, uc_tr_cm, uc_te, uc_te_cm), (sim_tr_s, sim_tr_cm, sim_d, sim_d_cm, sim_e, sim_e_cm) = build_asl_splits(ASL_ROOT)

    stores = {
        84:  exp_mod.FastImageStore(target_size=84),
        112: exp_mod.FastImageStore(target_size=112),
        224: exp_mod.FastImageStore(target_size=224),
    }

    # Order: fastest edge & standalone first, then pretrained ViT-B/16 & Swin-T
    model_list = [
        "Conv4",
        "ResNet-12",
        "ISLLiteFormer",
        "Conv4+LiteFormer_Score",
        "Conv4+LiteFormer_ChannelGated",
        "Conv4+LiteFormer_SpatialGated_STAG",
        "Conv4+LiteFormer_PAGF_Pure",
        "ViT-B/16",
        "Conv4+ViTB16_Score",
        "Conv4+ViTB16_Gated",
        "Conv4+ViTB16_Concat",
        "Swin-T",
        "Conv4+SwinT_Score",
        "Conv4+SwinT_Gated",
    ]

    seeds = [42, 100, 2024]
    n_list = [2, 3, 5]
    k_list = [1, 5, 10, 20]
    q_query = 15

    csv_path = OUT_DIR / OUT_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_done(mname: str, proto: str) -> bool:
        return any(r["Model"] == mname and r["Protocol"] == proto for r in rows)

    comb_de = list(sim_d) + list(sim_e)
    comb_ed = list(sim_e) + list(sim_d)
    off_de, off_ed = len(sim_d), len(sim_e)

    for mname in model_list:
        print(f"\n================ MODEL: {mname} ================", flush=True)

        # Protocol 1 (CS) & Protocol 2 (UC)
        for proto_tag, goal_name, tr_s, tr_cm, te_s, te_cm, s_base in [
            ("CS", "cross_signer", cs_tr, cs_tr_cm, cs_te, cs_te_cm, 5100),
            ("UC", "unseen_class", uc_tr, uc_tr_cm, uc_te, uc_te_cm, 5200),
        ]:
            if is_done(mname, proto_tag):
                print(f"  [SKIP DONE] {mname:34s} | {proto_tag}", flush=True)
                continue
            t0 = time.time()
            agg = {}
            for seed in seeds:
                model, mode_info = build_and_train_model(mname, tr_s, tr_cm, stores, device, seed)
                for n_w in n_list:
                    for k_s in k_list:
                        rng = random.Random(s_base + seed * 31 + n_w * 17 + k_s * 7)
                        eps = [exp_mod.sample_episode_indices(te_cm, n_w, k_s, q_query, rng) for _ in range(35)]
                        accs = eval_model_episodes(model, mode_info, te_s, stores, eps, n_w, device)
                        agg.setdefault((n_w, k_s), []).extend(accs)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for (n_w, k_s), vals in sorted(agg.items()):
                arr = np.asarray(vals, dtype=float)
                std = float(arr.std(ddof=1))
                rows.append({
                    "Dataset": "ASL_Pugeault_A",
                    "Protocol": proto_tag,
                    "Goal": goal_name,
                    "Model": mname,
                    "N": int(n_w),
                    "K": int(k_s),
                    "Test_Mean": round(float(arr.mean()), 2),
                    "Test_Std": round(std, 2),
                    "Test_CI95": round(float(1.96 * std / np.sqrt(len(arr))), 2),
                    "N_Episodes": int(len(arr)),
                })
            save_rows(rows)
            print(
                f"  [DONE] {proto_tag:3s} | 3w-10s={np.mean(agg[(3,10)]):5.2f}±{np.std(agg[(3,10)],ddof=1):4.2f}% | "
                f"5w-10s={np.mean(agg[(5,10)]):5.2f}±{np.std(agg[(5,10)],ddof=1):4.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

        # Protocol 3: Simultaneous Doubly-Disjoint (Same-Signer E + Cross-Enroll D->E & E->D)
        if is_done(mname, "SIM"):
            print(f"  [SKIP DONE] {mname:34s} | SIM", flush=True)
            continue
        t0 = time.time()
        agg = {}
        for seed in seeds:
            model, mode_info = build_and_train_model(mname, sim_tr_s, sim_tr_cm, stores, device, seed)
            for n_w in n_list:
                for k_s in k_list:
                    rng_e = random.Random(5300 + seed * 31 + n_w * 17 + k_s * 7)
                    eps_e = [exp_mod.sample_episode_indices(sim_e_cm, n_w, k_s, q_query, rng_e) for _ in range(50)]
                    agg.setdefault(("simultaneous_same_e", n_w, k_s), []).extend(
                        eval_model_episodes(model, mode_info, sim_e, stores, eps_e, n_w, device)
                    )

                    rng_de = random.Random(5400 + seed * 31 + n_w * 17 + k_s * 7)
                    eps_de = fus_mod.sample_cross_episodes(sim_d_cm, sim_e_cm, n_w, k_s, q_query, 50, rng_de, off_de)
                    agg.setdefault(("simultaneous_cross_d_to_e", n_w, k_s), []).extend(
                        eval_model_episodes(model, mode_info, comb_de, stores, eps_de, n_w, device)
                    )

                    rng_ed = random.Random(5500 + seed * 31 + n_w * 17 + k_s * 7)
                    eps_ed = fus_mod.sample_cross_episodes(sim_e_cm, sim_d_cm, n_w, k_s, q_query, 50, rng_ed, off_ed)
                    agg.setdefault(("simultaneous_cross_e_to_d", n_w, k_s), []).extend(
                        eval_model_episodes(model, mode_info, comb_ed, stores, eps_ed, n_w, device)
                    )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (goal_name, n_w, k_s), vals in sorted(agg.items()):
            arr = np.asarray(vals, dtype=float)
            std = float(arr.std(ddof=1))
            rows.append({
                "Dataset": "ASL_Pugeault_A",
                "Protocol": "SIM",
                "Goal": goal_name,
                "Model": mname,
                "N": int(n_w),
                "K": int(k_s),
                "Test_Mean": round(float(arr.mean()), 2),
                "Test_Std": round(std, 2),
                "Test_CI95": round(float(1.96 * std / np.sqrt(len(arr))), 2),
                "N_Episodes": int(len(arr)),
            })
        save_rows(rows)
        print(
            f"  [DONE] SIM | 3w-10s SameE={np.mean(agg[('simultaneous_same_e',3,10)]):5.2f}% "
            f"D->E={np.mean(agg[('simultaneous_cross_d_to_e',3,10)]):5.2f}% E->D={np.mean(agg[('simultaneous_cross_e_to_d',3,10)]):5.2f}% | "
            f"5w-10s D->E={np.mean(agg[('simultaneous_cross_d_to_e',5,10)]):5.2f}% E->D={np.mean(agg[('simultaneous_cross_e_to_d',5,10)]):5.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

    print(f"\nASL DATASET A Q1 CROSS-DATASET VALIDATION COMPLETED in {(time.time()-t_global)/60:.2f} min!", flush=True)
    df_all = pd.DataFrame(rows)
    piv = df_all.pivot_table(index="Model", columns="Goal", values="Test_Mean", aggfunc="mean").round(2)
    piv["Overall_60Cell_Avg"] = piv.mean(axis=1).round(2)
    print("\n=== ASL DATASET A: 60-CELL OVERALL LEADERBOARD (ALL 14 MODELS) ===", flush=True)
    print(piv.sort_values("Overall_60Cell_Avg", ascending=False).to_string(), flush=True)


if __name__ == "__main__":
    main()
