r"""
Cross-Signer (Unseen Signer User_6) 10-Way Meta-Learning Benchmark (K in {1, 5, 10, 20}):
  - Identical multi-seed protocol to 2-, 3-, and 5-way Cross-Signer benchmarks:
    3 seeds {42, 100, 2024} x 35 episodes = 105 test episodes/cell, q_query = 15, k_train = 5.
  - Part A: All 4 CNN backbones (Conv4, ResNet-12, ResNet-18, ResNet-34) across
    ProtoNet (200 iters), First-Order MAML (150 iters), and ProtoMAML (150 iters).
  - Part B: ImageNet-pretrained ViT-B/16 (ProtoNet) and Dual-Backbone Weighted Score Fusion
    (ResNet-12 + ViT-B/16) on identical 10-way K in {1, 5, 10, 20} episodes, using exact
    activation checkpointing on ViT encoder blocks during training to stay strictly inside
    8 GB GPU VRAM (zero shared-RAM spillover, mathematically identical gradients).

Auto-resumes cleanly after every (Method, Backbone) group.
"""

import gc
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
OUT_CSV = "jei_cross_signer_10way_all_metalearners.csv"

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod


class CheckpointedBlock(nn.Module):
    """Wraps a torchvision ViT EncoderBlock with exact gradient checkpointing during training."""
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return cp.checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


def get_checkpointed_vit_backbone(pretrained: bool = True) -> nn.Module:
    m = exp_mod.get_vit_backbone(pretrained=pretrained)
    for idx in range(len(m.encoder.layers)):
        m.encoder.layers[idx] = CheckpointedBlock(m.encoder.layers[idx])
    return m


def save_csv(rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / OUT_CSV, index=False)
    if GIT_RES.exists():
        df.to_csv(GIT_RES / OUT_CSV, index=False)


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cross-Signer 10-Way Meta-Learning Suite on {device}...", flush=True)

    seeds = [42, 100, 2024]
    n_way = 10
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15
    eval_eps = 35

    csv_path = OUT_DIR / OUT_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(r["Method"], r["Backbone"]) for r in rows}

    (tr_s, tr_map), (va_s, va_map), (te_s, te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, "cross_signer", seed=42, n_test_classes=3
    )
    tr_cm = exp_mod.build_classmap(tr_s, tr_map)
    va_cm = exp_mod.build_classmap(va_s, va_map)
    te_cm = exp_mod.build_classmap(te_s, te_map)

    store84 = exp_mod.FastImageStore(target_size=84)

    # -----------------------------------------------------------------
    # PART A1: ProtoNet across all 4 CNN backbones (10-way, K={1,5,10,20})
    # -----------------------------------------------------------------
    print("\n=== PART A1: Cross-Signer 10-Way ProtoNet (4 CNN Backbones) ===", flush=True)
    for bb in ["conv4", "resnet12", "resnet18", "resnet34"]:
        if ("ProtoNet", bb) in done:
            print(f"  [SKIP DONE] ProtoNet  | {bb}", flush=True)
            continue
        t0 = time.time()
        pretrained = bb in ("resnet18", "resnet34")
        k_scores = {k: [] for k in k_list}
        for seed in seeds:
            exp_mod.set_seed(seed)
            enc = exp_mod.get_cnn_backbone(bb, pretrained=pretrained)
            model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=False)
            model = exp_mod.train_protonet_model(
                model, tr_s, tr_cm, store84, None, n_way, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            for k_eval in k_list:
                ep_rng = random.Random(3000 + seed + n_way * 19 + k_eval * 7)
                eps = [exp_mod.sample_episode_indices(te_cm, n_way, k_eval, q_query, ep_rng) for _ in range(eval_eps)]
                accs = exp_mod.eval_protonet_paired(model, te_s, store84, None, eps, n_way, device, dual=False)
                k_scores[k_eval].extend(accs)
            del model, enc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_eval in k_list:
            arr = np.asarray(k_scores[k_eval], dtype=float) * 100.0
            rows.append({
                "Protocol": "cross_signer",
                "Method": "ProtoNet",
                "Backbone": bb,
                "N": n_way,
                "K": k_eval,
                "Test_Mean": round(float(arr.mean()), 2),
                "Test_Std": round(float(arr.std(ddof=1)), 2),
                "Test_CI95": round(float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))), 2),
                "N_Episodes": len(arr),
            })
        save_csv(rows)
        done.add(("ProtoNet", bb))
        s_str = " | ".join(f"K={k}: {np.mean(k_scores[k])*100:.2f}±{np.std(k_scores[k], ddof=1)*100:.2f}" for k in k_list)
        print(f"  [ProtoNet ] {bb:8s} | {s_str} ({time.time()-t0:.0f}s)", flush=True)

    # -----------------------------------------------------------------
    # PART A2: FOMAML & ProtoMAML across all 4 CNN backbones (10-way)
    # -----------------------------------------------------------------
    for method, proto_init in [("MAML", False), ("ProtoMAML", True)]:
        print(f"\n=== PART A2: Cross-Signer 10-Way {method} (4 CNN Backbones) ===", flush=True)
        for bb in ["conv4", "resnet12", "resnet18", "resnet34"]:
            if (method, bb) in done:
                print(f"  [SKIP DONE] {method:9s} | {bb}", flush=True)
                continue
            t0 = time.time()
            pretrained = bb in ("resnet18", "resnet34")
            k_scores = {k: [] for k in k_list}
            for seed in seeds:
                exp_mod.set_seed(seed)
                enc, mclf, fenc, fclf, _ = exp_mod.train_fomaml_verified(
                    bb, pretrained, tr_s, tr_cm, va_s, va_cm, store84,
                    n_way, k_train, q_query, device,
                    meta_iters=150, inner_steps=5,
                    inner_lr_enc=0.01, inner_lr_clf=0.1, meta_lr=1e-3,
                    grad_clip=1.0, proto_init=proto_init, seed=seed, track_curve=False,
                )
                for k_eval in k_list:
                    accs = exp_mod.eval_fomaml_verified(
                        enc, mclf, fenc, fclf, te_s, te_cm, store84,
                        n_way, k_eval, q_query, device,
                        inner_steps=5, inner_lr_enc=0.01, inner_lr_clf=0.1,
                        grad_clip=1.0, proto_init=proto_init,
                        episodes=eval_eps, seed=4000 + seed + n_way * 19 + k_eval * 7,
                    )
                    k_scores[k_eval].extend(accs)
                del enc, mclf, fenc, fclf
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for k_eval in k_list:
                arr = np.asarray(k_scores[k_eval], dtype=float) * 100.0
                rows.append({
                    "Protocol": "cross_signer",
                    "Method": method,
                    "Backbone": bb,
                    "N": n_way,
                    "K": k_eval,
                    "Test_Mean": round(float(arr.mean()), 2),
                    "Test_Std": round(float(arr.std(ddof=1)), 2),
                    "Test_CI95": round(float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))), 2),
                    "N_Episodes": len(arr),
                })
            save_csv(rows)
            done.add((method, bb))
            s_str = " | ".join(f"K={k}: {np.mean(k_scores[k])*100:.2f}±{np.std(k_scores[k], ddof=1)*100:.2f}" for k in k_list)
            print(f"  [{method:9s}] {bb:8s} | {s_str} ({time.time()-t0:.0f}s)", flush=True)

    # -----------------------------------------------------------------
    # PART B: ViT-B/16 ProtoNet & Dual Weighted Score Fusion (10-way)
    # -----------------------------------------------------------------
    print("\n=== PART B: Cross-Signer 10-Way ViT-B/16 & Dual Weighted Score Fusion ===", flush=True)
    store224 = exp_mod.FastImageStore(target_size=224)

    for method, bb_label in [("ProtoNet", "vit_b_16"), ("DualScoreFusion", "resnet12+vit_b_16")]:
        if (method, bb_label) in done:
            print(f"  [SKIP DONE] {method} | {bb_label}", flush=True)
            continue
        t0 = time.time()
        k_scores = {k: [] for k in k_list}
        for seed in seeds:
            exp_mod.set_seed(seed)
            if method == "ProtoNet":
                enc = get_checkpointed_vit_backbone(True)
                model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=True)
            else:
                model = exp_mod.DualBackboneFusionProtoNet(
                    exp_mod.get_cnn_backbone("resnet12", False),
                    get_checkpointed_vit_backbone(True),
                    fusion_type="score",
                )
            model = exp_mod.train_protonet_model(
                model, tr_s, tr_cm, store84, store224, n_way, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=True, seed=seed,
            )
            for k_eval in k_list:
                ep_rng = random.Random(3000 + seed + n_way * 19 + k_eval * 7)
                eps = [exp_mod.sample_episode_indices(te_cm, n_way, k_eval, q_query, ep_rng) for _ in range(eval_eps)]
                accs = exp_mod.eval_protonet_paired(model, te_s, store84, store224, eps, n_way, device, dual=True)
                k_scores[k_eval].extend(accs)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_eval in k_list:
            arr = np.asarray(k_scores[k_eval], dtype=float) * 100.0
            rows.append({
                "Protocol": "cross_signer",
                "Method": method,
                "Backbone": bb_label,
                "N": n_way,
                "K": k_eval,
                "Test_Mean": round(float(arr.mean()), 2),
                "Test_Std": round(float(arr.std(ddof=1)), 2),
                "Test_CI95": round(float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))), 2),
                "N_Episodes": len(arr),
            })
        save_csv(rows)
        done.add((method, bb_label))
        s_str = " | ".join(f"K={k}: {np.mean(k_scores[k])*100:.2f}±{np.std(k_scores[k], ddof=1)*100:.2f}" for k in k_list)
        print(f"  [{method:15s}] {bb_label:17s} | {s_str} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nALL DONE in {(time.time() - t_start)/60:.2f} min! Saved -> {OUT_DIR / OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
