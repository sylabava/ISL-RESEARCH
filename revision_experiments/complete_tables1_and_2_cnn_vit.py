r"""
Complete All Missing Entries in Table 1 (CNNs) and Table 2 (ViT-B/16)
=====================================================================
Fills every remaining cell across N in {2, 3, 5} x K in {1, 5, 10, 20} for all three
recognition goals (Unseen Signer, Unseen Class, and Simultaneous Doubly-Disjoint:
Same-Signer U6 + Cross-Signer Enrollment U5->U6 & U6->U5). Fusion (Table 3) is deferred.

Blocks (auto-resuming cleanly after every model group):
  - BLOCK 1 (Zero Retraining): Reloads archived 3-seed fp16 checkpoints
      `simultaneous_s{42,100,2024}_{ResNet-12,ViT-B16}_Only_fp16.pt`
      and evaluates ALL N in {2, 3} x K in {1, 5, 10, 20} (150 eps/cell) across
      Same-Signer U6, Cross-Enroll U5->U6, and Cross-Enroll U6->U5.
  - BLOCK 2 (CNN Backbones @ 84x84, ProtoNet, 3 seeds):
      * 2A: Unseen-Class 5-Way (12/3/5 split): Conv4, ResNet-12, ResNet-18, ResNet-34
            (K in {1, 5, 10, 20}, 105 eps/cell matching Table 6 protocol).
      * 2B: Simultaneous 2-Way & 3-Way (14/3/3 doubly-disjoint): Conv4, ResNet-18, ResNet-34
            (Same-Signer U6 + Cross-Enroll U5->U6 & U6->U5, K in {1, 5, 10, 20}, 150 eps/cell).
      * 2C: Simultaneous 5-Way (12/3/5 doubly-disjoint): Conv4, ResNet-12, ResNet-18, ResNet-34
            (Same-Signer U6 + Cross-Enroll U5->U6 & U6->U5, K in {1, 5, 10, 20}, 150 eps/cell).
  - BLOCK 3 (ViT-B/16 @ 224x224, ProtoNet + Exact CheckpointedBlock, 3 seeds):
      * 3A: Unseen Signer (cross_signer, U6) 2-Way & 3-Way (K in {1, 5, 10, 20}, 150 eps/cell).
      * 3B: Unseen Class 2-Way (14/3/3 split, K in {1, 5, 10, 20}, 150 eps/cell).
      * 3C: Unseen Class 5-Way (12/3/5 split, K in {1, 5, 10, 20}, 150 eps/cell).
      * 3D: Simultaneous 5-Way (12/3/5 doubly-disjoint, Same-Signer U6 + Cross-Enroll U5<->U6,
            K in {1, 5, 10, 20}, 150 eps/cell).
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
import torch.utils.checkpoint as cp

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
CKPT_DIR = OUT_DIR / "checkpoints"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
OUT_CSV = "complete_table1_table2_cnn_vit.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod


class CheckpointedBlock(nn.Module):
    """Exact gradient checkpointing wrapper for torchvision ViT EncoderBlock (zero accuracy loss)."""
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


def unwrap_checkpointed_vit(m: nn.Module) -> None:
    if hasattr(m, "encoder") and hasattr(m.encoder, "encoder") and hasattr(m.encoder.encoder, "layers"):
        layers = m.encoder.encoder.layers
        for idx in range(len(layers)):
            if isinstance(layers[idx], CheckpointedBlock):
                layers[idx] = layers[idx].block


def save_rows(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / OUT_CSV, index=False)
    if GIT_RES.exists():
        try:
            df.to_csv(GIT_RES / OUT_CSV, index=False)
        except Exception:
            pass


def build_simultaneous_splits(data_root: Path, n_test_classes: int):
    """Doubly-disjoint Train(U1-U4 x tr_c) | Test U5(te_c) & U6(te_c) with strict MD5 verification."""
    (u_tr, tr_map), (u_va, va_map), (u_te, te_map) = exp_mod.build_protocol_splits(
        data_root, "unseen_class", seed=42, n_test_classes=n_test_classes
    )
    train_signers = {"User_1", "User_2", "User_3", "User_4"}
    tr_s = [s for s in u_tr if s[2] in train_signers]
    te_u5 = [s for s in u_te if s[2] == "User_5"]
    te_u6 = [s for s in u_te if s[2] == "User_6"]

    assert set(tr_map.keys()).isdisjoint(set(te_map.keys()))
    tr_md5 = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in tr_s}
    u5_md5 = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in te_u5}
    u6_md5 = {hashlib.md5(Path(s[0]).read_bytes()).hexdigest() for s in te_u6}
    assert tr_md5.isdisjoint(u6_md5), "MD5 overlap Train vs U6!"
    assert tr_md5.isdisjoint(u5_md5), "MD5 overlap Train vs U5!"
    assert u5_md5.isdisjoint(u6_md5), "MD5 overlap U5 vs U6!"

    return (
        (tr_s, tr_map, exp_mod.build_classmap(tr_s, tr_map)),
        (te_u5, te_map, exp_mod.build_classmap(te_u5, te_map)),
        (te_u6, te_map, exp_mod.build_classmap(te_u6, te_map)),
    )


def sample_cross_episodes(sup_cm, qry_cm, n_way, k_shot, q_query, episodes, rng, sup_offset):
    cls_list = sorted(sup_cm.keys())
    ep_list = []
    for _ in range(episodes):
        chosen = rng.sample(cls_list, n_way)
        s_idx, s_y, q_idx, q_y = [], [], [], []
        for loc, c in enumerate(chosen):
            s_pick = rng.sample(sup_cm[c], k_shot)
            q_pick = [sup_offset + idx for idx in rng.sample(qry_cm[c], q_query)]
            s_idx.extend(s_pick)
            s_y.extend([loc] * k_shot)
            q_idx.extend(q_pick)
            q_y.extend([loc] * q_query)
        ep_list.append((s_idx, s_y, q_idx, q_y))
    return ep_list


@torch.no_grad()
def eval_single_stream(model, samples, store, episodes, n_way: int, device):
    model.eval()
    use_amp = device.type == "cuda"
    accs = []
    for s_idx, s_y, q_idx, q_y in episodes:
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            samples, store, None, s_idx, s_y, q_idx, q_y, device, dual=False, training=False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(sx, sy, qx, n_way)
        accs.append(float((logits.argmax(dim=-1) == qy).float().mean().item() * 100.0))
    return accs


def append_summary_row(rows, block, goal, split_tag, backbone, n_way, k_shot, accs_pct, source_tag):
    arr = np.asarray(accs_pct, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    rows.append({
        "Block": block,
        "Goal": goal,
        "Split": split_tag,
        "Backbone": backbone,
        "N": int(n_way),
        "K": int(k_shot),
        "Test_Mean": round(float(arr.mean()), 2),
        "Test_Std": round(std, 2),
        "Test_CI95": round(ci95, 2),
        "N_Episodes": int(len(arr)),
        "Source": source_tag,
    })


def eval_simultaneous_all_modes(model, store, te_u5, te_u5_cm, te_u6, te_u6_cm,
                                n_list, k_list, q_query, eval_eps, seed, device):
    """Evaluates Same-Signer U6, Cross-Enroll U5->U6, and Cross-Enroll U6->U5 across (N, K)."""
    out = {}
    comb_56 = list(te_u5) + list(te_u6)
    comb_65 = list(te_u6) + list(te_u5)
    off_56 = len(te_u5)
    off_65 = len(te_u6)

    for n_w in n_list:
        for k_s in k_list:
            # Same-signer U6
            rng_u6 = random.Random(6100 + seed * 31 + n_w * 17 + k_s * 7)
            eps_u6 = [exp_mod.sample_episode_indices(te_u6_cm, n_w, k_s, q_query, rng_u6) for _ in range(eval_eps)]
            out[("simultaneous_same_u6", n_w, k_s)] = eval_single_stream(model, te_u6, store, eps_u6, n_w, device)

            # Cross-enroll U5 -> U6
            rng_56 = random.Random(6200 + seed * 31 + n_w * 17 + k_s * 7)
            eps_56 = sample_cross_episodes(te_u5_cm, te_u6_cm, n_w, k_s, q_query, eval_eps, rng_56, off_56)
            out[("simultaneous_cross_u5_to_u6", n_w, k_s)] = eval_single_stream(model, comb_56, store, eps_56, n_w, device)

            # Cross-enroll U6 -> U5
            rng_65 = random.Random(6300 + seed * 31 + n_w * 17 + k_s * 7)
            eps_65 = sample_cross_episodes(te_u6_cm, te_u5_cm, n_w, k_s, q_query, eval_eps, rng_65, off_65)
            out[("simultaneous_cross_u6_to_u5", n_w, k_s)] = eval_single_stream(model, comb_65, store, eps_65, n_w, device)
    return out


def main():
    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== COMPLETING TABLE 1 (CNN) & TABLE 2 (ViT-B/16) ON {device} ===", flush=True)

    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15

    csv_path = OUT_DIR / OUT_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_group_done(block: str, backbone: str) -> bool:
        return any(r["Block"] == block and r["Backbone"] == backbone for r in rows)

    store84 = exp_mod.FastImageStore(target_size=84)
    store224 = exp_mod.FastImageStore(target_size=224)

    # Pre-verify simultaneous 14/3/3 and 12/3/5 doubly-disjoint splits
    (sim14_tr, sim14_tr_map, sim14_tr_cm), (sim14_u5, _, sim14_u5_cm), (sim14_u6, _, sim14_u6_cm) = (
        build_simultaneous_splits(DATA_ROOT, n_test_classes=3)
    )
    (sim12_tr, sim12_tr_map, sim12_tr_cm), (sim12_u5, _, sim12_u5_cm), (sim12_u6, _, sim12_u6_cm) = (
        build_simultaneous_splits(DATA_ROOT, n_test_classes=5)
    )
    print(
        f"Verified Doubly-Disjoint Simultaneous Splits (0 signer/class/MD5 overlap):\n"
        f"  14/3/3: Train={len(sim14_tr)} | Test U5={len(sim14_u5)}, U6={len(sim14_u6)} | Classes={sorted(set(s[1] for s in sim14_u6))}\n"
        f"  12/3/5: Train={len(sim12_tr)} | Test U5={len(sim12_u5)}, U6={len(sim12_u6)} | Classes={sorted(set(s[1] for s in sim12_u6))}",
        flush=True,
    )

    # =========================================================================
    # BLOCK 1: RELOAD ARCHIVED 3-SEED SIMULTANEOUS 14/3/3 CHECKPOINTS (ZERO RETRAIN)
    # =========================================================================
    print("\n=== BLOCK 1: Archived Simultaneous 14/3/3 Checkpoints (ResNet-12 & ViT-B/16) ===", flush=True)
    ckpt_specs = [
        ("resnet12", "ResNet-12_Only", store84, lambda: exp_mod.UnifiedProtoNet(exp_mod.get_cnn_backbone("resnet12", False), use_vit_input=False)),
        ("vit_b_16", "ViT-B16_Only", store224, lambda: exp_mod.UnifiedProtoNet(exp_mod.get_vit_backbone(False), use_vit_input=True)),
    ]
    for bb_tag, ckpt_tag, st, builder in ckpt_specs:
        if is_group_done("B1_sim14_ckpt", bb_tag):
            print(f"  [SKIP DONE] B1_sim14_ckpt | {bb_tag}", flush=True)
            continue
        t0 = time.time()
        agg = {}
        for seed in seeds:
            ckpt_path = CKPT_DIR / f"simultaneous_s{seed}_{ckpt_tag}_fp16.pt"
            assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
            model = builder().to(device)
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            res = eval_simultaneous_all_modes(
                model, st, sim14_u5, sim14_u5_cm, sim14_u6, sim14_u6_cm,
                n_list=[2, 3], k_list=k_list, q_query=q_query, eval_eps=50, seed=seed, device=device,
            )
            for key, vals in res.items():
                agg.setdefault(key, []).extend(vals)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (goal, n_w, k_s), vals in sorted(agg.items()):
            append_summary_row(rows, "B1_sim14_ckpt", goal, "14/3/3", bb_tag, n_w, k_s, vals, "archived_ckpt")
        save_rows(rows)
        u6_3w = [f"K={k}:{np.mean(agg[('simultaneous_same_u6',3,k)]):.2f}%" for k in k_list]
        c56_3w = [f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6',3,k)]):.2f}%" for k in k_list]
        print(f"  [DONE] B1_sim14_ckpt | {bb_tag:8s} | 3w-U6 [{', '.join(u6_3w)}] | 3w-U5->U6 [{', '.join(c56_3w)}] ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 2A: CNNs — UNSEEN CLASS 5-WAY (12/3/5 split, all 6 signers)
    # =========================================================================
    print("\n=== BLOCK 2A: CNNs Unseen-Class 5-Way (12/3/5 split) ===", flush=True)
    (uc5_tr, uc5_tr_map), (_, _), (uc5_te, uc5_te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, "unseen_class", seed=42, n_test_classes=5
    )
    uc5_tr_cm = exp_mod.build_classmap(uc5_tr, uc5_tr_map)
    uc5_te_cm = exp_mod.build_classmap(uc5_te, uc5_te_map)

    for bb in ["conv4", "resnet12", "resnet18", "resnet34"]:
        if is_group_done("B2A_uc5_cnn", bb):
            print(f"  [SKIP DONE] B2A_uc5_cnn | {bb}", flush=True)
            continue
        t0 = time.time()
        pretrained = bb in ("resnet18", "resnet34")
        k_scores = {k: [] for k in k_list}
        for seed in seeds:
            exp_mod.set_seed(seed)
            enc = exp_mod.get_cnn_backbone(bb, pretrained=pretrained)
            model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=False)
            model = exp_mod.train_protonet_model(
                model, uc5_tr, uc5_tr_cm, store84, None, 5, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            for k_s in k_list:
                rng = random.Random(4100 + seed * 17 + k_s * 7)
                eps = [exp_mod.sample_episode_indices(uc5_te_cm, 5, k_s, q_query, rng) for _ in range(35)]
                accs = eval_single_stream(model, uc5_te, store84, eps, 5, device)
                k_scores[k_s].extend(accs)
            del model, enc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_s in k_list:
            append_summary_row(rows, "B2A_uc5_cnn", "unseen_class", "12/3/5", bb, 5, k_s, k_scores[k_s], "fresh_train")
        save_rows(rows)
        s_txt = ", ".join([f"K={k}:{np.mean(k_scores[k]):.2f}%" for k in k_list])
        print(f"  [DONE] B2A_uc5_cnn | {bb:8s} | 5w [{s_txt}] ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 2B: CNNs — SIMULTANEOUS 2-WAY & 3-WAY (14/3/3 doubly-disjoint)
    # =========================================================================
    print("\n=== BLOCK 2B: CNNs Simultaneous 2-Way & 3-Way (14/3/3) ===", flush=True)
    for bb in ["conv4", "resnet18", "resnet34"]:
        if is_group_done("B2B_sim14_cnn", bb):
            print(f"  [SKIP DONE] B2B_sim14_cnn | {bb}", flush=True)
            continue
        t0 = time.time()
        pretrained = bb in ("resnet18", "resnet34")
        agg = {}
        for seed in seeds:
            exp_mod.set_seed(seed)
            enc = exp_mod.get_cnn_backbone(bb, pretrained=pretrained)
            model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=False)
            model = exp_mod.train_protonet_model(
                model, sim14_tr, sim14_tr_cm, store84, None, 3, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            res = eval_simultaneous_all_modes(
                model, store84, sim14_u5, sim14_u5_cm, sim14_u6, sim14_u6_cm,
                n_list=[2, 3], k_list=k_list, q_query=q_query, eval_eps=50, seed=seed, device=device,
            )
            for key, vals in res.items():
                agg.setdefault(key, []).extend(vals)
            del model, enc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (goal, n_w, k_s), vals in sorted(agg.items()):
            append_summary_row(rows, "B2B_sim14_cnn", goal, "14/3/3", bb, n_w, k_s, vals, "fresh_train")
        save_rows(rows)
        u6_3w = [f"K={k}:{np.mean(agg[('simultaneous_same_u6',3,k)]):.2f}%" for k in k_list]
        c56_3w = [f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6',3,k)]):.2f}%" for k in k_list]
        print(f"  [DONE] B2B_sim14_cnn | {bb:8s} | 3w-U6 [{', '.join(u6_3w)}] | 3w-U5->U6 [{', '.join(c56_3w)}] ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 2C: CNNs — SIMULTANEOUS 5-WAY (12/3/5 doubly-disjoint)
    # =========================================================================
    print("\n=== BLOCK 2C: CNNs Simultaneous 5-Way (12/3/5) ===", flush=True)
    for bb in ["conv4", "resnet12", "resnet18", "resnet34"]:
        if is_group_done("B2C_sim12_cnn", bb):
            print(f"  [SKIP DONE] B2C_sim12_cnn | {bb}", flush=True)
            continue
        t0 = time.time()
        pretrained = bb in ("resnet18", "resnet34")
        agg = {}
        for seed in seeds:
            exp_mod.set_seed(seed)
            enc = exp_mod.get_cnn_backbone(bb, pretrained=pretrained)
            model = exp_mod.UnifiedProtoNet(enc, tau_init=10.0, use_vit_input=False)
            model = exp_mod.train_protonet_model(
                model, sim12_tr, sim12_tr_cm, store84, None, 5, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            res = eval_simultaneous_all_modes(
                model, store84, sim12_u5, sim12_u5_cm, sim12_u6, sim12_u6_cm,
                n_list=[5], k_list=k_list, q_query=q_query, eval_eps=50, seed=seed, device=device,
            )
            for key, vals in res.items():
                agg.setdefault(key, []).extend(vals)
            del model, enc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (goal, n_w, k_s), vals in sorted(agg.items()):
            append_summary_row(rows, "B2C_sim12_cnn", goal, "12/3/5", bb, n_w, k_s, vals, "fresh_train")
        save_rows(rows)
        u6_5w = [f"K={k}:{np.mean(agg[('simultaneous_same_u6',5,k)]):.2f}%" for k in k_list]
        c56_5w = [f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6',5,k)]):.2f}%" for k in k_list]
        print(f"  [DONE] B2C_sim12_cnn | {bb:8s} | 5w-U6 [{', '.join(u6_5w)}] | 5w-U5->U6 [{', '.join(c56_5w)}] ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 3A: ViT-B/16 — UNSEEN SIGNER (cross_signer U6) 2-WAY & 3-WAY
    # =========================================================================
    print("\n=== BLOCK 3A: ViT-B/16 Unseen Signer (Cross-Signer U6) 2-Way & 3-Way ===", flush=True)
    if not is_group_done("B3A_cs23_vit", "vit_b_16"):
        t0 = time.time()
        (cs_tr, cs_tr_map), (_, _), (cs_te, cs_te_map) = exp_mod.build_protocol_splits(
            DATA_ROOT, "cross_signer", seed=42, n_test_classes=3
        )
        cs_tr_cm = exp_mod.build_classmap(cs_tr, cs_tr_map)
        cs_te_cm = exp_mod.build_classmap(cs_te, cs_te_map)

        agg = {}
        for seed in seeds:
            exp_mod.set_seed(seed)
            vit = get_checkpointed_vit_backbone(pretrained=True)
            model = exp_mod.UnifiedProtoNet(vit, tau_init=10.0, use_vit_input=True)
            model = exp_mod.train_protonet_model(
                model, cs_tr, cs_tr_cm, store224, None, 3, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            unwrap_checkpointed_vit(model)
            for n_w in [2, 3]:
                for k_s in k_list:
                    rng = random.Random(7100 + seed * 31 + n_w * 17 + k_s * 7)
                    eps = [exp_mod.sample_episode_indices(cs_te_cm, n_w, k_s, q_query, rng) for _ in range(50)]
                    accs = eval_single_stream(model, cs_te, store224, eps, n_w, device)
                    agg.setdefault((n_w, k_s), []).extend(accs)
            del model, vit
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (n_w, k_s), vals in sorted(agg.items()):
            append_summary_row(rows, "B3A_cs23_vit", "cross_signer", "20cls_U6", "vit_b_16", n_w, k_s, vals, "fresh_train")
        save_rows(rows)
        s2 = ", ".join([f"K={k}:{np.mean(agg[(2,k)]):.2f}%" for k in k_list])
        s3 = ", ".join([f"K={k}:{np.mean(agg[(3,k)]):.2f}%" for k in k_list])
        print(f"  [DONE] B3A_cs23_vit | 2w [{s2}] | 3w [{s3}] ({time.time()-t0:.1f}s)", flush=True)
    else:
        print("  [SKIP DONE] B3A_cs23_vit | vit_b_16", flush=True)

    # =========================================================================
    # BLOCK 3B: ViT-B/16 — UNSEEN CLASS 2-WAY (14/3/3 split)
    # =========================================================================
    print("\n=== BLOCK 3B: ViT-B/16 Unseen Class 2-Way (14/3/3) ===", flush=True)
    if not is_group_done("B3B_uc2_vit", "vit_b_16"):
        t0 = time.time()
        (uc3_tr, uc3_tr_map), (_, _), (uc3_te, uc3_te_map) = exp_mod.build_protocol_splits(
            DATA_ROOT, "unseen_class", seed=42, n_test_classes=3
        )
        uc3_tr_cm = exp_mod.build_classmap(uc3_tr, uc3_tr_map)
        uc3_te_cm = exp_mod.build_classmap(uc3_te, uc3_te_map)

        agg = {k: [] for k in k_list}
        for seed in seeds:
            exp_mod.set_seed(seed)
            vit = get_checkpointed_vit_backbone(pretrained=True)
            model = exp_mod.UnifiedProtoNet(vit, tau_init=10.0, use_vit_input=True)
            model = exp_mod.train_protonet_model(
                model, uc3_tr, uc3_tr_cm, store224, None, 2, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            unwrap_checkpointed_vit(model)
            for k_s in k_list:
                rng = random.Random(7200 + seed * 31 + k_s * 7)
                eps = [exp_mod.sample_episode_indices(uc3_te_cm, 2, k_s, q_query, rng) for _ in range(50)]
                accs = eval_single_stream(model, uc3_te, store224, eps, 2, device)
                agg[k_s].extend(accs)
            del model, vit
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_s in k_list:
            append_summary_row(rows, "B3B_uc2_vit", "unseen_class", "14/3/3", "vit_b_16", 2, k_s, agg[k_s], "fresh_train")
        save_rows(rows)
        s2 = ", ".join([f"K={k}:{np.mean(agg[k]):.2f}%" for k in k_list])
        print(f"  [DONE] B3B_uc2_vit | 2w [{s2}] ({time.time()-t0:.1f}s)", flush=True)
    else:
        print("  [SKIP DONE] B3B_uc2_vit | vit_b_16", flush=True)

    # =========================================================================
    # BLOCK 3C: ViT-B/16 — UNSEEN CLASS 5-WAY (12/3/5 split)
    # =========================================================================
    print("\n=== BLOCK 3C: ViT-B/16 Unseen Class 5-Way (12/3/5) ===", flush=True)
    if not is_group_done("B3C_uc5_vit", "vit_b_16"):
        t0 = time.time()
        agg = {k: [] for k in k_list}
        for seed in seeds:
            exp_mod.set_seed(seed)
            vit = get_checkpointed_vit_backbone(pretrained=True)
            model = exp_mod.UnifiedProtoNet(vit, tau_init=10.0, use_vit_input=True)
            model = exp_mod.train_protonet_model(
                model, uc5_tr, uc5_tr_cm, store224, None, 5, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            unwrap_checkpointed_vit(model)
            for k_s in k_list:
                rng = random.Random(7300 + seed * 31 + k_s * 7)
                eps = [exp_mod.sample_episode_indices(uc5_te_cm, 5, k_s, q_query, rng) for _ in range(50)]
                accs = eval_single_stream(model, uc5_te, store224, eps, 5, device)
                agg[k_s].extend(accs)
            del model, vit
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k_s in k_list:
            append_summary_row(rows, "B3C_uc5_vit", "unseen_class", "12/3/5", "vit_b_16", 5, k_s, agg[k_s], "fresh_train")
        save_rows(rows)
        s5 = ", ".join([f"K={k}:{np.mean(agg[k]):.2f}%" for k in k_list])
        print(f"  [DONE] B3C_uc5_vit | 5w [{s5}] ({time.time()-t0:.1f}s)", flush=True)
    else:
        print("  [SKIP DONE] B3C_uc5_vit | vit_b_16", flush=True)

    # =========================================================================
    # BLOCK 3D: ViT-B/16 — SIMULTANEOUS 5-WAY (12/3/5 doubly-disjoint)
    # =========================================================================
    print("\n=== BLOCK 3D: ViT-B/16 Simultaneous 5-Way (12/3/5) ===", flush=True)
    if not is_group_done("B3D_sim12_vit", "vit_b_16"):
        t0 = time.time()
        agg = {}
        for seed in seeds:
            exp_mod.set_seed(seed)
            vit = get_checkpointed_vit_backbone(pretrained=True)
            model = exp_mod.UnifiedProtoNet(vit, tau_init=10.0, use_vit_input=True)
            model = exp_mod.train_protonet_model(
                model, sim12_tr, sim12_tr_cm, store224, None, 5, k_train, q_query, device,
                meta_iters=200, lr_cnn=1e-3, lr_vit=1e-5, dual=False, seed=seed,
            )
            unwrap_checkpointed_vit(model)
            # Save fp16 checkpoint for archival reproducibility
            ckpt_out = CKPT_DIR / f"simultaneous_5way_s{seed}_ViT-B16_Only_fp16.pt"
            torch.save({k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_out)

            res = eval_simultaneous_all_modes(
                model, store224, sim12_u5, sim12_u5_cm, sim12_u6, sim12_u6_cm,
                n_list=[5], k_list=k_list, q_query=q_query, eval_eps=50, seed=seed, device=device,
            )
            for key, vals in res.items():
                agg.setdefault(key, []).extend(vals)
            del model, vit
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for (goal, n_w, k_s), vals in sorted(agg.items()):
            append_summary_row(rows, "B3D_sim12_vit", goal, "12/3/5", "vit_b_16", n_w, k_s, vals, "fresh_train")
        save_rows(rows)
        u6_5w = [f"K={k}:{np.mean(agg[('simultaneous_same_u6',5,k)]):.2f}%" for k in k_list]
        c56_5w = [f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6',5,k)]):.2f}%" for k in k_list]
        c65_5w = [f"K={k}:{np.mean(agg[('simultaneous_cross_u6_to_u5',5,k)]):.2f}%" for k in k_list]
        print(
            f"  [DONE] B3D_sim12_vit | 5w-U6 [{', '.join(u6_5w)}] | "
            f"5w-U5->U6 [{', '.join(c56_5w)}] | 5w-U6->U5 [{', '.join(c65_5w)}] ({time.time()-t0:.1f}s)",
            flush=True,
        )
    else:
        print("  [SKIP DONE] B3D_sim12_vit | vit_b_16", flush=True)

    print(f"\nALL TABLE 1 & TABLE 2 MISSING ENTRIES COMPLETED in {(time.time()-t_global)/60:.2f} min!", flush=True)
    print(f"Saved to: {OUT_DIR / OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
