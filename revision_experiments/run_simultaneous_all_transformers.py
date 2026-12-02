r"""
Simultaneous Doubly-Disjoint Benchmark Across ALL Vision Transformer Backbones
==============================================================================
Evaluates all 7 remaining Vision Transformer backbones across EVERY N in {2, 3, 5}
and K in {1, 5, 10, 20} on Simultaneous Doubly-Disjoint shifts (Same-Signer U6,
Zero-Shortcut Cross-Enrollment U5->U6, and Cross-Enrollment U6->U5):
  1. isl_mobile_hybrid (0.51 M, 112x112, scratch)
  2. isl_liteformer    (1.32 M, 112x112, scratch)
  3. vit_tiny_scratch  (1.97 M, 224x224, scratch)
  4. vit_b_32          (87.46 M, 224x224, ImageNet-1K)
  5. swin_t            (27.52 M, 224x224, ImageNet-1K)
  6. swin_v2_t         (27.58 M, 224x224, ImageNet-1K)
  7. maxvit_t          (30.40 M, 224x224, ImageNet-1K)

(Conv4 and ViT-B/16 are already 100% completed on the exact same protocol in
 `complete_table1_table2_cnn_vit.csv`.)

Splits (strict zero signer overlap, zero class overlap, verified zero MD5 overlap):
  - 14/3/3 (N in {2, 3}): Train U1-U4 x 14 (8,400 imgs) | Test U5 & U6 x {afraid, bad, pain}
  - 12/3/5 (N = 5):       Train U1-U4 x 12 (7,200 imgs) | Test U5 & U6 x {afraid, bad, from, pain, warn}

Protocol:
  - 3 seeds {42, 100, 2024}, 200 meta-training iters (k_train=5, q_query=15), BF16 autocast,
    Adam (weight_decay=1e-4, grad_clip=2.0), exact gradient checkpointing on 224x224 Transformers.
  - 50 episodes/seed x 3 seeds = 150 episodes/cell across all 3 Simultaneous regimes.
  - Auto-resumes cleanly after every (Split, Backbone) group.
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
import torch.utils.checkpoint as cp

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
OUT_CSV = "simultaneous_all_transformers_nk.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod


class CheckpointedBlock(nn.Module):
    """Exact activation checkpointing wrapper (mathematically identical gradients, ~5x lower VRAM)."""
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return cp.checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


def apply_checkpointing(name: str, enc: nn.Module) -> nn.Module:
    """Applies exact block-level gradient checkpointing to 224x224 Transformer encoders."""
    if name in ("isl_mobile_hybrid", "isl_liteformer"):
        return enc
    if name == "vit_tiny_scratch":
        for i in range(len(enc.blocks)):
            enc.blocks[i] = CheckpointedBlock(enc.blocks[i])
        return enc
    if name in ("vit_b_32", "vit_b_16"):
        for i in range(len(enc.encoder.layers)):
            enc.encoder.layers[i] = CheckpointedBlock(enc.encoder.layers[i])
        return enc
    if name in ("swin_t", "swin_v2_t"):
        for i in range(len(enc.features)):
            mod = enc.features[i]
            if isinstance(mod, nn.Sequential):
                for j in range(len(mod)):
                    mod[j] = CheckpointedBlock(mod[j])
            elif i > 0:
                enc.features[i] = CheckpointedBlock(mod)
        return enc
    if name == "maxvit_t":
        for i in range(len(enc.blocks)):
            blk = enc.blocks[i]
            if hasattr(blk, "layers"):
                for j in range(len(blk.layers)):
                    blk.layers[j] = CheckpointedBlock(blk.layers[j])
            else:
                enc.blocks[i] = CheckpointedBlock(blk)
        return enc
    return enc


class ChunkedProtoNet(nn.Module):
    def __init__(self, encoder: nn.Module, tau_init: float = 10.0, chunk_size: int = 25):
        super().__init__()
        self.encoder = encoder
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        self.chunk_size = chunk_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) <= self.chunk_size:
            feat = self.encoder(x)
        else:
            feat = torch.cat(
                [self.encoder(x[i : i + self.chunk_size]) for i in range(0, x.size(0), self.chunk_size)],
                dim=0,
            )
        return F.normalize(feat.float(), p=2, dim=-1)

    def forward(self, sx: torch.Tensor, sy: torch.Tensor, qx: torch.Tensor, n_way: int) -> torch.Tensor:
        zs = self.encode(sx)
        zq = self.encode(qx)
        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        return self.tau * torch.matmul(zq, protos.T)


def build_simultaneous_splits(data_root: Path, n_test_classes: int):
    (u_tr, tr_map), (_, _), (u_te, te_map) = exp_mod.build_protocol_splits(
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


def train_transformer_protonet(
    model: ChunkedProtoNet,
    tr_s,
    tr_cm,
    store: exp_mod.FastImageStore,
    n_way: int,
    k_shot: int,
    q_query: int,
    device,
    lr_enc: float,
    meta_iters: int = 200,
    seed: int = 42,
):
    rng = random.Random(seed)
    model = model.to(device)
    use_amp = device.type == "cuda"
    opt = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": lr_enc},
            {"params": [model.tau], "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    model.train()
    for _ in range(1, meta_iters + 1):
        s_idx, s_y, q_idx, q_y = exp_mod.sample_episode_indices(tr_cm, n_way, k_shot, q_query, rng)
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            tr_s, store, None, s_idx, s_y, q_idx, q_y, device, dual=False, training=True
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(sx, sy, qx, n_way)
            loss = F.cross_entropy(logits, qy)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model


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


def eval_simultaneous_all_modes(model, store, te_u5, te_u5_cm, te_u6, te_u6_cm,
                                n_list, k_list, q_query, eval_eps, seed, device):
    out = {}
    comb_56 = list(te_u5) + list(te_u6)
    comb_65 = list(te_u6) + list(te_u5)
    off_56 = len(te_u5)
    off_65 = len(te_u6)

    for n_w in n_list:
        for k_s in k_list:
            rng_u6 = random.Random(6100 + seed * 31 + n_w * 17 + k_s * 7)
            eps_u6 = [exp_mod.sample_episode_indices(te_u6_cm, n_w, k_s, q_query, rng_u6) for _ in range(eval_eps)]
            out[("simultaneous_same_u6", n_w, k_s)] = eval_single_stream(model, te_u6, store, eps_u6, n_w, device)

            rng_56 = random.Random(6200 + seed * 31 + n_w * 17 + k_s * 7)
            eps_56 = sample_cross_episodes(te_u5_cm, te_u6_cm, n_w, k_s, q_query, eval_eps, rng_56, off_56)
            out[("simultaneous_cross_u5_to_u6", n_w, k_s)] = eval_single_stream(model, comb_56, store, eps_56, n_w, device)

            rng_65 = random.Random(6300 + seed * 31 + n_w * 17 + k_s * 7)
            eps_65 = sample_cross_episodes(te_u6_cm, te_u5_cm, n_w, k_s, q_query, eval_eps, rng_65, off_65)
            out[("simultaneous_cross_u6_to_u5", n_w, k_s)] = eval_single_stream(model, comb_65, store, eps_65, n_w, device)
    return out


def save_rows(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / OUT_CSV, index=False)
    if GIT_RES.exists():
        try:
            df.to_csv(GIT_RES / OUT_CSV, index=False)
        except Exception:
            pass


def main():
    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SIMULTANEOUS N x K BENCHMARK: ALL TRANSFORMER BACKBONES ON {device} ===", flush=True)

    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15
    eval_eps = 50

    models_order = [
        "isl_mobile_hybrid",
        "isl_liteformer",
        "vit_tiny_scratch",
        "vit_b_32",
        "swin_t",
        "swin_v2_t",
        "maxvit_t",
    ]

    csv_path = OUT_DIR / OUT_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_done(split_tag: str, bb: str) -> bool:
        return any(r["Split"] == split_tag and r["Backbone"] == bb for r in rows)

    (sim14_tr, _, sim14_tr_cm), (sim14_u5, _, sim14_u5_cm), (sim14_u6, _, sim14_u6_cm) = (
        build_simultaneous_splits(DATA_ROOT, n_test_classes=3)
    )
    (sim12_tr, _, sim12_tr_cm), (sim12_u5, _, sim12_u5_cm), (sim12_u6, _, sim12_u6_cm) = (
        build_simultaneous_splits(DATA_ROOT, n_test_classes=5)
    )
    print(
        f"Verified Doubly-Disjoint Simultaneous Splits (0 signer/class/MD5 overlap):\n"
        f"  14/3/3: Train={len(sim14_tr)} | Test U5={len(sim14_u5)}, U6={len(sim14_u6)} | Classes={sorted(set(s[1] for s in sim14_u6))}\n"
        f"  12/3/5: Train={len(sim12_tr)} | Test U5={len(sim12_u5)}, U6={len(sim12_u6)} | Classes={sorted(set(s[1] for s in sim12_u6))}",
        flush=True,
    )

    stores = {
        112: exp_mod.FastImageStore(target_size=112),
        224: exp_mod.FastImageStore(target_size=224),
    }

    split_jobs = [
        ("14/3/3", 3, [2, 3], sim14_tr, sim14_tr_cm, sim14_u5, sim14_u5_cm, sim14_u6, sim14_u6_cm),
        ("12/3/5", 5, [5],    sim12_tr, sim12_tr_cm, sim12_u5, sim12_u5_cm, sim12_u6, sim12_u6_cm),
    ]

    for bb in models_order:
        for split_tag, n_train, n_eval_list, tr_s, tr_cm, u5_s, u5_cm, u6_s, u6_cm in split_jobs:
            if is_done(split_tag, bb):
                print(f"  [SKIP DONE] {bb:18s} | {split_tag}", flush=True)
                continue

            t0 = time.time()
            agg = {}
            params_m = None
            res_used = None
            lr_used = None
            pre_used = None

            for seed in seeds:
                exp_mod.set_seed(seed)
                enc, res, lr_enc, is_pre = tr_mod.build_transformer_backbone(bb, pretrained=True)
                params_m = round(sum(p.numel() for p in enc.parameters()) / 1e6, 2)
                res_used = res
                lr_used = lr_enc
                pre_used = is_pre
                enc = apply_checkpointing(bb, enc)
                chunk = 64 if res == 112 else 25
                model = ChunkedProtoNet(enc, tau_init=10.0, chunk_size=chunk)

                model = train_transformer_protonet(
                    model, tr_s, tr_cm, stores[res], n_train, k_train, q_query, device,
                    lr_enc=lr_enc, meta_iters=200, seed=seed,
                )
                res_dict = eval_simultaneous_all_modes(
                    model, stores[res], u5_s, u5_cm, u6_s, u6_cm,
                    n_list=n_eval_list, k_list=k_list, q_query=q_query,
                    eval_eps=eval_eps, seed=seed, device=device,
                )
                for key, vals in res_dict.items():
                    agg.setdefault(key, []).extend(vals)

                del model, enc
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for (goal, n_w, k_s), vals in sorted(agg.items()):
                arr = np.asarray(vals, dtype=float)
                std = float(arr.std(ddof=1))
                ci95 = float(1.96 * std / np.sqrt(len(arr)))
                rows.append({
                    "Goal": goal,
                    "Split": split_tag,
                    "Backbone": bb,
                    "Params_M": params_m,
                    "Input_Res": f"{res_used}x{res_used}",
                    "Pretrained": pre_used,
                    "LR": lr_used,
                    "N": int(n_w),
                    "K": int(k_s),
                    "Test_Mean": round(float(arr.mean()), 2),
                    "Test_Std": round(std, 2),
                    "Test_CI95": round(ci95, 2),
                    "N_Episodes": int(len(arr)),
                })
            save_rows(rows)

            n_show = n_eval_list[-1]
            u6_txt = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_same_u6', n_show, k)]):.2f}%" for k in k_list])
            c56_txt = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6', n_show, k)]):.2f}%" for k in k_list])
            c65_txt = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u6_to_u5', n_show, k)]):.2f}%" for k in k_list])
            print(
                f"  [DONE] {bb:18s} | {split_tag} ({n_show}w) | "
                f"U6 [{u6_txt}] | U5->U6 [{c56_txt}] | U6->U5 [{c65_txt}] ({time.time()-t0:.1f}s)",
                flush=True,
            )

    print(f"\nALL TRANSFORMER SIMULTANEOUS EXPERIMENTS COMPLETED in {(time.time()-t_global)/60:.2f} min!", flush=True)
    print(f"Saved to: {OUT_DIR / OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
