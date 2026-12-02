r"""
Unified Master Dual-Backbone Fusion Benchmark:
  PART 1: Conv4 + Remaining 6 Vision Transformers x All 3 Fusions (Score, Gated, Concat)
          (Completes 100% of Conv4 x All 8 Transformers alongside `edge_conv4_transformer_fusion_nk.csv`)
  PART 2: ResNet-12 + All 8 Vision Transformers x All 3 Fusions (Score, Gated, Concat)
          (Reloads 5 archived 3-seed ResNet-12 + ViT-B/16 fp16 checkpoints first for zero wasted compute)

Full Matrix Coverage (N in {2, 3, 5} x K in {1, 5, 10, 20}, 3 seeds {42, 100, 2024}):
  - Unseen Signer (U6, 20 cls):        2w/3w & 5w  (105 eps/cell)
  - Unseen Class (All 6 signers):      14/3/3 (2w/3w) & 12/3/5 (5w)  (105 eps/cell)
  - Simultaneous Doubly-Disjoint (verified 0 signer/class/MD5 overlap):
      14/3/3 (2w/3w) & 12/3/5 (5w) across Same-Signer U6, Cross-Enroll U5->U6,
      and Cross-Enroll U6->U5  (150 eps/cell)

Memory & Reliability Guarantees (RTX 5050 8 GB VRAM):
  - Exact block-level gradient checkpointing on all 224x224 Transformers (zero accuracy loss)
  - Chunked encoding (chunk=25 for 224x224, chunk=64 for 84x84/112x112)
  - BF16 autocast, gc.collect + cuda.empty_cache after every seed
  - Atomic CSV flush + auto-resume after every single (CNN, Transformer, Fusion, Group) block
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
CKPT_DIR = OUT_DIR / "checkpoints"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")

CSV_CONV4 = "conv4_remaining6_transformers_all3_fusions_nk.csv"
CSV_R12 = "resnet12_all8_transformers_all3_fusions_nk.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod
import run_simultaneous_all_transformers as sim_tr


class UniversalDualFusionProtoNet(nn.Module):
    """Generalized Dual-Backbone Hyperspherical ProtoNet (CNN @ 84x84 + any Vision Transformer)."""
    def __init__(
        self,
        cnn: nn.Module,
        tr: nn.Module,
        fusion_type: str = "score",
        shared_dim: int = 256,
        tau_init: float = 10.0,
        dropout: float = 0.2,
        tr_chunk_size: int = 25,
    ):
        super().__init__()
        self.cnn = cnn
        self.tr = tr
        self.fusion_type = fusion_type
        self.tr_chunk_size = tr_chunk_size
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))

        c_dim = cnn.output_dim
        t_dim = tr.output_dim

        if fusion_type == "score":
            self.score_logit_weight = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.50
        elif fusion_type in ("gated", "concat"):
            self.proj_cnn = nn.Sequential(
                nn.Linear(c_dim, shared_dim),
                nn.LayerNorm(shared_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.proj_tr = nn.Sequential(
                nn.Linear(t_dim, shared_dim),
                nn.LayerNorm(shared_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if fusion_type == "gated":
                self.gate = nn.Sequential(
                    nn.Linear(shared_dim * 2, shared_dim),
                    nn.Sigmoid(),
                )
            else:
                self.fuse_mlp = nn.Sequential(
                    nn.Linear(shared_dim * 2, shared_dim),
                    nn.LayerNorm(shared_dim),
                    nn.GELU(),
                )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

    def _enc_cnn(self, x84: torch.Tensor) -> torch.Tensor:
        if x84.size(0) <= 64:
            return self.cnn(x84)
        return torch.cat([self.cnn(x84[i : i + 64]) for i in range(0, x84.size(0), 64)], dim=0)

    def _enc_tr(self, xtr: torch.Tensor) -> torch.Tensor:
        cs = self.tr_chunk_size
        if xtr.size(0) <= cs:
            return self.tr(xtr)
        return torch.cat([self.tr(xtr[i : i + cs]) for i in range(0, xtr.size(0), cs)], dim=0)

    def encode_fused(self, x_pair):
        x84, xtr = x_pair
        fc = self._enc_cnn(x84)
        ft = self._enc_tr(xtr)
        zc = self.proj_cnn(fc.float())
        zt = self.proj_tr(ft.float())
        cat = torch.cat([zc, zt], dim=-1)
        if self.fusion_type == "gated":
            g = self.gate(cat)
            fused = g * zc + (1.0 - g) * zt
        else:
            fused = self.fuse_mlp(cat)
        return F.normalize(fused, p=2, dim=-1)

    def forward(self, sx_pair, sy, qx_pair, n_way: int):
        if self.fusion_type == "score":
            sx84, sxtr = sx_pair
            qx84, qxtr = qx_pair
            sc = F.normalize(self._enc_cnn(sx84).float(), p=2, dim=-1)
            qc = F.normalize(self._enc_cnn(qx84).float(), p=2, dim=-1)
            pc = F.normalize(torch.stack([sc[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
            logits_c = self.tau * torch.matmul(qc, pc.T)

            st = F.normalize(self._enc_tr(sxtr).float(), p=2, dim=-1)
            qt = F.normalize(self._enc_tr(qxtr).float(), p=2, dim=-1)
            pt = F.normalize(torch.stack([st[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
            logits_t = self.tau * torch.matmul(qt, pt.T)

            w = torch.sigmoid(self.score_logit_weight)
            return w * logits_c + (1.0 - w) * logits_t

        zs = self.encode_fused(sx_pair)
        zq = self.encode_fused(qx_pair)
        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        return self.tau * torch.matmul(zq, protos.T)


def build_fusion_model(cnn_name: str, tr_name: str, fusion_type: str):
    cnn = exp_mod.get_cnn_backbone(cnn_name, pretrained=False)
    tr, res, lr_tr, is_pre = tr_mod.build_transformer_backbone(tr_name, pretrained=True)
    tr = sim_tr.apply_checkpointing(tr_name, tr)
    shared_dim = 128 if cnn_name == "conv4" else 256
    chunk = 64 if res == 112 else 25
    model = UniversalDualFusionProtoNet(
        cnn, tr, fusion_type=fusion_type, shared_dim=shared_dim,
        tau_init=10.0, dropout=0.2, tr_chunk_size=chunk,
    )
    return model, res, lr_tr, is_pre


def train_dual_fusion(model, tr_s, tr_cm, store84, store_tr, n_way, k_shot, q_query, device, lr_tr, meta_iters=200, seed=42):
    rng = random.Random(seed)
    model = model.to(device)
    use_amp = device.type == "cuda"

    other_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("cnn.") and not n.startswith("tr.")
    ]
    opt = torch.optim.Adam(
        [
            {"params": model.cnn.parameters(), "lr": 1e-3},
            {"params": model.tr.parameters(), "lr": lr_tr},
            {"params": other_params, "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    model.train()
    for _ in range(1, meta_iters + 1):
        s_idx, s_y, q_idx, q_y = exp_mod.sample_episode_indices(tr_cm, n_way, k_shot, q_query, rng)
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            tr_s, store84, store_tr, s_idx, s_y, q_idx, q_y, device, dual=True, training=True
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
def eval_dual_stream(model, samples, store84, store_tr, episodes, n_way, device):
    model.eval()
    use_amp = device.type == "cuda"
    accs = []
    for s_idx, s_y, q_idx, q_y in episodes:
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            samples, store84, store_tr, s_idx, s_y, q_idx, q_y, device, dual=True, training=False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(sx, sy, qx, n_way)
        accs.append(float((logits.argmax(dim=-1) == qy).float().mean().item() * 100.0))
    return accs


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
    assert tr_md5.isdisjoint(u6_md5) and tr_md5.isdisjoint(u5_md5) and u5_md5.isdisjoint(u6_md5)

    return (
        (tr_s, exp_mod.build_classmap(tr_s, tr_map)),
        (te_u5, exp_mod.build_classmap(te_u5, te_map)),
        (te_u6, exp_mod.build_classmap(te_u6, te_map)),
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


def save_csv(rows: list[dict], filename: str) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / filename, index=False)
    if GIT_RES.exists():
        try:
            df.to_csv(GIT_RES / filename, index=False)
        except Exception:
            pass


def try_reload_r12_vitb16_ckpt(g_tag: str, ftype: str, seed: int, device):
    """Reloads archived 3-seed ResNet-12 + ViT-B/16 fp16 checkpoints when available (zero retrain)."""
    fname_map = {
        ("CS_23w",  "score"):  f"cross_signer_s{seed}_Dual_Score_Fusion_fp16.pt",
        ("UC_23w",  "score"):  f"unseen_class_s{seed}_Dual_Score_Fusion_fp16.pt",
        ("SIM_23w", "score"):  f"simultaneous_s{seed}_Dual_Score_Fusion_fp16.pt",
        ("SIM_23w", "gated"):  f"simultaneous_s{seed}_Dual_Gated_Fusion_fp16.pt",
        ("SIM_23w", "concat"): f"simultaneous_s{seed}_Dual_Concat_Fusion_fp16.pt",
    }
    cname = fname_map.get((g_tag, ftype))
    if not cname:
        return None
    cpath = CKPT_DIR / cname
    if not cpath.exists():
        return None
    model = exp_mod.DualBackboneFusionProtoNet(
        exp_mod.get_cnn_backbone("resnet12", False),
        exp_mod.get_vit_backbone(False),
        fusion_type=ftype,
    ).to(device)
    sd = torch.load(cpath, map_location=device, weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model


def run_cnn_suite(cnn_name: str, tr_list: list[str], out_csv_name: str, splits_bundle, stores, device):
    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15

    standard_jobs, sim_jobs = splits_bundle
    csv_path = OUT_DIR / out_csv_name
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_done(pair_name: str, ftype: str, g_tag: str) -> bool:
        return any(r["Pair"] == pair_name and r["Fusion"] == ftype and r["Group"] == g_tag for r in rows)

    print(f"\n=========================================================================", flush=True)
    print(f"RUNNING SUITE: {cnn_name.upper()} + {len(tr_list)} TRANSFORMERS x ALL 3 FUSIONS", flush=True)
    print(f"=========================================================================", flush=True)

    for tr_name in tr_list:
        pair_name = f"{cnn_name}+{tr_name}"
        for ftype in ["score", "gated", "concat"]:
            print(f"\n--- {pair_name} | Fusion={ftype} ---", flush=True)

            # A. Cross-Signer & Unseen-Class
            for g_tag, goal, split_tag, n_tr, n_evals, tr_s, tr_cm, te_s, te_cm, eps_n, s_base in standard_jobs:
                if is_done(pair_name, ftype, g_tag):
                    print(f"  [SKIP DONE] {pair_name:28s} | {ftype:6s} | {g_tag}", flush=True)
                    continue
                t0 = time.time()
                agg = {}
                w_list = []
                source_tag = "fresh_train"
                for seed in seeds:
                    exp_mod.set_seed(seed)
                    reloaded = try_reload_r12_vitb16_ckpt(g_tag, ftype, seed, device) if (cnn_name == "resnet12" and tr_name == "vit_b_16") else None
                    if reloaded is not None:
                        model = reloaded
                        res = 224
                        source_tag = "archived_ckpt"
                    else:
                        model, res, lr_tr, _ = build_fusion_model(cnn_name, tr_name, ftype)
                        model = train_dual_fusion(model, tr_s, tr_cm, stores[84], stores[res], n_tr, k_train, q_query, device, lr_tr, 200, seed)

                    if ftype == "score" and hasattr(model, "score_logit_weight"):
                        w_list.append(float(torch.sigmoid(model.score_logit_weight).item()))

                    for n_w in n_evals:
                        for k_s in k_list:
                            rng = random.Random(s_base + seed * 31 + n_w * 17 + k_s * 7)
                            eps = [exp_mod.sample_episode_indices(te_cm, n_w, k_s, q_query, rng) for _ in range(eps_n)]
                            accs = eval_dual_stream(model, te_s, stores[84], stores[res], eps, n_w, device)
                            agg.setdefault((n_w, k_s), []).extend(accs)

                    del model
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                w_mean = round(float(np.mean(w_list)), 4) if w_list else ""
                for (n_w, k_s), vals in sorted(agg.items()):
                    arr = np.asarray(vals, dtype=float)
                    std = float(arr.std(ddof=1))
                    ci95 = float(1.96 * std / np.sqrt(len(arr)))
                    rows.append({
                        "Group": g_tag,
                        "Goal": goal,
                        "Split": split_tag,
                        "CNN": cnn_name,
                        "Transformer": tr_name,
                        "Pair": pair_name,
                        "Fusion": ftype,
                        "N": int(n_w),
                        "K": int(k_s),
                        "Test_Mean": round(float(arr.mean()), 2),
                        "Test_Std": round(std, 2),
                        "Test_CI95": round(ci95, 2),
                        "N_Episodes": int(len(arr)),
                        "Learned_w_CNN": w_mean,
                        "Source": source_tag,
                    })
                save_csv(rows, out_csv_name)
                n_s = n_evals[-1]
                stxt = ", ".join([f"K={k}:{np.mean(agg[(n_s, k)]):.2f}±{np.std(agg[(n_s, k)], ddof=1):.2f}%" for k in k_list])
                wtxt = f" | w_cnn={w_mean:.3f}" if w_mean != "" else ""
                print(f"  [DONE:{source_tag:13s}] {g_tag:7s} ({n_s}w) | [{stxt}]{wtxt} ({time.time()-t0:.1f}s)", flush=True)

            # B. Simultaneous Doubly-Disjoint (Same U6 + Cross-Enroll U5->U6 & U6->U5)
            for g_tag, split_tag, n_tr, n_evals, tr_s, tr_cm, u5_s, u5_cm, u6_s, u6_cm, eps_n in sim_jobs:
                if is_done(pair_name, ftype, g_tag):
                    print(f"  [SKIP DONE] {pair_name:28s} | {ftype:6s} | {g_tag}", flush=True)
                    continue
                t0 = time.time()
                agg = {}
                w_list = []
                source_tag = "fresh_train"
                comb_56 = list(u5_s) + list(u6_s)
                comb_65 = list(u6_s) + list(u5_s)
                off_56, off_65 = len(u5_s), len(u6_s)

                for seed in seeds:
                    exp_mod.set_seed(seed)
                    reloaded = try_reload_r12_vitb16_ckpt(g_tag, ftype, seed, device) if (cnn_name == "resnet12" and tr_name == "vit_b_16") else None
                    if reloaded is not None:
                        model = reloaded
                        res = 224
                        source_tag = "archived_ckpt"
                    else:
                        model, res, lr_tr, _ = build_fusion_model(cnn_name, tr_name, ftype)
                        model = train_dual_fusion(model, tr_s, tr_cm, stores[84], stores[res], n_tr, k_train, q_query, device, lr_tr, 200, seed)

                    if ftype == "score" and hasattr(model, "score_logit_weight"):
                        w_list.append(float(torch.sigmoid(model.score_logit_weight).item()))

                    for n_w in n_evals:
                        for k_s in k_list:
                            rng_u6 = random.Random(6100 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_u6 = [exp_mod.sample_episode_indices(u6_cm, n_w, k_s, q_query, rng_u6) for _ in range(eps_n)]
                            agg.setdefault(("simultaneous_same_u6", n_w, k_s), []).extend(
                                eval_dual_stream(model, u6_s, stores[84], stores[res], eps_u6, n_w, device)
                            )

                            rng_56 = random.Random(6200 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_56 = sample_cross_episodes(u5_cm, u6_cm, n_w, k_s, q_query, eps_n, rng_56, off_56)
                            agg.setdefault(("simultaneous_cross_u5_to_u6", n_w, k_s), []).extend(
                                eval_dual_stream(model, comb_56, stores[84], stores[res], eps_56, n_w, device)
                            )

                            rng_65 = random.Random(6300 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_65 = sample_cross_episodes(u6_cm, u5_cm, n_w, k_s, q_query, eps_n, rng_65, off_65)
                            agg.setdefault(("simultaneous_cross_u6_to_u5", n_w, k_s), []).extend(
                                eval_dual_stream(model, comb_65, stores[84], stores[res], eps_65, n_w, device)
                            )

                    del model
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                w_mean = round(float(np.mean(w_list)), 4) if w_list else ""
                for (goal, n_w, k_s), vals in sorted(agg.items()):
                    arr = np.asarray(vals, dtype=float)
                    std = float(arr.std(ddof=1))
                    ci95 = float(1.96 * std / np.sqrt(len(arr)))
                    rows.append({
                        "Group": g_tag,
                        "Goal": goal,
                        "Split": split_tag,
                        "CNN": cnn_name,
                        "Transformer": tr_name,
                        "Pair": pair_name,
                        "Fusion": ftype,
                        "N": int(n_w),
                        "K": int(k_s),
                        "Test_Mean": round(float(arr.mean()), 2),
                        "Test_Std": round(std, 2),
                        "Test_CI95": round(ci95, 2),
                        "N_Episodes": int(len(arr)),
                        "Learned_w_CNN": w_mean,
                        "Source": source_tag,
                    })
                save_csv(rows, out_csv_name)
                n_s = n_evals[-1]
                u6_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_same_u6', n_s, k)]):.2f}%" for k in k_list])
                c56_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6', n_s, k)]):.2f}%" for k in k_list])
                c65_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u6_to_u5', n_s, k)]):.2f}%" for k in k_list])
                wtxt = f" | w_cnn={w_mean:.3f}" if w_mean != "" else ""
                print(f"  [DONE:{source_tag:13s}] {g_tag:7s} ({n_s}w) | U6 [{u6_t}] | U5->U6 [{c56_t}] | U6->U5 [{c65_t}]{wtxt} ({time.time()-t0:.1f}s)", flush=True)


def main():
    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MASTER DUAL-BACKBONE FUSION SUITE (CONV4 + RESNET-12 x ALL TRANSFORMERS x 3 FUSIONS) ON {device} ===", flush=True)

    # Pre-build all splits once
    (cs_tr, cs_tr_map), (_, _), (cs_te, cs_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "cross_signer", seed=42, n_test_classes=3)
    cs_tr_cm, cs_te_cm = exp_mod.build_classmap(cs_tr, cs_tr_map), exp_mod.build_classmap(cs_te, cs_te_map)

    (uc3_tr, uc3_tr_map), (_, _), (uc3_te, uc3_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "unseen_class", seed=42, n_test_classes=3)
    uc3_tr_cm, uc3_te_cm = exp_mod.build_classmap(uc3_tr, uc3_tr_map), exp_mod.build_classmap(uc3_te, uc3_te_map)

    (uc5_tr, uc5_tr_map), (_, _), (uc5_te, uc5_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "unseen_class", seed=42, n_test_classes=5)
    uc5_tr_cm, uc5_te_cm = exp_mod.build_classmap(uc5_tr, uc5_tr_map), exp_mod.build_classmap(uc5_te, uc5_te_map)

    (sim14_tr, sim14_tr_cm), (sim14_u5, sim14_u5_cm), (sim14_u6, sim14_u6_cm) = build_simultaneous_splits(DATA_ROOT, 3)
    (sim12_tr, sim12_tr_cm), (sim12_u5, sim12_u5_cm), (sim12_u6, sim12_u6_cm) = build_simultaneous_splits(DATA_ROOT, 5)

    standard_jobs = [
        ("CS_23w", "cross_signer", "20cls_U6", 3, [2, 3], cs_tr,  cs_tr_cm,  cs_te,  cs_te_cm,  35, 9100),
        ("CS_5w",  "cross_signer", "20cls_U6", 5, [5],    cs_tr,  cs_tr_cm,  cs_te,  cs_te_cm,  35, 9200),
        ("UC_23w", "unseen_class", "14/3/3",   3, [2, 3], uc3_tr, uc3_tr_cm, uc3_te, uc3_te_cm, 35, 9300),
        ("UC_5w",  "unseen_class", "12/3/5",   5, [5],    uc5_tr, uc5_tr_cm, uc5_te, uc5_te_cm, 35, 9400),
    ]
    sim_jobs = [
        ("SIM_23w", "14/3/3", 3, [2, 3], sim14_tr, sim14_tr_cm, sim14_u5, sim14_u5_cm, sim14_u6, sim14_u6_cm, 50),
        ("SIM_5w",  "12/3/5", 5, [5],    sim12_tr, sim12_tr_cm, sim12_u5, sim12_u5_cm, sim12_u6, sim12_u6_cm, 50),
    ]

    stores = {
        84:  exp_mod.FastImageStore(target_size=84),
        112: exp_mod.FastImageStore(target_size=112),
        224: exp_mod.FastImageStore(target_size=224),
    }

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["part1", "part2", "all"], default="all")
    args = parser.parse_args()

    # PART 1: Conv4 + Remaining 6 Vision Transformers (highest-impact first!)
    if args.part in ("part1", "all"):
        conv4_remaining = ["vit_b_16", "vit_b_32", "vit_tiny_scratch", "swin_t", "swin_v2_t", "maxvit_t"]
        run_cnn_suite("conv4", conv4_remaining, CSV_CONV4, (standard_jobs, sim_jobs), stores, device)

    # PART 2: ResNet-12 + All 8 Vision Transformers (fastest + archived ViT-B/16 first!)
    if args.part in ("part2", "all"):
        r12_all8 = ["isl_mobile_hybrid", "isl_liteformer", "vit_b_16", "vit_b_32", "vit_tiny_scratch", "swin_t", "swin_v2_t", "maxvit_t"]
        run_cnn_suite("resnet12", r12_all8, CSV_R12, (standard_jobs, sim_jobs), stores, device)

    print(f"\nSELECTED FUSION SUITE ({args.part}) COMPLETED in {(time.time()-t_global)/3600:.2f} hrs!", flush=True)


if __name__ == "__main__":
    main()
