r"""
DuoGen-PAGF: Controlled Validation, Ablation & Statistical Significance Suite
=============================================================================
Evaluates 6 strictly matched-budget (~1.50 M) Conv4 + ISLLiteFormer fusion variants
on IDENTICAL paired episodes across all 3 ISL recognition goals (5 regimes) and
every N in {2, 3, 5} x K in {1, 5, 10, 20} (3 seeds {42, 100, 2024}):

  1. Scalar_Gated          (1.465 M): Feature-only scalar gate g in (0,1)
  2. Channel_Feature_Gated (1.498 M): Existing 1.50 M channel-wise feature-only gated baseline
  3. Spatial_Gated         (1.498 M): Matched 7x7 spatial gated fusion (aligned Conv4 + LiteFormer grids)
  4. Prototype_Only_Gated  (1.484 M): Pure prototype-relevance gate (no raw features in gate)
  5. PAGF_Pure             (1.500 M): Feature + Prototype-Guided Adaptive Gated Fusion (identical CE loss)
  6. PAGF_Calibrated       (1.500 M): PAGF + 0.25*(L_cnn + L_tr) branch-prototype calibration loss

Key Design Properties of PAGF:
  - 100% permutation-invariant to class ordering AND N-way-agnostic (works identically for N=2, 3, 5, ...).
  - Leak-free Leave-One-Out (LOO) support prototype relevance for K > 1; zero-masked sample relevance
    on support at K = 1 while retaining leak-free episode-level inter-prototype separability everywhere.
  - Logs paired episode accuracies for Holm-Bonferroni paired t-test & Wilcoxon significance testing,
    exact Params/GFLOPs/CPU-FPS/GPU-FPS profile, and query gate activation statistics (mean/std G_cnn).
"""

import gc
import hashlib
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")

OUT_SUM_CSV = "duogen_pagf_ablation_summary.csv"
OUT_SIG_CSV = "duogen_pagf_paired_significance.csv"
OUT_GATE_CSV = "duogen_pagf_gate_diagnostics.csv"
OUT_PROF_CSV = "duogen_pagf_profile.csv"
OUT_EP_CSV = "duogen_pagf_paired_episodes_primary.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_branch_proto_descriptors(
    zs: torch.Tensor,
    sy: torch.Tensor,
    zq: torch.Tensor,
    n_way: int,
    tau_val: float,
):
    """
    Computes N-way-agnostic, permutation-invariant, leak-free prototype-relevance descriptors
    in FP32 for exact cosine-margin and entropy precision under BF16 autocast:
      - Episode-level inter-prototype separability psi(P) in R^3: [mean_dist, min_dist, std_dist]
      - Sample-to-prototype relevance phi(R) in R^5: [r_max, r_margin, r_mean, r_std, norm_entropy]
        * Query samples use full prototypes P.
        * Support samples use exact Leave-One-Out (LOO) prototypes when K > 1,
          and zero-masked sample relevance when K == 1 (zero self-similarity leakage!).
    Returns: (P, desc_s [Ms, 8], desc_q [Mq, 8], logits_q_branch [Mq, N])
    """
    with torch.amp.autocast("cuda", enabled=False):
        zs = zs.float()
        zq = zq.float()
        device = zs.device
        ms, d = zs.shape
        mq = zq.shape[0]

        # Build class sums & prototypes
        sums = torch.zeros(n_way, d, device=device, dtype=torch.float32)
        counts = torch.zeros(n_way, device=device, dtype=torch.float32)
        for c in range(n_way):
            mask = (sy == c)
            sums[c] = zs[mask].sum(dim=0)
            counts[c] = mask.sum()
        P = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(-1), p=2, dim=-1)  # (N, d)

        # Episode-level prototype separability psi(P) in R^3 (identical for support & query)
        sim_pp = torch.matmul(P, P.T)
        eye_mask = ~torch.eye(n_way, dtype=torch.bool, device=device)
        off_dist = 1.0 - sim_pp[eye_mask]  # cosine distances in [0, 2]
        psi_mean = off_dist.mean()
        psi_min = off_dist.min()
        psi_std = off_dist.std(unbiased=False) if off_dist.numel() > 1 else torch.zeros_like(psi_mean)
        psi = torch.stack([psi_mean, psi_min, psi_std], dim=0)  # (3,)

        def summarize_R(R: torch.Tensor) -> torch.Tensor:
            R_sorted, _ = R.sort(dim=-1, descending=True)
            r_max = R_sorted[:, 0]
            r_margin = R_sorted[:, 0] - R_sorted[:, 1]
            r_mean = R.mean(dim=-1)
            r_std = R.std(dim=-1, unbiased=False)
            probs = F.softmax(tau_val * R, dim=-1)
            norm_ent = -(probs * probs.clamp(min=1e-7).log()).sum(dim=-1) / math.log(max(n_way, 2))
            return torch.stack([r_max, r_margin, r_mean, r_std, norm_ent], dim=-1)

        # Query sample-to-prototype relevance (clean, zero overlap)
        R_q = torch.matmul(zq, P.T)  # (Mq, N)
        phi_q = summarize_R(R_q)     # (Mq, 5)

        # Support sample-to-prototype relevance (exact LOO if K > 1, zero-masked if K == 1)
        min_k = int(counts.min().item())
        if min_k > 1:
            R_s = torch.matmul(zs, P.T)  # off-class entries are already leak-free
            own_sums = sums[sy] - zs
            own_cnts = (counts[sy] - 1.0).clamp(min=1.0).unsqueeze(-1)
            p_loo_own = F.normalize(own_sums / own_cnts, p=2, dim=-1)
            own_sim = (zs * p_loo_own).sum(dim=-1)
            R_s = R_s.clone()
            R_s[torch.arange(ms, device=device), sy] = own_sim
            phi_s = summarize_R(R_s)
        else:
            phi_s = torch.zeros(ms, 5, device=device, dtype=torch.float32)

        psi_s = psi.unsqueeze(0).expand(ms, -1)
        psi_q = psi.unsqueeze(0).expand(mq, -1)
        desc_s = torch.cat([phi_s, psi_s], dim=-1)  # (Ms, 8)
        desc_q = torch.cat([phi_q, psi_q], dim=-1)  # (Mq, 8)

        logits_q_branch = tau_val * R_q
        return P, desc_s, desc_q, logits_q_branch


class DuoGenPAGFProtoNet(nn.Module):
    """
    Unified Matched-Budget (~1.50 M) Conv4 + ISLLiteFormer Dual-Backbone ProtoNet
    supporting all 6 controlled fusion variants:
      - Scalar_Gated
      - Channel_Feature_Gated  (existing 1.50 M baseline)
      - Spatial_Gated          (7x7 aligned spatial gate)
      - Prototype_Only_Gated   (ablation: prototype descriptors only)
      - PAGF_Pure              (proposed: feature + prototype descriptors, standard CE loss)
      - PAGF_Calibrated        (proposed: PAGF + auxiliary branch prototype calibration)
    """
    def __init__(self, variant: str, shared_dim: int = 128, tau_init: float = 10.0, dropout: float = 0.2):
        super().__init__()
        self.variant = variant
        self.shared_dim = shared_dim
        self.cnn = exp_mod.get_cnn_backbone("conv4", pretrained=False)
        self.tr, _, _, _ = tr_mod.build_transformer_backbone("isl_liteformer", pretrained=False)
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))

        c_dim = self.cnn.output_dim   # 64
        t_dim = self.tr.output_dim    # 192

        if variant == "Spatial_Gated":
            self.proj_cnn_sp = nn.Sequential(
                nn.Conv2d(c_dim, shared_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(shared_dim),
                nn.GELU(),
                nn.Dropout2d(dropout),
            )
            self.proj_tr_sp = nn.Sequential(
                nn.Conv2d(t_dim, shared_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(shared_dim),
                nn.GELU(),
                nn.Dropout2d(dropout),
            )
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(shared_dim * 2, shared_dim, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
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
            if variant == "Scalar_Gated":
                self.gate = nn.Sequential(nn.Linear(shared_dim * 2, 1), nn.Sigmoid())
            elif variant == "Channel_Feature_Gated":
                self.gate = nn.Sequential(nn.Linear(shared_dim * 2, shared_dim), nn.Sigmoid())
            elif variant == "Prototype_Only_Gated":
                self.proto_norm = nn.LayerNorm(16)
                self.gate = nn.Sequential(
                    nn.Linear(16, shared_dim),
                    nn.GELU(),
                    nn.Linear(shared_dim, shared_dim),
                    nn.Sigmoid(),
                )
            elif variant in ("PAGF_Pure", "PAGF_Calibrated"):
                self.proto_norm = nn.LayerNorm(16)
                self.gate = nn.Sequential(
                    nn.Linear(shared_dim * 2 + 16, shared_dim),
                    nn.Sigmoid(),
                )
            else:
                raise ValueError(f"Unknown variant: {variant}")

    def _extract_spatial(self, x84: torch.Tensor, x112: torch.Tensor):
        # Conv4 spatial map: (B, 64, 5, 5) -> aligned to (B, 64, 7, 7)
        fc_map = self.cnn.encoder(x84)
        fc_map = F.interpolate(fc_map, size=(7, 7), mode="bilinear", align_corners=False)

        # ISLLiteFormer spatial token grid: (B, 49, 192) -> (B, 192, 7, 7)
        feat = self.tr.stem(x112)
        tokens = feat.flatten(2).transpose(1, 2) + self.tr.pos_embed
        for blk in self.tr.blocks:
            tokens = blk(tokens)
        tokens = self.tr.norm(tokens)
        ft_map = tokens.transpose(1, 2).reshape(x112.size(0), self.tr.output_dim, 7, 7)
        return fc_map, ft_map

    def forward_with_extras(self, sx_pair, sy, qx_pair, n_way: int):
        sx84, sx112 = sx_pair
        qx84, qx112 = qx_pair
        aux_loss_logits = None

        if self.variant == "Spatial_Gated":
            sc_map, st_map = self._extract_spatial(sx84, sx112)
            qc_map, qt_map = self._extract_spatial(qx84, qx112)
            zc_s = self.proj_cnn_sp(sc_map.float())
            zt_s = self.proj_tr_sp(st_map.float())
            gs = self.spatial_gate(torch.cat([zc_s, zt_s], dim=1))
            zs = F.normalize(F.adaptive_avg_pool2d(gs * zc_s + (1.0 - gs) * zt_s, 1).flatten(1), p=2, dim=-1)

            zc_q = self.proj_cnn_sp(qc_map.float())
            zt_q = self.proj_tr_sp(qt_map.float())
            gq = self.spatial_gate(torch.cat([zc_q, zt_q], dim=1))
            zq = F.normalize(F.adaptive_avg_pool2d(gq * zc_q + (1.0 - gq) * zt_q, 1).flatten(1), p=2, dim=-1)
            gate_q_mean = float(gq.mean().item())
        else:
            zc_s = self.proj_cnn(self.cnn(sx84).float())
            zt_s = self.proj_tr(self.tr(sx112).float())
            zc_q = self.proj_cnn(self.cnn(qx84).float())
            zt_q = self.proj_tr(self.tr(qx112).float())

            if self.variant in ("Scalar_Gated", "Channel_Feature_Gated"):
                gs = self.gate(torch.cat([zc_s, zt_s], dim=-1))
                gq = self.gate(torch.cat([zc_q, zt_q], dim=-1))
            else:
                zc_s_n = F.normalize(zc_s, p=2, dim=-1)
                zt_s_n = F.normalize(zt_s, p=2, dim=-1)
                zc_q_n = F.normalize(zc_q, p=2, dim=-1)
                zt_q_n = F.normalize(zt_q, p=2, dim=-1)
                tau_f = float(self.tau.detach().clamp(min=1.0, max=30.0).item())

                _, dc_s, dc_q, logits_c = compute_branch_proto_descriptors(zc_s_n, sy, zc_q_n, n_way, tau_f)
                _, dt_s, dt_q, logits_t = compute_branch_proto_descriptors(zt_s_n, sy, zt_q_n, n_way, tau_f)

                p_s = self.proto_norm(torch.cat([dc_s, dt_s], dim=-1))
                p_q = self.proto_norm(torch.cat([dc_q, dt_q], dim=-1))

                if self.variant == "Prototype_Only_Gated":
                    gs = self.gate(p_s)
                    gq = self.gate(p_q)
                else:
                    gs = self.gate(torch.cat([zc_s, zt_s, p_s], dim=-1))
                    gq = self.gate(torch.cat([zc_q, zt_q, p_q], dim=-1))
                    if self.variant == "PAGF_Calibrated":
                        aux_loss_logits = (logits_c, logits_t)

            zs = F.normalize(gs * zc_s + (1.0 - gs) * zt_s, p=2, dim=-1)
            zq = F.normalize(gq * zc_q + (1.0 - gq) * zt_q, p=2, dim=-1)
            gate_q_mean = float(gq.mean().item())

        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        logits = self.tau * torch.matmul(zq, protos.T)
        return logits, aux_loss_logits, gate_q_mean

    def forward(self, sx_pair, sy, qx_pair, n_way: int):
        logits, _, _ = self.forward_with_extras(sx_pair, sy, qx_pair, n_way)
        return logits


def profile_all_variants(variants, device):
    prof_rows = []
    # Profile realistic 3-way 5-shot episode inference (per-query amortized cost & single-image backbone cost)
    for v in variants:
        model = DuoGenPAGFProtoNet(v).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        params_exact = sum(p.numel() for p in model.parameters())

        sx84_c = torch.randn(15, 3, 84, 84)
        sx112_c = torch.randn(15, 3, 112, 112)
        sy_c = torch.tensor([0]*5 + [1]*5 + [2]*5, dtype=torch.long)
        qx84_c = torch.randn(15, 3, 84, 84)
        qx112_c = torch.randn(15, 3, 112, 112)

        with torch.no_grad():
            with FlopCounterMode(display=False) as fcm:
                _ = model((sx84_c, sx112_c), sy_c, (qx84_c, qx112_c), 3)
            gflops_per_img = (fcm.get_total_flops() / 30.0) / 1e9

            for _ in range(3):
                _ = model((sx84_c, sx112_c), sy_c, (qx84_c, qx112_c), 3)
            t_cpu = []
            for _ in range(15):
                t0 = time.perf_counter()
                _ = model((sx84_c, sx112_c), sy_c, (qx84_c, qx112_c), 3)
                t_cpu.append((time.perf_counter() - t0) * 1000.0 / 30.0)
            cpu_ms = float(np.median(t_cpu))

        gpu_ms = float("nan")
        if device.type == "cuda":
            mg = model.to(device).eval()
            sx_g = (sx84_c.to(device), sx112_c.to(device))
            sy_g = sy_c.to(device)
            qx_g = (qx84_c.to(device), qx112_c.to(device))
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    _ = mg(sx_g, sy_g, qx_g, 3)
                torch.cuda.synchronize()
                t_gpu = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    _ = mg(sx_g, sy_g, qx_g, 3)
                    torch.cuda.synchronize()
                    t_gpu.append((time.perf_counter() - t0) * 1000.0 / 30.0)
                gpu_ms = float(np.median(t_gpu))
            del mg

        prof_rows.append({
            "Variant": v,
            "Params_Exact": int(params_exact),
            "Params_M": round(params_m, 4),
            "GFLOPs_per_Img": round(gflops_per_img, 4),
            "CPU_ms_per_Img": round(cpu_ms, 2),
            "CPU_FPS": round(1000.0 / cpu_ms, 1),
            "GPU_ms_per_Img": round(gpu_ms, 2),
            "GPU_FPS": round(1000.0 / gpu_ms, 1) if np.isfinite(gpu_ms) else 0.0,
        })
        del model

    df_p = pd.DataFrame(prof_rows)
    df_p.to_csv(OUT_DIR / OUT_PROF_CSV, index=False)
    if GIT_RES.exists():
        try:
            df_p.to_csv(GIT_RES / OUT_PROF_CSV, index=False)
        except Exception:
            pass
    print("\n=== DUOGEN-PAGF MATCHED-BUDGET COMPLEXITY & LATENCY PROFILE ===", flush=True)
    print(df_p.to_string(index=False), flush=True)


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


def train_variant(model, tr_s, tr_cm, store84, store112, n_way, k_shot, q_query, device, meta_iters=200, seed=42):
    rng = random.Random(seed)
    model = model.to(device)
    use_amp = device.type == "cuda"
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for _ in range(1, meta_iters + 1):
        s_idx, s_y, q_idx, q_y = exp_mod.sample_episode_indices(tr_cm, n_way, k_shot, q_query, rng)
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            tr_s, store84, store112, s_idx, s_y, q_idx, q_y, device, dual=True, training=True
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, aux_logits, _ = model.forward_with_extras(sx, sy, qx, n_way)
            loss = F.cross_entropy(logits, qy)
            if aux_logits is not None:
                lc, lt = aux_logits
                loss = loss + 0.25 * (F.cross_entropy(lc, qy) + F.cross_entropy(lt, qy))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model


@torch.no_grad()
def eval_paired_with_gates(model, samples, store84, store112, episodes, n_way, device):
    model.eval()
    use_amp = device.type == "cuda"
    accs = []
    gates = []
    for s_idx, s_y, q_idx, q_y in episodes:
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            samples, store84, store112, s_idx, s_y, q_idx, q_y, device, dual=True, training=False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, _, g_mean = model.forward_with_extras(sx, sy, qx, n_way)
        accs.append(float((logits.argmax(dim=-1) == qy).float().mean().item() * 100.0))
        gates.append(g_mean)
    return accs, gates


def save_df(df: pd.DataFrame, name: str):
    df.to_csv(OUT_DIR / name, index=False)
    if GIT_RES.exists():
        try:
            df.to_csv(GIT_RES / name, index=False)
        except Exception:
            pass


def main():
    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== DUOGEN-PAGF CONTROLLED VALIDATION & ABLATION SUITE ON {device} ===", flush=True)

    variants = [
        "Scalar_Gated",
        "Channel_Feature_Gated",
        "Spatial_Gated",
        "Prototype_Only_Gated",
        "PAGF_Pure",
        "PAGF_Calibrated",
    ]
    profile_all_variants(variants, device)

    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15

    # Build splits once
    (cs_tr, cs_tr_map), (_, _), (cs_te, cs_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "cross_signer", seed=42, n_test_classes=3)
    cs_tr_cm, cs_te_cm = exp_mod.build_classmap(cs_tr, cs_tr_map), exp_mod.build_classmap(cs_te, cs_te_map)

    (uc3_tr, uc3_tr_map), (_, _), (uc3_te, uc3_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "unseen_class", seed=42, n_test_classes=3)
    uc3_tr_cm, uc3_te_cm = exp_mod.build_classmap(uc3_tr, uc3_tr_map), exp_mod.build_classmap(uc3_te, uc3_te_map)

    (uc5_tr, uc5_tr_map), (_, _), (uc5_te, uc5_te_map) = exp_mod.build_protocol_splits(DATA_ROOT, "unseen_class", seed=42, n_test_classes=5)
    uc5_tr_cm, uc5_te_cm = exp_mod.build_classmap(uc5_tr, uc5_tr_map), exp_mod.build_classmap(uc5_te, uc5_te_map)

    (sim14_tr, sim14_tr_cm), (sim14_u5, sim14_u5_cm), (sim14_u6, sim14_u6_cm) = build_simultaneous_splits(DATA_ROOT, 3)
    (sim12_tr, sim12_tr_cm), (sim12_u5, sim12_u5_cm), (sim12_u6, sim12_u6_cm) = build_simultaneous_splits(DATA_ROOT, 5)

    store84 = exp_mod.FastImageStore(target_size=84)
    store112 = exp_mod.FastImageStore(target_size=112)

    # Pre-sample IDENTICAL paired episodes across all 6 variants per seed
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

    sum_rows = []
    gate_rows = []
    paired_ep_store = {}  # (goal, n_w, k_s, variant) -> list of episode accs

    # ---- RUN ALL 6 VARIANTS ----
    for v in variants:
        print(f"\n================ VARIANT: {v} ================", flush=True)

        # Standard CS & UC
        for g_tag, goal, split_tag, n_tr, n_evals, tr_s, tr_cm, te_s, te_cm, eps_n, s_base in standard_jobs:
            t0 = time.time()
            agg_acc = {}
            agg_gate = {}
            for seed in seeds:
                exp_mod.set_seed(seed)
                model = DuoGenPAGFProtoNet(v)
                model = train_variant(model, tr_s, tr_cm, store84, store112, n_tr, k_train, q_query, device, 200, seed)
                for n_w in n_evals:
                    for k_s in k_list:
                        rng = random.Random(s_base + seed * 31 + n_w * 17 + k_s * 7)
                        eps = [exp_mod.sample_episode_indices(te_cm, n_w, k_s, q_query, rng) for _ in range(eps_n)]
                        accs, gates = eval_paired_with_gates(model, te_s, store84, store112, eps, n_w, device)
                        agg_acc.setdefault((n_w, k_s), []).extend(accs)
                        agg_gate.setdefault((n_w, k_s), []).extend(gates)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for (n_w, k_s), vals in sorted(agg_acc.items()):
                arr = np.asarray(vals, dtype=float)
                g_arr = np.asarray(agg_gate[(n_w, k_s)], dtype=float)
                std = float(arr.std(ddof=1))
                ci95 = float(1.96 * std / np.sqrt(len(arr)))
                sum_rows.append({
                    "Group": g_tag, "Goal": goal, "Split": split_tag, "Variant": v,
                    "N": int(n_w), "K": int(k_s),
                    "Test_Mean": round(float(arr.mean()), 2),
                    "Test_Std": round(std, 2),
                    "Test_CI95": round(ci95, 2),
                    "N_Episodes": int(len(arr)),
                    "Gate_CNN_Mean": round(float(g_arr.mean()), 4),
                    "Gate_CNN_Std": round(float(g_arr.std(ddof=1)), 4),
                })
                paired_ep_store[(goal, n_w, k_s, v)] = arr
                if k_s == 10:
                    gate_rows.append({
                        "Goal": goal, "N": int(n_w), "K": 10, "Variant": v,
                        "Gate_CNN_Mean": round(float(g_arr.mean()), 4),
                        "Gate_CNN_Std": round(float(g_arr.std(ddof=1)), 4),
                        "Test_Mean": round(float(arr.mean()), 2),
                    })
            n_s = n_evals[-1]
            stxt = ", ".join([f"K={k}:{np.mean(agg_acc[(n_s, k)]):.2f}±{np.std(agg_acc[(n_s, k)], ddof=1):.2f}%" for k in k_list])
            gm = float(np.mean(agg_gate[(n_s, 10)]))
            print(f"  [DONE] {g_tag:7s} ({n_s}w) | [{stxt}] | G_cnn={gm:.3f} ({time.time()-t0:.1f}s)", flush=True)

        # Simultaneous (Same U6 + Cross-Enroll U5->U6 & U6->U5)
        for g_tag, split_tag, n_tr, n_evals, tr_s, tr_cm, u5_s, u5_cm, u6_s, u6_cm, eps_n in sim_jobs:
            t0 = time.time()
            agg_acc = {}
            agg_gate = {}
            comb_56 = list(u5_s) + list(u6_s)
            comb_65 = list(u6_s) + list(u5_s)
            off_56, off_65 = len(u5_s), len(u6_s)

            for seed in seeds:
                exp_mod.set_seed(seed)
                model = DuoGenPAGFProtoNet(v)
                model = train_variant(model, tr_s, tr_cm, store84, store112, n_tr, k_train, q_query, device, 200, seed)
                for n_w in n_evals:
                    for k_s in k_list:
                        rng_u6 = random.Random(6100 + seed * 31 + n_w * 17 + k_s * 7)
                        eps_u6 = [exp_mod.sample_episode_indices(u6_cm, n_w, k_s, q_query, rng_u6) for _ in range(eps_n)]
                        a, g = eval_paired_with_gates(model, u6_s, store84, store112, eps_u6, n_w, device)
                        agg_acc.setdefault(("simultaneous_same_u6", n_w, k_s), []).extend(a)
                        agg_gate.setdefault(("simultaneous_same_u6", n_w, k_s), []).extend(g)

                        rng_56 = random.Random(6200 + seed * 31 + n_w * 17 + k_s * 7)
                        eps_56 = sample_cross_episodes(u5_cm, u6_cm, n_w, k_s, q_query, eps_n, rng_56, off_56)
                        a, g = eval_paired_with_gates(model, comb_56, store84, store112, eps_56, n_w, device)
                        agg_acc.setdefault(("simultaneous_cross_u5_to_u6", n_w, k_s), []).extend(a)
                        agg_gate.setdefault(("simultaneous_cross_u5_to_u6", n_w, k_s), []).extend(g)

                        rng_65 = random.Random(6300 + seed * 31 + n_w * 17 + k_s * 7)
                        eps_65 = sample_cross_episodes(u6_cm, u5_cm, n_w, k_s, q_query, eps_n, rng_65, off_65)
                        a, g = eval_paired_with_gates(model, comb_65, store84, store112, eps_65, n_w, device)
                        agg_acc.setdefault(("simultaneous_cross_u6_to_u5", n_w, k_s), []).extend(a)
                        agg_gate.setdefault(("simultaneous_cross_u6_to_u5", n_w, k_s), []).extend(g)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for (goal, n_w, k_s), vals in sorted(agg_acc.items()):
                arr = np.asarray(vals, dtype=float)
                g_arr = np.asarray(agg_gate[(goal, n_w, k_s)], dtype=float)
                std = float(arr.std(ddof=1))
                ci95 = float(1.96 * std / np.sqrt(len(arr)))
                sum_rows.append({
                    "Group": g_tag, "Goal": goal, "Split": split_tag, "Variant": v,
                    "N": int(n_w), "K": int(k_s),
                    "Test_Mean": round(float(arr.mean()), 2),
                    "Test_Std": round(std, 2),
                    "Test_CI95": round(ci95, 2),
                    "N_Episodes": int(len(arr)),
                    "Gate_CNN_Mean": round(float(g_arr.mean()), 4),
                    "Gate_CNN_Std": round(float(g_arr.std(ddof=1)), 4),
                })
                paired_ep_store[(goal, n_w, k_s, v)] = arr
                if k_s == 10:
                    gate_rows.append({
                        "Goal": goal, "N": int(n_w), "K": 10, "Variant": v,
                        "Gate_CNN_Mean": round(float(g_arr.mean()), 4),
                        "Gate_CNN_Std": round(float(g_arr.std(ddof=1)), 4),
                        "Test_Mean": round(float(arr.mean()), 2),
                    })
            n_s = n_evals[-1]
            u6_t = ", ".join([f"K={k}:{np.mean(agg_acc[('simultaneous_same_u6', n_s, k)]):.2f}%" for k in k_list])
            c56_t = ", ".join([f"K={k}:{np.mean(agg_acc[('simultaneous_cross_u5_to_u6', n_s, k)]):.2f}%" for k in k_list])
            c65_t = ", ".join([f"K={k}:{np.mean(agg_acc[('simultaneous_cross_u6_to_u5', n_s, k)]):.2f}%" for k in k_list])
            gm56 = float(np.mean(agg_gate[("simultaneous_cross_u5_to_u6", n_s, 10)]))
            print(f"  [DONE] {g_tag:7s} ({n_s}w) | U6 [{u6_t}] | U5->U6 [{c56_t}] | U6->U5 [{c65_t}] | G_cnn={gm56:.3f} ({time.time()-t0:.1f}s)", flush=True)

        # Flush intermediate results after every variant
        save_df(pd.DataFrame(sum_rows), OUT_SUM_CSV)
        save_df(pd.DataFrame(gate_rows), OUT_GATE_CSV)

    # ---- PAIRED SIGNIFICANCE TESTS (HOLM-BONFERRONI) ON KEY BENCHMARKS ----
    sig_rows = []
    ep_dump_rows = []
    primary_settings = [
        ("cross_signer", 3, 10),
        ("cross_signer", 5, 10),
        ("unseen_class", 3, 10),
        ("unseen_class", 5, 10),
        ("simultaneous_same_u6", 3, 10),
        ("simultaneous_same_u6", 5, 10),
        ("simultaneous_cross_u5_to_u6", 3, 10),
        ("simultaneous_cross_u5_to_u6", 5, 10),
        ("simultaneous_cross_u6_to_u5", 3, 10),
        ("simultaneous_cross_u6_to_u5", 5, 10),
    ]
    baselines = ["Scalar_Gated", "Channel_Feature_Gated", "Spatial_Gated", "Prototype_Only_Gated"]

    for goal, n_w, k_s in primary_settings:
        for v in variants:
            arr = paired_ep_store[(goal, n_w, k_s, v)]
            for idx_e, val in enumerate(arr):
                ep_dump_rows.append({"Goal": goal, "N": n_w, "K": k_s, "Variant": v, "Episode_ID": idx_e, "Accuracy_Pct": round(float(val), 4)})

        for prop_name in ["PAGF_Pure", "PAGF_Calibrated"]:
            prop = paired_ep_store[(goal, n_w, k_s, prop_name)]
            p_block = []
            for base_name in baselines:
                base = paired_ep_store[(goal, n_w, k_s, base_name)]
                diff = prop - base
                t_stat, t_p = stats.ttest_rel(prop, base)
                w_p = 1.0 if np.allclose(diff, 0.0) else float(stats.wilcoxon(prop, base, zero_method="wilcox")[1])
                dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 1e-9 else 0.0
                p_block.append({
                    "Goal": goal, "N": n_w, "K": k_s,
                    "Proposed": prop_name, "Baseline": base_name,
                    "Prop_Mean": round(float(prop.mean()), 2),
                    "Base_Mean": round(float(base.mean()), 2),
                    "Delta_pp": round(float(prop.mean() - base.mean()), 2),
                    "Cohens_dz": round(dz, 3),
                    "t_stat": round(float(t_stat), 3) if np.isfinite(t_stat) else 0.0,
                    "t_pval": float(t_p) if np.isfinite(t_p) else 1.0,
                    "wilcoxon_pval": w_p,
                })
            t_adj = holm_bonferroni([r["t_pval"] for r in p_block])
            w_adj = holm_bonferroni([r["wilcoxon_pval"] for r in p_block])
            for r, ta, wa in zip(p_block, t_adj, w_adj):
                r["t_pval_holm"] = ta
                r["wilcoxon_pval_holm"] = wa
                sig_rows.append(r)

    save_df(pd.DataFrame(sig_rows), OUT_SIG_CSV)
    save_df(pd.DataFrame(ep_dump_rows), OUT_EP_CSV)

    print(f"\n=== DUOGEN-PAGF SUITE COMPLETED IN {(time.time()-t_global)/60:.2f} MIN! ===", flush=True)
    df_sig = pd.DataFrame(sig_rows)
    print("\n=== PAIRED COMPARISON vs CHANNEL_FEATURE_GATED (1.50M BASELINE) AT K=10 ===", flush=True)
    print(df_sig[df_sig["Baseline"] == "Channel_Feature_Gated"][["Goal", "N", "Proposed", "Prop_Mean", "Base_Mean", "Delta_pp", "Cohens_dz", "t_pval_holm", "wilcoxon_pval_holm"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
