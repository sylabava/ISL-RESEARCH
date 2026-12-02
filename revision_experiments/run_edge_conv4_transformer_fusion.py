r"""
Edge-Only Lightweight Dual-Backbone Fusion Benchmark: Conv4 + Lightweight Transformers
======================================================================================
Evaluates 2 ultra-lightweight scratch CNN+Transformer pairs (ZERO ImageNet dependency,
CPU real-time edge footprint):
  1. Conv4 (0.11 M, 84x84) + ISLMobileHybrid (0.51 M, 112x112)  [~0.62 M base]
  2. Conv4 (0.11 M, 84x84) + ISLLiteFormer   (1.32 M, 112x112)  [~1.43 M base]

Across ALL 3 Fusion Mechanisms:
  - Weighted Score Fusion  (score)  : w * logits_cnn + (1 - w) * logits_tr  (+2 scalars)
  - Gated Fusion           (gated)  : g * proj(z_cnn) + (1 - g) * proj(z_tr) (128-D)
  - Concatenation Fusion   (concat) : MLP([proj(z_cnn) || proj(z_tr)])       (128-D)

Full Matrix Coverage (N in {2, 3, 5} x K in {1, 5, 10, 20}, 3 seeds {42, 100, 2024}):
  - Unseen Signer (U6, 20 cls):       2w/3w & 5w  (105 eps/cell)
  - Unseen Class (All 6 signers):     14/3/3 (2w/3w) & 12/3/5 (5w)  (105 eps/cell)
  - Simultaneous Doubly-Disjoint (0 signer/class/MD5 overlap):
      14/3/3 (2w/3w) & 12/3/5 (5w) across Same-Signer U6, Cross-Enroll U5->U6,
      and Cross-Enroll U6->U5  (150 eps/cell)

Also profiles Params (M), GFLOPs, CPU ms/FPS, and GPU ms/FPS for all 6 edge fusion models.
Auto-resumes cleanly after every (Pair, Fusion, Goal_Group, Split) block.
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
from torch.utils.flop_counter import FlopCounterMode

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
OUT_CSV = "edge_conv4_transformer_fusion_nk.csv"
PROFILE_CSV = "edge_conv4_transformer_fusion_profile.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod


class EdgeDualFusionProtoNet(nn.Module):
    """Dual-stream Hyperspherical ProtoNet fusing Conv4 (84x84) + Lightweight Transformer (112x112)."""
    def __init__(
        self,
        cnn: nn.Module,
        tr: nn.Module,
        fusion_type: str = "score",
        shared_dim: int = 128,
        tau_init: float = 10.0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.cnn = cnn
        self.tr = tr
        self.fusion_type = fusion_type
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

    def encode_fused(self, x_pair):
        x84, x112 = x_pair
        fc = self.cnn(x84)
        ft = self.tr(x112)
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
            sx84, sx112 = sx_pair
            qx84, qx112 = qx_pair
            sc = F.normalize(self.cnn(sx84).float(), p=2, dim=-1)
            qc = F.normalize(self.cnn(qx84).float(), p=2, dim=-1)
            pc = F.normalize(torch.stack([sc[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
            logits_c = self.tau * torch.matmul(qc, pc.T)

            st = F.normalize(self.tr(sx112).float(), p=2, dim=-1)
            qt = F.normalize(self.tr(qx112).float(), p=2, dim=-1)
            pt = F.normalize(torch.stack([st[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
            logits_t = self.tau * torch.matmul(qt, pt.T)

            w = torch.sigmoid(self.score_logit_weight)
            return w * logits_c + (1.0 - w) * logits_t

        zs = self.encode_fused(sx_pair)
        zq = self.encode_fused(qx_pair)
        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        return self.tau * torch.matmul(zq, protos.T)


def build_edge_fusion(tr_name: str, fusion_type: str) -> EdgeDualFusionProtoNet:
    cnn = exp_mod.get_cnn_backbone("conv4", pretrained=False)
    tr, _, _, _ = tr_mod.build_transformer_backbone(tr_name, pretrained=False)
    return EdgeDualFusionProtoNet(cnn, tr, fusion_type=fusion_type, shared_dim=128, tau_init=10.0, dropout=0.2)


def profile_edge_fusions(device):
    """Profiles Params, GFLOPs, CPU ms/FPS, and GPU ms/FPS for all 6 edge fusion models."""
    prof_rows = []
    for tr_name in ["isl_mobile_hybrid", "isl_liteformer"]:
        for ftype in ["score", "gated", "concat"]:
            model = build_edge_fusion(tr_name, ftype).eval()
            params_m = sum(p.numel() for p in model.parameters()) / 1e6

            # Forward wrapper for single-image embedding extraction (inference cost)
            class InferWrap(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x84, x112):
                    if self.m.fusion_type == "score":
                        return self.m.cnn(x84), self.m.tr(x112)
                    return self.m.encode_fused((x84, x112))

            wrap_cpu = InferWrap(model).to("cpu").eval()
            x84_c = torch.randn(1, 3, 84, 84)
            x112_c = torch.randn(1, 3, 112, 112)

            with torch.no_grad():
                with FlopCounterMode(display=False) as fcm:
                    _ = wrap_cpu(x84_c, x112_c)
                gflops = fcm.get_total_flops() / 1e9

                for _ in range(5):
                    _ = wrap_cpu(x84_c, x112_c)
                t_cpu = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    _ = wrap_cpu(x84_c, x112_c)
                    t_cpu.append((time.perf_counter() - t0) * 1000.0)
                cpu_ms = float(np.median(t_cpu))

            gpu_ms = float("nan")
            if device.type == "cuda":
                wrap_gpu = InferWrap(model).to(device).eval()
                x84_g = x84_c.to(device)
                x112_g = x112_c.to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(10):
                        _ = wrap_gpu(x84_g, x112_g)
                    torch.cuda.synchronize()
                    t_gpu = []
                    for _ in range(50):
                        t0 = time.perf_counter()
                        _ = wrap_gpu(x84_g, x112_g)
                        torch.cuda.synchronize()
                        t_gpu.append((time.perf_counter() - t0) * 1000.0)
                    gpu_ms = float(np.median(t_gpu))
                del wrap_gpu

            prof_rows.append({
                "Pair": f"conv4+{tr_name}",
                "Fusion": ftype,
                "Params_M": round(params_m, 3),
                "GFLOPs": round(gflops, 3),
                "CPU_ms": round(cpu_ms, 2),
                "CPU_FPS": round(1000.0 / cpu_ms, 1),
                "GPU_ms": round(gpu_ms, 2),
                "GPU_FPS": round(1000.0 / gpu_ms, 1) if np.isfinite(gpu_ms) else 0.0,
            })
            del model, wrap_cpu
    df_p = pd.DataFrame(prof_rows)
    df_p.to_csv(OUT_DIR / PROFILE_CSV, index=False)
    if GIT_RES.exists():
        try:
            df_p.to_csv(GIT_RES / PROFILE_CSV, index=False)
        except Exception:
            pass
    print("\n=== EDGE DUAL-FUSION COMPLEXITY & LATENCY PROFILE ===", flush=True)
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


def train_dual_edge(model, tr_s, tr_cm, store84, store112, n_way, k_shot, q_query, device, meta_iters=200, seed=42):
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
            logits = model(sx, sy, qx, n_way)
            loss = F.cross_entropy(logits, qy)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model


@torch.no_grad()
def eval_dual_stream(model, samples, store84, store112, episodes, n_way, device):
    model.eval()
    use_amp = device.type == "cuda"
    accs = []
    for s_idx, s_y, q_idx, q_y in episodes:
        sx, sy, qx, qy = exp_mod.materialize_episode_fast(
            samples, store84, store112, s_idx, s_y, q_idx, q_y, device, dual=True, training=False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(sx, sy, qx, n_way)
        accs.append(float((logits.argmax(dim=-1) == qy).float().mean().item() * 100.0))
    return accs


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
    print(f"=== EDGE CONV4 + LIGHTWEIGHT TRANSFORMERS FUSION SUITE (ALL 3 FUSIONS) ON {device} ===", flush=True)

    profile_edge_fusions(device)

    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15

    csv_path = OUT_DIR / OUT_CSV
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    def is_done(pair_name: str, ftype: str, group_tag: str) -> bool:
        return any(r["Pair"] == pair_name and r["Fusion"] == ftype and r["Group"] == group_tag for r in rows)

    # Pre-build all splits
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

    for tr_name in ["isl_mobile_hybrid", "isl_liteformer"]:
        pair_name = f"conv4+{tr_name}"
        for ftype in ["score", "gated", "concat"]:
            print(f"\n--- {pair_name} | Fusion={ftype} ---", flush=True)

            # 1. Cross-Signer & Unseen-Class jobs
            for g_tag, goal, split_tag, n_tr, n_evals, tr_s, tr_cm, te_s, te_cm, eps_n, s_base in standard_jobs:
                if is_done(pair_name, ftype, g_tag):
                    print(f"  [SKIP DONE] {pair_name:24s} | {ftype:6s} | {g_tag}", flush=True)
                    continue
                t0 = time.time()
                agg = {}
                w_list = []
                for seed in seeds:
                    exp_mod.set_seed(seed)
                    model = build_edge_fusion(tr_name, ftype)
                    model = train_dual_edge(model, tr_s, tr_cm, store84, store112, n_tr, k_train, q_query, device, 200, seed)
                    if ftype == "score":
                        w_list.append(float(torch.sigmoid(model.score_logit_weight).item()))
                    for n_w in n_evals:
                        for k_s in k_list:
                            rng = random.Random(s_base + seed * 31 + n_w * 17 + k_s * 7)
                            eps = [exp_mod.sample_episode_indices(te_cm, n_w, k_s, q_query, rng) for _ in range(eps_n)]
                            accs = eval_dual_stream(model, te_s, store84, store112, eps, n_w, device)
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
                        "Pair": pair_name,
                        "Fusion": ftype,
                        "N": int(n_w),
                        "K": int(k_s),
                        "Test_Mean": round(float(arr.mean()), 2),
                        "Test_Std": round(std, 2),
                        "Test_CI95": round(ci95, 2),
                        "N_Episodes": int(len(arr)),
                        "Learned_w_CNN": w_mean,
                    })
                save_rows(rows)
                n_s = n_evals[-1]
                stxt = ", ".join([f"K={k}:{np.mean(agg[(n_s, k)]):.2f}±{np.std(agg[(n_s, k)], ddof=1):.2f}%" for k in k_list])
                wtxt = f" | w_cnn={w_mean:.3f}" if w_mean != "" else ""
                print(f"  [DONE] {g_tag:7s} ({n_s}w) | [{stxt}]{wtxt} ({time.time()-t0:.1f}s)", flush=True)

            # 2. Simultaneous Doubly-Disjoint jobs (Same U6 + Cross-Enroll U5->U6 & U6->U5)
            for g_tag, split_tag, n_tr, n_evals, tr_s, tr_cm, u5_s, u5_cm, u6_s, u6_cm, eps_n in sim_jobs:
                if is_done(pair_name, ftype, g_tag):
                    print(f"  [SKIP DONE] {pair_name:24s} | {ftype:6s} | {g_tag}", flush=True)
                    continue
                t0 = time.time()
                agg = {}
                w_list = []
                comb_56 = list(u5_s) + list(u6_s)
                comb_65 = list(u6_s) + list(u5_s)
                off_56, off_65 = len(u5_s), len(u6_s)

                for seed in seeds:
                    exp_mod.set_seed(seed)
                    model = build_edge_fusion(tr_name, ftype)
                    model = train_dual_edge(model, tr_s, tr_cm, store84, store112, n_tr, k_train, q_query, device, 200, seed)
                    if ftype == "score":
                        w_list.append(float(torch.sigmoid(model.score_logit_weight).item()))

                    for n_w in n_evals:
                        for k_s in k_list:
                            rng_u6 = random.Random(6100 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_u6 = [exp_mod.sample_episode_indices(u6_cm, n_w, k_s, q_query, rng_u6) for _ in range(eps_n)]
                            agg.setdefault(("simultaneous_same_u6", n_w, k_s), []).extend(
                                eval_dual_stream(model, u6_s, store84, store112, eps_u6, n_w, device)
                            )

                            rng_56 = random.Random(6200 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_56 = sample_cross_episodes(u5_cm, u6_cm, n_w, k_s, q_query, eps_n, rng_56, off_56)
                            agg.setdefault(("simultaneous_cross_u5_to_u6", n_w, k_s), []).extend(
                                eval_dual_stream(model, comb_56, store84, store112, eps_56, n_w, device)
                            )

                            rng_65 = random.Random(6300 + seed * 31 + n_w * 17 + k_s * 7)
                            eps_65 = sample_cross_episodes(u6_cm, u5_cm, n_w, k_s, q_query, eps_n, rng_65, off_65)
                            agg.setdefault(("simultaneous_cross_u6_to_u5", n_w, k_s), []).extend(
                                eval_dual_stream(model, comb_65, store84, store112, eps_65, n_w, device)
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
                        "Pair": pair_name,
                        "Fusion": ftype,
                        "N": int(n_w),
                        "K": int(k_s),
                        "Test_Mean": round(float(arr.mean()), 2),
                        "Test_Std": round(std, 2),
                        "Test_CI95": round(ci95, 2),
                        "N_Episodes": int(len(arr)),
                        "Learned_w_CNN": w_mean,
                    })
                save_rows(rows)
                n_s = n_evals[-1]
                u6_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_same_u6', n_s, k)]):.2f}%" for k in k_list])
                c56_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u5_to_u6', n_s, k)]):.2f}%" for k in k_list])
                c65_t = ", ".join([f"K={k}:{np.mean(agg[('simultaneous_cross_u6_to_u5', n_s, k)]):.2f}%" for k in k_list])
                wtxt = f" | w_cnn={w_mean:.3f}" if w_mean != "" else ""
                print(f"  [DONE] {g_tag:7s} ({n_s}w) | U6 [{u6_t}] | U5->U6 [{c56_t}] | U6->U5 [{c65_t}]{wtxt} ({time.time()-t0:.1f}s)", flush=True)

    print(f"\nALL EDGE CONV4 + TRANSFORMER FUSION EXPERIMENTS COMPLETED in {(time.time()-t_global)/60:.2f} min!", flush=True)
    print(f"Saved to: {OUT_DIR / OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
