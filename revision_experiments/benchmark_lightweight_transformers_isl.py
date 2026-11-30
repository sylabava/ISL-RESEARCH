r"""
Clean Modular Benchmark of Lightweight & Standard Vision Transformer Architectures
for Few-Shot Indian Sign Language (ISL) Recognition (Hyperspherical ProtoNet).

Architectures included (zero extra dependencies beyond PyTorch + torchvision):
  Custom Lightweight Hybrids (from scratch, edge-ready):
    1. isl_liteformer   : Compact Convolutional Transformer (Conv stem -> 49 tokens -> 3-layer MHSA -> AttnPool) [~1.1 M]
    2. isl_mobile_hybrid: Depthwise-Separable Conv + Bottleneck Global MHSA Hybrid (MobileViT-style)            [~0.8 M]
    3. vit_tiny_scratch : Pure Patch-16 Tiny ViT (ablation without Conv inductive bias)                           [~2.8 M]
  Pretrained torchvision Transformers (ImageNet-1K):
    4. swin_t           : Hierarchical Shifted-Window Transformer (Swin-Tiny, 224x224)                            [~27.5 M]
    5. swin_v2_t        : Cosine-Attention Shifted-Window Transformer (SwinV2-Tiny, 224x224)                      [~27.6 M]
    6. maxvit_t         : Hybrid MBConv + Block + Grid Axial Attention (MaxViT-Tiny, 224x224)                     [~30.4 M]
    7. vit_b_32         : Coarse-Patch ViT-B/32 (49 tokens, ~4x lower FLOPs than ViT-B/16)                        [~87.5 M]
    8. vit_b_16         : Standard ViT-B/16 Reference Baseline (196 tokens, 224x224)                              [~85.8 M]
  Optional timm ultra-light pretrained models (auto-enabled if `timm` is installed):
    9. deit_tiny        : DeiT-Tiny (5.5 M, ImageNet-1K)
   10. mobilevit_xs     : MobileViT-XS (2.0 M, ImageNet-1K)

Usage:
  # 1. Profile Params, GFLOPs, CPU/GPU latency & FPS for all architectures (fast, ~30s):
  python benchmark_lightweight_transformers_isl.py --profile-only

  # 2. Train & evaluate selected architectures on Cross-Signer & Unseen-Class (3-way 10-shot):
  python benchmark_lightweight_transformers_isl.py --models isl_liteformer isl_mobile_hybrid vit_tiny_scratch swin_t vit_b_32 vit_b_16 --protocols cross_signer unseen_class

  # 3. Also evaluate 5-way Cross-Signer:
  python benchmark_lightweight_transformers_isl.py --models isl_liteformer swin_t vit_b_32 --protocols cross_signer --n-way 5 --k-eval 1 5 10 20
"""

import argparse
import gc
import json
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
from torchvision import models

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod


# =====================================================================
# 1. CUSTOM LIGHTWEIGHT TRANSFORMER BUILDING BLOCKS
# =====================================================================
class PreLNTransformerBlock(nn.Module):
    """Standard Pre-LayerNorm Transformer encoder block (MHSA + GELU FFN)."""
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class AttentionPool1D(nn.Module):
    """Learned sequence/token attention pooling (replaces [CLS] token for small datasets)."""
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> weights: (B, T, 1)
        w = F.softmax(self.score(x), dim=1)
        return (x * w).sum(dim=1)


class ISLLiteFormer(nn.Module):
    """
    Compact Convolutional Transformer (CCT-style) tailored for few-shot static ISL.
    - 3-stage local Conv stem on 112x112 -> 7x7 spatial map (49 tokens: 16x cheaper MHSA than 196 tokens)
    - 3-layer Pre-LN Transformer encoder (dim=192, 4 heads, MLP ratio=2)
    - Attention token pooling -> 192-D embedding (unit-normalized inside ProtoNet)
    Total: ~1.1 M parameters, <0.25 GFLOPs, CPU real-time.
    """
    def __init__(self, dim: int = 192, depth: int = 3, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),     # 112 -> 56
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),    # 56 -> 28
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 144, kernel_size=3, stride=2, padding=1, bias=False),   # 28 -> 14
            nn.BatchNorm2d(144),
            nn.GELU(),
            nn.Conv2d(144, dim, kernel_size=3, stride=2, padding=1, bias=False),  # 14 -> 7 (49 tokens)
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 49, dim) * 0.02)
        self.blocks = nn.ModuleList([
            PreLNTransformerBlock(dim=dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPool1D(dim)
        self.output_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)                          # (B, D, 7, 7)
        tokens = feat.flatten(2).transpose(1, 2)     # (B, 49, D)
        tokens = tokens + self.pos_embed
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.pool(self.norm(tokens))          # (B, D)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ISLMobileHybrid(nn.Module):
    """
    Ultra-lightweight MobileViT-inspired hybrid for edge ISL recognition (~0.75 M params).
    Combines depthwise-separable local conv blocks with a 2-layer global MHSA fusion
    stage and residual local-global feature blending on 112x112 inputs.
    """
    def __init__(self, dim: int = 160, depth: int = 2, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.local_stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),  # 112 -> 56
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(32, 64, stride=2),              # 56 -> 28
            DepthwiseSeparableConv(64, 128, stride=2),             # 28 -> 14
            DepthwiseSeparableConv(128, dim, stride=2),            # 14 -> 7 (49 tokens)
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 49, dim) * 0.02)
        self.global_blocks = nn.ModuleList([
            PreLNTransformerBlock(dim=dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.output_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_map = self.local_stem(x)                            # (B, D, 7, 7)
        B, D, H, W = local_map.shape
        tokens = local_map.flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.global_blocks:
            tokens = blk(tokens)
        global_map = self.norm(tokens).transpose(1, 2).reshape(B, D, H, W)
        fused = self.fuse_conv(torch.cat([local_map, global_map], dim=1))
        return F.adaptive_avg_pool2d(fused, 1).flatten(1)         # (B, D)


class ViTTinyScratch(nn.Module):
    """
    Pure Patch-16 Tiny ViT (no Conv stem) for controlled ablation against hybrid Conv-Transformers.
    224x224 -> 14x14 (196 patches), dim=192, 6 layers, 3 heads (~2.8 M params).
    """
    def __init__(self, dim: int = 192, depth: int = 6, num_heads: int = 3, dropout: float = 0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=16, stride=16)  # 224 -> 14x14
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 197, dim) * 0.02)
        self.blocks = nn.ModuleList([
            PreLNTransformerBlock(dim=dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.output_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]


# =====================================================================
# 2. MODEL REGISTRY (CUSTOM LIGHTWEIGHT + TORCHVISION + OPTIONAL TIMM)
# =====================================================================
def build_transformer_backbone(name: str, pretrained: bool = True):
    """Returns (encoder_module, input_resolution, default_lr, is_pretrained_flag)."""
    if name == "isl_liteformer":
        return ISLLiteFormer(dim=192, depth=3, num_heads=4), 112, 1e-3, False
    if name == "isl_mobile_hybrid":
        return ISLMobileHybrid(dim=160, depth=2, num_heads=4), 112, 1e-3, False
    if name == "vit_tiny_scratch":
        return ViTTinyScratch(dim=192, depth=6, num_heads=3), 224, 1e-3, False

    if name == "swin_t":
        w = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.swin_t(weights=w)
        m.head = nn.Identity()
        m.output_dim = 768
        return m, 224, (5e-5 if pretrained else 1e-3), pretrained

    if name == "swin_v2_t":
        w = models.Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.swin_v2_t(weights=w)
        m.head = nn.Identity()
        m.output_dim = 768
        return m, 224, (5e-5 if pretrained else 1e-3), pretrained

    if name == "maxvit_t":
        w = models.MaxVit_T_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.maxvit_t(weights=w)
        m.classifier = nn.Sequential(m.classifier[0], m.classifier[1])  # AdaptiveAvgPool2d + Flatten -> 512-D
        m.output_dim = 512
        return m, 224, (5e-5 if pretrained else 1e-3), pretrained

    if name == "vit_b_32":
        w = models.ViT_B_32_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vit_b_32(weights=w)
        m.heads = nn.Identity()
        m.output_dim = 768
        return m, 224, (1e-5 if pretrained else 1e-3), pretrained

    if name == "vit_b_16":
        w = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vit_b_16(weights=w)
        m.heads = nn.Identity()
        m.output_dim = 768
        return m, 224, (1e-5 if pretrained else 1e-3), pretrained

    # Optional timm lightweight pretrained models (if timm is installed)
    if name in ("deit_tiny", "mobilevit_xs"):
        import timm
        timm_id = "deit_tiny_patch16_224" if name == "deit_tiny" else "mobilevit_xs"
        res = 224 if name == "deit_tiny" else 256
        m = timm.create_model(timm_id, pretrained=pretrained, num_classes=0)
        m.output_dim = m.num_features
        return m, res, (5e-5 if pretrained else 1e-3), pretrained

    raise ValueError(f"Unknown transformer architecture: {name}")


# =====================================================================
# 3. HYPERSPHERICAL PROTONET WRAPPER & COMPLEXITY PROFILER
# =====================================================================
class HypersphericalProtoNet(nn.Module):
    def __init__(self, encoder: nn.Module, tau_init: float = 10.0, chunk_size: int = 32):
        super().__init__()
        self.encoder = encoder
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        self.chunk_size = chunk_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) <= self.chunk_size:
            feat = self.encoder(x)
        else:
            feat = torch.cat([self.encoder(x[i : i + self.chunk_size]) for i in range(0, x.size(0), self.chunk_size)], dim=0)
        return F.normalize(feat.float(), p=2, dim=-1)

    def forward(self, sx: torch.Tensor, sy: torch.Tensor, qx: torch.Tensor, n_way: int) -> torch.Tensor:
        zs = self.encode(sx)
        zq = self.encode(qx)
        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        return self.tau * torch.matmul(zq, protos.T)


def profile_architecture(name: str, pretrained: bool = False):
    enc, res, lr, _ = build_transformer_backbone(name, pretrained=pretrained)
    params_m = sum(p.numel() for p in enc.parameters()) / 1e6

    # FLOPs on CPU with FlopCounterMode
    enc_cpu = enc.to("cpu").eval()
    x_cpu = torch.randn(1, 3, res, res)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fcm:
            out = enc_cpu(x_cpu)
        gflops = fcm.get_total_flops() / 1e9

    # CPU timing
    with torch.no_grad():
        for _ in range(5):
            _ = enc_cpu(x_cpu)
        t_cpu = []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = enc_cpu(x_cpu)
            t_cpu.append((time.perf_counter() - t0) * 1000.0)
    cpu_ms = float(np.mean(t_cpu))

    # GPU timing (if available)
    gpu_ms, gpu_fps = None, None
    if torch.cuda.is_available():
        enc_gpu = enc.to("cuda").eval()
        x_gpu = torch.randn(1, 3, res, res, device="cuda")
        with torch.no_grad():
            for _ in range(15):
                _ = enc_gpu(x_gpu)
            torch.cuda.synchronize()
            t_gpu = []
            for _ in range(50):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = enc_gpu(x_gpu)
                torch.cuda.synchronize()
                t_gpu.append((time.perf_counter() - t0) * 1000.0)
        gpu_ms = float(np.mean(t_gpu))
        gpu_fps = round(1000.0 / gpu_ms, 1)
        del enc_gpu, x_gpu
        torch.cuda.empty_cache()

    return {
        "Model": name,
        "Input_Res": f"{res}x{res}",
        "Emb_Dim": int(out.shape[-1]),
        "Params_M": round(params_m, 2),
        "GFLOPs": round(gflops, 2),
        "GMACs": round(gflops / 2.0, 2),
        "CPU_ms": round(cpu_ms, 2),
        "CPU_FPS": round(1000.0 / cpu_ms, 1),
        "GPU_ms": round(gpu_ms, 2) if gpu_ms is not None else None,
        "GPU_FPS": gpu_fps,
    }


# =====================================================================
# 4. EPISODIC META-TRAINING & MULTI-SEED EVALUATION
# =====================================================================
def train_and_eval_transformer(
    name: str,
    protocol: str,
    n_way: int,
    k_eval_list: list[int],
    seeds: list[int],
    device: torch.device,
    meta_iters: int = 200,
    k_train: int = 5,
    q_query: int = 15,
    eval_eps: int = 50,
    pretrained: bool = True,
):
    _, res, default_lr, is_pre = build_transformer_backbone(name, pretrained=False)
    store = exp_mod.FastImageStore(target_size=res)
    (tr_s, tr_map), _, (te_s, te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, protocol, seed=42, n_test_classes=(5 if n_way == 5 and protocol == "unseen_class" else 3)
    )
    tr_cm = exp_mod.build_classmap(tr_s, tr_map)
    te_cm = exp_mod.build_classmap(te_s, te_map)

    k_scores = {k: [] for k in k_eval_list}
    use_amp = device.type == "cuda"

    for seed in seeds:
        exp_mod.set_seed(seed)
        enc, _, lr_enc, is_pre = build_transformer_backbone(name, pretrained=pretrained)
        model = HypersphericalProtoNet(enc, tau_init=10.0, chunk_size=32).to(device)
        opt = torch.optim.Adam([
            {"params": model.encoder.parameters(), "lr": lr_enc},
            {"params": [model.tau], "lr": 1e-3},
        ], weight_decay=1e-4)

        rng = random.Random(seed)
        model.train()
        for _ in range(1, meta_iters + 1):
            s_idx, s_y, q_idx, q_y = exp_mod.sample_episode_indices(tr_cm, n_way, k_train, q_query, rng)
            sx, sy, qx, qy = exp_mod.materialize_episode_fast(tr_s, store, None, s_idx, s_y, q_idx, q_y, device, dual=False, training=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(sx, sy, qx, n_way)
                loss = F.cross_entropy(logits, qy)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            for k_eval in k_eval_list:
                ep_rng = random.Random(2000 + seed + n_way * 17 + k_eval * 31)
                for _ in range(eval_eps):
                    s_idx, s_y, q_idx, q_y = exp_mod.sample_episode_indices(te_cm, n_way, k_eval, q_query, ep_rng)
                    sx, sy, qx, qy = exp_mod.materialize_episode_fast(te_s, store, None, s_idx, s_y, q_idx, q_y, device, dual=False, training=False)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits = model(sx, sy, qx, n_way)
                    k_scores[k_eval].append((logits.argmax(1) == qy).float().mean().item())

        del model, enc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results = []
    for k_eval in k_eval_list:
        arr = np.asarray(k_scores[k_eval], dtype=float) * 100.0
        results.append({
            "Protocol": protocol,
            "Model": name,
            "Pretrained": is_pre,
            "Input_Res": f"{res}x{res}",
            "N": n_way,
            "K": k_eval,
            "Test_Mean": round(float(arr.mean()), 2),
            "Test_Std": round(float(arr.std(ddof=1)), 2),
            "Test_CI95": round(float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))), 2),
            "N_Episodes": len(arr),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Lightweight & Standard Vision Transformer Benchmark for Few-Shot ISL")
    parser.add_argument(
        "--models", nargs="+",
        default=["isl_liteformer", "isl_mobile_hybrid", "vit_tiny_scratch", "swin_t", "swin_v2_t", "maxvit_t", "vit_b_32", "vit_b_16"],
    )
    parser.add_argument("--protocols", nargs="+", default=["cross_signer", "unseen_class"])
    parser.add_argument("--n-way", type=int, default=3)
    parser.add_argument("--k-eval", nargs="+", type=int, default=[10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2024])
    parser.add_argument("--meta-iters", type=int, default=200)
    parser.add_argument("--eval-eps", type=int, default=50)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--scratch-all", action="store_true", help="Disable ImageNet pretraining for all models")
    args = parser.parse_args()

    print("=== Profiling Transformer Architectures (Forward-Pass Complexity & Latency) ===", flush=True)
    prof_rows = []
    for mname in args.models:
        r = profile_architecture(mname, pretrained=False)
        prof_rows.append(r)
        print(
            f"  {r['Model']:18s} | {r['Input_Res']:7s} | Dim={r['Emb_Dim']:3d} | "
            f"Params={r['Params_M']:5.2f}M | GFLOPs={r['GFLOPs']:5.2f} | "
            f"CPU={r['CPU_ms']:6.2f}ms ({r['CPU_FPS']:5.1f} FPS) | "
            f"GPU={str(r['GPU_ms']):>5s}ms ({str(r['GPU_FPS']):>5s} FPS)",
            flush=True,
        )
    pd.DataFrame(prof_rows).to_csv(OUT_DIR / "lightweight_transformers_profile.csv", index=False)

    if args.profile_only:
        print(f"\nProfile saved -> {OUT_DIR / 'lightweight_transformers_profile.csv'}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Running Episodic Few-Shot Evaluation on {device} ===", flush=True)
    all_rows = []
    for prot in args.protocols:
        for mname in args.models:
            t0 = time.time()
            rows = train_and_eval_transformer(
                mname, prot, args.n_way, args.k_eval, args.seeds, device,
                meta_iters=args.meta_iters, eval_eps=args.eval_eps, pretrained=(not args.scratch_all),
            )
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(OUT_DIR / "lightweight_transformers_accuracy.csv", index=False)
            summary = " | ".join(f"K={r['K']}: {r['Test_Mean']:.2f}±{r['Test_Std']:.2f}%" for r in rows)
            print(f"  [{prot:12s}] {mname:18s} | {summary} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nSaved -> {OUT_DIR / 'lightweight_transformers_accuracy.csv'}", flush=True)


if __name__ == "__main__":
    main()
