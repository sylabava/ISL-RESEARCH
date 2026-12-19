"""DuoGen-STAG experiments: fusion ablations, gate interventions, longer training.

Purpose : train one cosine Prototypical Network per (dataset, protocol job, model,
          seed) and evaluate it on fixed, model-independent test episodes for
          every N in {2,3,5} x K in {1,5,10,20}. The models, the episode
          sampler, the augmentation and the splits follow the released code
          (run_duogen_pagf_ablation.py, run_all_ijisa_revision_experiments.py,
          run_asl_pugeault_q1_validation.py). New here: extra fusion variants,
          test-time gate interventions, validation-based checkpoint selection,
          optional AdamW + cosine schedule, several class splits, LOSO folds
          with a validation signer.
Inputs  : --cache  npz from prep_cache.py
          --dataset isl|asl, --model, --seed, --iters, --opt, --cosine,
          --select last|val, --split_seed, --protocols, --episodes, --out
          --aux w: add w x (CNN-branch loss + transformer-branch loss) to the fused loss
          --gate_bias b: initial bias of the gate output layer (sigmoid(b) = start weight of the CNN branch)
Outputs : <out>/<dataset>/<tag>/<model>_seed<seed>_split<split_seed>_<job>.json
          (per-episode accuracies for every regime, N, K and gate mode;
          validation curve; mean gate maps) and a checkpoint next to it.
          A job whose json already exists is skipped.
"""
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K_LIST = [1, 5, 10, 20]
K_TRAIN, Q_QUERY = 5, 15
PRE_POOL = ("stag", "nogate", "spatial1", "chanpre", "stag5")
DUAL = PRE_POOL + ("channel",)
SINGLE = ("conv4", "liteformer", "resnet12", "resnet18", "vittiny", "score")
# Second branch pair (Conv4 + ViT-Tiny without a convolutional stem), to test whether the
# pre-pooling result depends on SignLiteFormer.
VT_PAIR = ("stag_vt", "chanpre_vt", "nogate_vt")
# Third pair (ResNet-12 + SignLiteFormer): the same fusion on a stronger CNN branch.
R12_PAIR = ("stag_r12", "chanpre_r12", "nogate_r12")
GATE_MODES = ("learned", "mean_spatial", "mean_channel", "const", "shuffle", "cnn_only", "tr_only")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Encoders (identical to the released code)
# ----------------------------------------------------------------------------
class Conv4(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.encoder = nn.Sequential(block(3, 64), block(64, 64), block(64, 64), block(64, 64))
        self.output_dim = 64

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.encoder(x), 1).flatten(1)


class ResBlock12(nn.Module):
    """ResNet-12 block as in the released code: three 3x3 convolutions, LeakyReLU(0.1), max-pool."""

    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
        self.down = nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.max_pool2d(F.leaky_relu(self.body(x) + self.down(x), 0.1), 2)


class ResNetEncoder(nn.Module):
    """Single-encoder baselines on the 84x84 input, trained from scratch.
    resnet12: widths 64-160-320-640 (12.42 M); resnet18: torchvision layout without the classifier (11.18 M)."""

    def __init__(self, kind):
        super().__init__()
        if kind == "resnet12":
            self.net = nn.Sequential(ResBlock12(3, 64), ResBlock12(64, 160), ResBlock12(160, 320), ResBlock12(320, 640))
        else:
            import torchvision
            self.net = nn.Sequential(*list(torchvision.models.resnet18(weights=None).children())[:-2])

    def forward(self, x):
        return self.net(x).mean((2, 3))


class PreLNTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class AttentionPool1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):
        return (x * F.softmax(self.score(x), dim=1)).sum(dim=1)


class LiteFormer(nn.Module):
    """SignLiteFormer (ISLLiteFormer in the released code)."""

    def __init__(self, dim=192, depth=3, num_heads=4, dropout=0.1):
        super().__init__()
        chans, layers = [3, 48, 96, 144, dim], []
        for i, o in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU()]
        self.stem = nn.Sequential(*layers)
        self.pos_embed = nn.Parameter(torch.randn(1, 49, dim) * 0.02)
        self.blocks = nn.ModuleList([PreLNTransformerBlock(dim, num_heads, 2.0, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPool1D(dim)
        self.output_dim = dim

    def tokens(self, x):
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)

    def forward(self, x):
        return self.pool(self.tokens(x))


class ViTTiny(nn.Module):
    """ViT-Tiny from scratch without a convolutional stem: 16x16 patch embedding, 6 blocks,
    3 heads, class token (as ViTTinyScratch in the released code). Here it takes the 112x112
    input, which gives the same 7x7 token grid as SignLiteFormer; the released code used 224x224."""

    def __init__(self, dim=192, depth=6, num_heads=3, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, 16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 50, dim) * 0.02)
        self.blocks = nn.ModuleList([PreLNTransformerBlock(dim, num_heads, 2.0, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def _all(self, x):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1) + self.pos_embed
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)

    def tokens(self, x):
        return self._all(x)[:, 1:]

    def forward(self, x):
        return self._all(x)[:, 0]


# ----------------------------------------------------------------------------
# Prototypical network with the fusion variants
# ----------------------------------------------------------------------------
class ProtoModel(nn.Module):
    """Fusion variants (all Conv4 + SignLiteFormer, 128 shared channels):
      channel  : post-pooling channel gating (released baseline)
      stag     : pre-pooling gate of size 128x7x7 (proposed)
      nogate   : pre-pooling fusion with a fixed 0.5 / 0.5 mix
      spatial1 : pre-pooling gate of size 1x7x7 (one value per position)
      chanpre  : same projections as stag, gate computed after pooling
                 (128 values, the same at every position)
      stag5    : stag on the 5x5 grid (transformer map pooled 7x7 -> 5x5)
    Single encoders: conv4, liteformer, resnet12, resnet18, vittiny.
      score    : late fusion, a learned weighted sum of the Conv4 and SignLiteFormer logits
      *_vt     : the same fusion with ViT-Tiny as the transformer branch
    """

    def __init__(self, kind: str, shared_dim: int = 128, tau_init: float = 10.0, dropout: float = 0.2):
        super().__init__()
        vit_branch = kind.endswith("_vt") or kind == "vittiny"
        kind = kind[:-3] if kind.endswith("_vt") else kind
        self.r12 = kind.endswith("_r12")
        kind = kind[:-4] if self.r12 else kind
        self.kind = kind
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        if kind in ("conv4", "score") + DUAL:
            self.cnn = Conv4()
        if kind in ("liteformer", "vittiny", "score") + DUAL:
            self.tr = ViTTiny() if vit_branch else LiteFormer()
        if self.r12:
            assert kind in PRE_POOL and kind != "stag5", kind
            self.cnn = ResNetEncoder("resnet12")
        if kind == "score":
            self.score_w = nn.Parameter(torch.tensor(0.0))   # sigmoid(0) = 0.5
        if kind in ("resnet12", "resnet18"):
            self.cnn = ResNetEncoder(kind)
        if kind in PRE_POOL:
            def proj(c):
                return nn.Sequential(nn.Conv2d(c, shared_dim, 1, bias=False), nn.BatchNorm2d(shared_dim), nn.GELU(), nn.Dropout2d(dropout))
            self.proj_cnn, self.proj_tr = proj(640 if self.r12 else 64), proj(192)
            if kind in ("stag", "stag5"):
                self.gate = nn.Sequential(nn.Conv2d(2 * shared_dim, shared_dim, 1), nn.Sigmoid())
            elif kind == "spatial1":
                self.gate = nn.Sequential(nn.Conv2d(2 * shared_dim, 1, 1), nn.Sigmoid())
            elif kind == "chanpre":
                self.gate = nn.Sequential(nn.Linear(2 * shared_dim, shared_dim), nn.Sigmoid())
        elif kind == "channel":
            def proj(c):
                return nn.Sequential(nn.Linear(c, shared_dim), nn.LayerNorm(shared_dim), nn.GELU(), nn.Dropout(dropout))
            self.proj_cnn, self.proj_tr = proj(64), proj(192)
            self.gate = nn.Sequential(nn.Linear(2 * shared_dim, shared_dim), nn.Sigmoid())
        elif kind not in SINGLE:
            raise ValueError(kind)

    def features(self, x84, x112):
        """Projected branch features (B,128,H,W); H=W=1 for post-pooling fusion."""
        if self.kind == "channel":
            zc = self.proj_cnn(self.cnn(x84).float())
            zt = self.proj_tr(self.tr(x112).float())
            return zc[:, :, None, None], zt[:, :, None, None]
        fc = self.cnn.net(x84) if self.r12 else self.cnn.encoder(x84)
        ft = self.tr.tokens(x112).transpose(1, 2).reshape(x112.size(0), 192, 7, 7)
        if self.kind == "stag5":
            ft = F.adaptive_avg_pool2d(ft, 5)
        else:
            fc = F.interpolate(fc, size=(7, 7), mode="bilinear", align_corners=False)
        return self.proj_cnn(fc.float()), self.proj_tr(ft.float())

    def gate_values(self, zc, zt):
        """Learned gate, expanded to the shape of zc."""
        if self.kind == "nogate":
            return torch.full_like(zc, 0.5)
        if self.kind in ("channel", "chanpre"):
            pooled = torch.cat([zc.mean((2, 3)), zt.mean((2, 3))], dim=1)
            return self.gate(pooled)[:, :, None, None].expand_as(zc)
        return self.gate(torch.cat([zc, zt], dim=1)).expand_as(zc)

    @staticmethod
    def intervene(g, mode, gen=None):
        """Test-time replacements of the learned gate."""
        if mode == "learned":
            return g
        if mode == "mean_spatial":   # keep channel pattern, remove position pattern
            return g.mean((2, 3), keepdim=True).expand_as(g)
        if mode == "mean_channel":   # keep position pattern, remove channel pattern
            return g.mean(1, keepdim=True).expand_as(g)
        if mode == "const":          # one number per image
            return g.mean((1, 2, 3), keepdim=True).expand_as(g)
        if mode == "shuffle":        # same values, random positions
            b, c, h, w = g.shape
            perm = torch.stack([torch.randperm(h * w, generator=gen, device=g.device) for _ in range(b)])
            return g.flatten(2).gather(2, perm[:, None, :].expand(b, c, h * w)).reshape(b, c, h, w)
        if mode == "cnn_only":
            return torch.ones_like(g)
        if mode == "tr_only":
            return torch.zeros_like(g)
        raise ValueError(mode)

    def embed_from(self, zc, zt, g):
        fused = (g * zc + (1.0 - g) * zt).float()
        return F.normalize(fused.mean((2, 3)), p=2, dim=-1)

    def embed(self, x84, x112):
        if self.kind in ("conv4", "resnet12", "resnet18"):
            return F.normalize(self.cnn(x84).float(), p=2, dim=-1)
        if self.kind in ("liteformer", "vittiny"):
            return F.normalize(self.tr(x112).float(), p=2, dim=-1)
        if self.kind == "score":     # both branch embeddings side by side; mixed in logits()
            return torch.cat([F.normalize(self.cnn(x84).float(), p=2, dim=-1),
                              F.normalize(self.tr(x112).float(), p=2, dim=-1)], dim=1)
        zc, zt = self.features(x84, x112)
        return self.embed_from(zc, zt, self.gate_values(zc, zt))

    def embed_parts(self, x84, x112):
        """Fused, CNN-branch and transformer-branch embeddings (fusion models only)."""
        zc, zt = self.features(x84, x112)
        norm = lambda z: F.normalize(z.float().mean((2, 3)), p=2, dim=-1)
        return self.embed_from(zc, zt, self.gate_values(zc, zt)), norm(zc), norm(zt)

    def logits(self, zs, sy, zq, n_way):
        if self.kind == "score":
            w, out = torch.sigmoid(self.score_w), 0.0
            for part, weight in ((slice(0, 64), w), (slice(64, 256), 1.0 - w)):
                protos = F.normalize(torch.stack([zs[sy == c, part].mean(0) for c in range(n_way)]), p=2, dim=-1)
                out = out + weight * (zq[:, part] @ protos.T)
            return self.tau * out
        protos = F.normalize(torch.stack([zs[sy == c].mean(0) for c in range(n_way)]), p=2, dim=-1)
        return self.tau * zq @ protos.T


# ----------------------------------------------------------------------------
# Data, splits, episodes
# ----------------------------------------------------------------------------
class Data:
    def __init__(self, cache: str, device):
        d = np.load(cache)
        self.x84 = torch.from_numpy(d["x84"]).to(device)
        self.x112 = torch.from_numpy(d["x112"]).to(device)
        self.cls = [str(c) for c in d["cls"]]
        self.signer = [str(s) for s in d["signer"]]
        self.classes = sorted(set(self.cls))
        self.signers = sorted(set(self.signer))
        self.device = device

    def classmap(self, classes, signers):
        signers, cm = set(signers), {c: [] for c in classes}
        for i, (c, s) in enumerate(zip(self.cls, self.signer)):
            if c in cm and s in signers:
                cm[c].append(i)
        return cm

    def batch(self, idx, training):
        idx = torch.as_tensor(idx, device=self.device)
        return augment(self.x84[idx].float() / 255.0, training), augment(self.x112[idx].float() / 255.0, training)


def augment(x, training):
    if not training:
        return x
    b = x.size(0)
    bright = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    mean = x.mean(dim=(2, 3), keepdim=True)
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    return torch.clamp(((x - mean) * contrast + mean) * bright, 0.0, 1.0)


def sample_episode(sup_cm, qry_cm, n_way, k_shot, q_query, rng):
    """Same-signer pool when qry_cm is None, otherwise support and query pools differ."""
    if qry_cm is None:
        valid = [c for c, idx in sup_cm.items() if len(idx) >= k_shot + q_query]
    else:
        valid = sorted(c for c in sup_cm if len(sup_cm[c]) >= k_shot and len(qry_cm[c]) >= q_query)
    assert len(valid) >= n_way, f"only {len(valid)} classes for {n_way}-way"
    s_idx, s_y, q_idx, q_y = [], [], [], []
    for label, c in enumerate(rng.sample(valid, n_way)):
        if qry_cm is None:
            picked = rng.sample(sup_cm[c], k_shot + q_query)
            s, q = picked[:k_shot], picked[k_shot:]
        else:
            s, q = rng.sample(sup_cm[c], k_shot), rng.sample(qry_cm[c], q_query)
        s_idx += s
        q_idx += q
        s_y += [label] * k_shot
        q_y += [label] * q_query
    return s_idx, s_y, q_idx, q_y


def class_split(classes, split_seed, n_val, n_test):
    shuffled = list(classes)
    random.Random(split_seed).shuffle(shuffled)
    n_train = len(shuffled) - n_val - n_test
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def build_jobs(data: Data, dataset: str, split_seed: int, protocols):
    """Each job: one trained model. tests = list of (regime, support map, query map or None)."""
    S, C, jobs = data.signers, data.classes, []
    if dataset == "isl":
        tr_s, va_s, te_a, te_b = S[:4], S[4], S[4], S[5]       # train U1-4, val U5; simultaneous tests on U5, U6
        cs_test = S[5]
        sizes = [("23w", 3, [2, 3], 3), ("5w", 5, [5], 5)]       # (tag, train N, eval N, test classes)
        n_val_cls = 3
    else:
        tr_s, va_s, te_a, te_b = S[:3], S[3], S[3], S[4]       # train A-C, val D; simultaneous tests on D, E
        cs_test = S[4]
        sizes = [("all", 5, [2, 3, 5], 5)]
        n_val_cls = 5
    for tag, n_tr, n_ev, n_te in sizes:
        tr_c, va_c, te_c = class_split(C, split_seed, n_val_cls, n_te)
        if "cs" in protocols:
            jobs.append(dict(name=f"CS_{tag}", n_train=n_tr, n_eval=n_ev,
                             train=data.classmap(C, tr_s), val=data.classmap(C, [va_s]),
                             tests=[("unseen_signers", data.classmap(C, [cs_test]), None)]))
        if "uc" in protocols:
            jobs.append(dict(name=f"UC_{tag}", n_train=n_tr, n_eval=n_ev,
                             train=data.classmap(tr_c, S), val=data.classmap(va_c, S),
                             tests=[("unseen_classes", data.classmap(te_c, S), None)]))
        if "sim" in protocols:
            a, b = data.classmap(te_c, [te_a]), data.classmap(te_c, [te_b])
            # validation: unseen classes from the training signers only (no test signer is used)
            jobs.append(dict(name=f"SIM_{tag}", n_train=n_tr, n_eval=n_ev,
                             train=data.classmap(tr_c, tr_s), val=data.classmap(va_c, tr_s),
                             tests=[("sim_same", b, None), ("sim_cross_a_to_b", a, b), ("sim_cross_b_to_a", b, a)]))
    if "loso" in protocols:
        for i, te in enumerate(S):
            va = S[i - 1]                                      # validation signer: the previous one (cyclic)
            tr = [s for s in S if s not in (te, va)]
            jobs.append(dict(name=f"LOSO_{te}", n_train=5, n_eval=[3, 5],
                             train=data.classmap(C, tr), val=data.classmap(C, [va]),
                             tests=[("loso", data.classmap(C, [te]), None)]))
    return jobs


# ----------------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------------
def amp(device):
    return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model, data, episodes, n_way, modes, gen=None, gate_acc=None):
    """Returns {mode: [accuracy per episode]}. Branch features are computed once per episode."""
    model.eval()
    out = {m: [] for m in modes}
    for s_idx, s_y, q_idx, q_y in episodes:
        sy = torch.as_tensor(s_y, device=data.device)
        qy = torch.as_tensor(q_y, device=data.device)
        with amp(data.device):
            if model.kind in SINGLE:
                zs, zq = model.embed(*data.batch(s_idx, False)), model.embed(*data.batch(q_idx, False))
                out["learned"].append(float((model.logits(zs, sy, zq, n_way).argmax(1) == qy).float().mean()) * 100.0)
                continue
            zc_s, zt_s = model.features(*data.batch(s_idx, False))
            zc_q, zt_q = model.features(*data.batch(q_idx, False))
            g_s, g_q = model.gate_values(zc_s, zt_s), model.gate_values(zc_q, zt_q)
            if gate_acc is not None:
                gate_acc["sum"] += g_q.float().mean(1).sum(0).cpu().numpy()
                gate_acc["n"] += g_q.size(0)
            for m in modes:
                zs = model.embed_from(zc_s, zt_s, model.intervene(g_s, m, gen))
                zq = model.embed_from(zc_q, zt_q, model.intervene(g_q, m, gen))
                out[m].append(float((model.logits(zs, sy, zq, n_way).argmax(1) == qy).float().mean()) * 100.0)
    return out


def train(model, data, job, args, seed, log):
    device = data.device
    rng = random.Random(seed)
    opt_cls = torch.optim.AdamW if args.opt == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters) if args.cosine else None
    val_rng = random.Random(777_000 + seed)
    val_n = min(job["n_train"], len(job["val"]))     # ISL has only 3 validation classes
    val_eps = [sample_episode(job["val"], None, val_n, K_TRAIN, Q_QUERY, val_rng) for _ in range(args.val_episodes)]
    best_acc, best_state, best_iter, curve = -1.0, None, 0, []
    model.train()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        s_idx, s_y, q_idx, q_y = sample_episode(job["train"], None, job["n_train"], K_TRAIN, Q_QUERY, rng)
        sy = torch.as_tensor(s_y, device=device)
        qy = torch.as_tensor(q_y, device=device)
        with amp(device):
            if args.aux > 0 and model.kind in DUAL:
                # deep supervision: the fused embedding and each branch embedding get their own loss
                parts_s, parts_q = model.embed_parts(*data.batch(s_idx, True)), model.embed_parts(*data.batch(q_idx, True))
                losses = [F.cross_entropy(model.logits(a, sy, b, job["n_train"]), qy) for a, b in zip(parts_s, parts_q)]
                loss = losses[0] + args.aux * (losses[1] + losses[2])
            else:
                zs, zq = model.embed(*data.batch(s_idx, True)), model.embed(*data.batch(q_idx, True))
                loss = F.cross_entropy(model.logits(zs, sy, zq, job["n_train"]), qy)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if sched is not None:
            sched.step()
        if it % args.val_every == 0 or it == args.iters:
            acc = float(np.mean(evaluate(model, data, val_eps, val_n, ["learned"])["learned"]))
            model.train()
            curve.append([it, round(acc, 3), round(float(loss.item()), 4)])
            if args.select == "val" and acc >= best_acc:
                best_acc, best_iter = acc, it
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    if args.select == "val":
        model.load_state_dict(best_state)
    else:
        best_iter = args.iters
    log(f"    trained {args.iters} it in {time.time() - t0:.0f}s, selected it {best_iter}, val curve tail {curve[-3:]}")
    return curve, best_iter


def run_job(job, data, args, out_path: Path, log):
    set_seed(args.seed)
    model = ProtoModel(args.model).to(data.device)
    if args.gate_bias and model.kind in ("stag", "stag5", "spatial1", "chanpre", "channel"):
        nn.init.constant_(model.gate[0].bias, args.gate_bias)   # start with sigmoid(b) weight on the CNN branch
    n_params = sum(p.numel() for p in model.parameters())
    curve, best_iter = train(model, data, job, args, args.seed, log)
    modes = list(GATE_MODES) if model.kind in DUAL and args.interventions else ["learned"]
    gen = torch.Generator(device=data.device).manual_seed(args.seed)
    results, gate_maps = {}, {}
    for regime, sup_cm, qry_cm in job["tests"]:
        base = {"unseen_signers": 9100, "unseen_classes": 9300, "sim_same": 6100, "sim_cross_a_to_b": 6200,
                "sim_cross_b_to_a": 6300, "loso": 7100}[regime]
        k_list = [10] if regime == "loso" else K_LIST
        for n_way in job["n_eval"]:
            for k in k_list:
                # episodes depend only on (regime, split, seed, N, K): identical for every model
                rng = random.Random(base + args.seed * 31 + n_way * 17 + k * 7)
                eps = [sample_episode(sup_cm, qry_cm, n_way, k, Q_QUERY, rng) for _ in range(args.episodes)]
                acc = {"sum": np.zeros((7, 7)) if model.kind != "stag5" else np.zeros((5, 5)), "n": 0} \
                    if model.kind in ("stag", "spatial1", "stag5") and k == 10 else None
                res = evaluate(model, data, eps, n_way, modes, gen, acc)
                for m, v in res.items():
                    results[f"{regime}|{n_way}|{k}|{m}"] = [round(x, 4) for x in v]
                if acc is not None:
                    gate_maps[f"{regime}|{n_way}"] = (acc["sum"] / max(acc["n"], 1)).round(4).tolist()
    payload = dict(dataset=args.dataset, model=args.model, seed=args.seed, split_seed=args.split_seed, job=job["name"],
                   n_params=n_params, iters=args.iters, opt=args.opt, cosine=args.cosine, lr=args.lr, select=args.select,
                   selected_iter=best_iter, aux=args.aux, gate_bias=args.gate_bias, val_curve=curve, tau=float(model.tau.item()), episodes=args.episodes,
                   results=results, gate_maps=gate_maps)
    torch.save(model.state_dict(), out_path.with_suffix(".pt"))
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.rename(out_path)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", required=True, choices=["isl", "asl"])
    ap.add_argument("--model", required=True, choices=DUAL + SINGLE + VT_PAIR + R12_PAIR)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--opt", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--select", default="last", choices=["last", "val"])
    ap.add_argument("--val_every", type=int, default=100)
    ap.add_argument("--val_episodes", type=int, default=100)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--protocols", nargs="+", default=["cs", "uc", "sim"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--interventions", action="store_true")
    ap.add_argument("--aux", type=float, default=0.0, help="weight of the per-branch prototypical losses (0 = off)")
    ap.add_argument("--gate_bias", type=float, default=0.0, help="initial gate bias (0 = default init)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or f"{args.opt}{args.iters}{'cos' if args.cosine else ''}_{args.select}"
    out_dir = Path(args.out) / args.dataset / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    data = Data(args.cache, device)
    jobs = build_jobs(data, args.dataset, args.split_seed, args.protocols)
    log(f"{args.dataset} {args.model} seed {args.seed} split {args.split_seed} tag {tag}: {len(jobs)} jobs on {device}")
    for job in jobs:
        out_path = out_dir / f"{args.model}_seed{args.seed}_split{args.split_seed}_{job['name']}.json"
        if out_path.exists():
            log(f"  skip {job['name']} (done)")
            continue
        log(f"  job {job['name']}: train classes {len(job['train'])}, images {sum(map(len, job['train'].values()))}")
        res = run_job(job, data, args, out_path, log)
        summary = {}
        for key, v in res.items():
            regime, n, k, m = key.split("|")
            if m == "learned" and k == "10":
                summary[f"{regime} {n}w"] = round(float(np.mean(v)), 2)
        log(f"    10-shot: {summary}")
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED", flush=True)
        os._exit(1)
