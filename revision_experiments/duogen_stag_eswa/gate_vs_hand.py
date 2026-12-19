"""Does the STAG gate follow the hand? Do the models rely on the hand or on the background?

Purpose : (1) compare the learned gate map of each trained STAG model with hand
              masks from MediaPipe (independent of our models);
          (2) occlusion test for every model: accuracy on unseen signers when
              the hand is erased, and when everything except the hand is erased.
Inputs  : --cache, --hands (npz from hand_masks.py), --runs, --dataset, --tag,
          --seeds, --models
Outputs : prints the summary, writes <runs>/<dataset>/<tag>/gate_vs_hand.json
Notes   : only images in which MediaPipe found a hand are used. A 7x7 cell is a
          "hand cell" if at least half of it is inside the hand mask and a
          "background cell" if none of it is. Test signer: the unseen signer of
          the fixed split (ISL User_6, ASL E). Erased pixels are set to the
          mean color of the image.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import duogen_exp as D


def auroc(score, label):
    """Rank AUROC for one image; nan if a class is empty."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--hands", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=["stag", "channel", "conv4", "nogate", "chanpre", "spatial1"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--modes", nargs="+", default=["clean", "hand_erased", "background_erased"],
                    help="also: box_erased (bounding box of the hand, padded 6 px, erased), "
                         "outline_only (gray image, only the hand mask drawn: no pixel of the photo)")
    ap.add_argument("--out_name", default="gate_vs_hand.json")
    args = ap.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda")
    data = D.Data(args.cache, device)
    h = np.load(args.hands)
    mask112 = torch.from_numpy(h["mask112"]).to(device).float()[:, None]          # (N,1,112,112)
    det = h["det"].astype(bool)
    job = "CS_5w" if args.dataset == "isl" else "CS_all"
    test_signer = data.signers[-1]
    idx_all = [i for i, s in enumerate(data.signer) if s == test_signer and det[i]]
    cm = {c: [i for i in idx_all if data.cls[i] == c] for c in data.classes}
    cm = {c: v for c, v in cm.items() if len(v) >= 5 + D.Q_QUERY}
    print(f"{args.dataset}: test signer {test_signer}, {len(idx_all)} images with a detected hand, {len(cm)} classes")

    # center prior for comparison: negative distance from the grid centre
    yy, xx = np.mgrid[0:7, 0:7]
    center_prior = -np.hypot(yy - 3, xx - 3).ravel()

    def masked_batch(idx, mode):
        idx_t = torch.as_tensor(idx, device=device)
        x112 = data.x112[idx_t].float() / 255.0
        x84 = data.x84[idx_t].float() / 255.0
        if mode == "clean":
            return x84, x112
        m112 = mask112[idx_t]
        if mode == "outline_only":          # no photo content at all: tests what the erased shape alone gives
            x112 = 0.5 + 0.0 * x112 - 0.3 * m112
            return F.interpolate(x112, size=84, mode="bilinear", align_corners=False), x112
        if mode == "box_erased":            # padded bounding box: the hand outline is not visible
            rows, cols = m112.amax(3, keepdim=True), m112.amax(2, keepdim=True)
            ar = torch.arange(112, device=device)
            r0 = torch.where(rows > 0, ar.view(1, 1, 112, 1), 999).amin(2, keepdim=True) - 6
            r1 = torch.where(rows > 0, ar.view(1, 1, 112, 1), -1).amax(2, keepdim=True) + 6
            c0 = torch.where(cols > 0, ar.view(1, 1, 1, 112), 999).amin(3, keepdim=True) - 6
            c1 = torch.where(cols > 0, ar.view(1, 1, 1, 112), -1).amax(3, keepdim=True) + 6
            rr, cc = ar.view(1, 1, 112, 1), ar.view(1, 1, 1, 112)
            m112 = ((rr >= r0) & (rr <= r1) & (cc >= c0) & (cc <= c1)).float()
        if mode == "background_erased":     # keep a box around the hand, erase everything else
            keep = F.max_pool2d(m112, 25, stride=1, padding=12)
            m112 = 1.0 - keep
        m84 = F.interpolate(m112, size=84, mode="nearest")
        x112 = x112 * (1 - m112) + x112.mean((2, 3), keepdim=True) * m112
        x84 = x84 * (1 - m84) + x84.mean((2, 3), keepdim=True) * m84
        return x84, x112

    out = {}
    for model_name in args.models:
        rows = []
        for seed in args.seeds:
            ck = Path(args.runs) / args.dataset / args.tag / f"{model_name}_seed{seed}_split42_{job}.pt"
            if not ck.exists():
                continue
            model = D.ProtoModel(model_name).to(device)
            model.load_state_dict(torch.load(ck, map_location=device))
            model.eval()
            row = {"seed": seed}
            with torch.no_grad(), D.amp(device):
                # (1) gate against the hand mask
                if model_name in ("stag", "spatial1"):
                    diffs, aucs, aucs_center = [], [], []
                    for s in range(0, len(idx_all), 256):
                        idx = idx_all[s:s + 256]
                        zc, zt = model.features(*data.batch(idx, False))
                        g = model.gate_values(zc, zt).float().mean(1).cpu().numpy().reshape(len(idx), -1)
                        hand7 = F.avg_pool2d(mask112[torch.as_tensor(idx, device=device)], 16).cpu().numpy().reshape(len(idx), -1)
                        for gi, hi in zip(g, hand7):
                            lab = np.where(hi >= 0.5, 1, np.where(hi == 0, 0, -1))
                            if (lab == 1).any() and (lab == 0).any():
                                diffs.append(gi[lab == 1].mean() - gi[lab == 0].mean())
                                aucs.append(auroc(gi[lab >= 0], lab[lab >= 0]))
                                aucs_center.append(auroc(center_prior[lab >= 0], lab[lab >= 0]))
                    row.update(gate_hand_minus_bg=float(np.mean(diffs)), gate_auroc=float(np.nanmean(aucs)),
                               center_prior_auroc=float(np.nanmean(aucs_center)), n_images=len(diffs))
                # (2) occlusion
                rng = random.Random(4242 + seed)
                eps = [D.sample_episode(cm, None, 5, 5, D.Q_QUERY, rng) for _ in range(args.episodes)]
                for mode in args.modes:
                    accs = []
                    for s_idx, s_y, q_idx, q_y in eps:
                        sy, qy = torch.as_tensor(s_y, device=device), torch.as_tensor(q_y, device=device)
                        zs, zq = model.embed(*masked_batch(s_idx, mode)), model.embed(*masked_batch(q_idx, mode))
                        accs.append(float((model.logits(zs, sy, zq, 5).argmax(1) == qy).float().mean()) * 100)
                    row[mode] = float(np.mean(accs))
            rows.append(row)
        if rows:
            out[model_name] = rows
            keys = [k for k in rows[0] if k not in ("seed", "n_images")]
            print(f"{model_name:9s} ({len(rows)} seeds) " + "  ".join(
                f"{k}: {np.mean([r[k] for r in rows]):.3f} (sd {np.std([r[k] for r in rows], ddof=1) if len(rows) > 1 else 0:.3f})" for k in keys))
    (Path(args.runs) / args.dataset / args.tag / args.out_name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
