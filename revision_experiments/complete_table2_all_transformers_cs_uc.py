r"""
Complete All Remaining Missing Entries in Table 2 (7 Additional Vision Transformers)
==================================================================================
Fills Unseen Signer (cross_signer, User_6, 20 classes) and Unseen Class (all 6 signers:
14/3/3 for N in {2, 3} and 12/3/5 for N = 5) across EVERY N in {2, 3, 5} x K in {1, 5, 10, 20}
with exact Mean, Std Dev, and 95% CI (3 seeds {42, 100, 2024} x 35 = 105 episodes/cell,
matching the exact multi-seed protocol of Table 1):

  1. isl_mobile_hybrid (0.51 M, 112x112, scratch)
  2. isl_liteformer    (1.32 M, 112x112, scratch)
  3. vit_tiny_scratch  (1.97 M, 224x224, scratch)
  4. vit_b_32          (87.46 M, 224x224, ImageNet-1K)
  5. swin_t            (27.52 M, 224x224, ImageNet-1K)
  6. swin_v2_t         (27.58 M, 224x224, ImageNet-1K)
  7. maxvit_t          (30.14 M, 224x224, ImageNet-1K)

(ViT-B/16 is already 100% complete across all 3 goals & N x K; all 8 Transformers are
 already 100% complete across all 3 Simultaneous regimes.)

Auto-resumes cleanly after every (Goal, Split, Backbone) group.
"""

import gc
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXP_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments")
OUT_DIR = EXP_DIR / "revision_outputs"
GIT_RES = Path(r"C:\Users\SYLA\Desktop\RESEARCH\GIT\revision_experiments\results")
DATA_ROOT = Path(r"C:\Users\SYLA\Desktop\RESEARCH\META1\data")
OUT_CSV = "table2_all_transformers_cs_uc_nk.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR))
import run_all_ijisa_revision_experiments as exp_mod
import benchmark_lightweight_transformers_isl as tr_mod
import run_simultaneous_all_transformers as sim_tr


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
    print(f"=== COMPLETING TABLE 2 (ALL 7 EXTRA TRANSFORMERS: UNSEEN SIGNER & UNSEEN CLASS) ON {device} ===", flush=True)

    seeds = [42, 100, 2024]
    k_list = [1, 5, 10, 20]
    k_train = 5
    q_query = 15
    eval_eps = 35  # 3 seeds x 35 = 105 episodes/cell (identical to Table 1 CS & UC!)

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

    def is_done(goal: str, split_tag: str, bb: str) -> bool:
        return any(r["Goal"] == goal and r["Split"] == split_tag and r["Backbone"] == bb for r in rows)

    # Build splits once
    (cs_tr, cs_tr_map), (_, _), (cs_te, cs_te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, "cross_signer", seed=42, n_test_classes=3
    )
    cs_tr_cm = exp_mod.build_classmap(cs_tr, cs_tr_map)
    cs_te_cm = exp_mod.build_classmap(cs_te, cs_te_map)

    (uc3_tr, uc3_tr_map), (_, _), (uc3_te, uc3_te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, "unseen_class", seed=42, n_test_classes=3
    )
    uc3_tr_cm = exp_mod.build_classmap(uc3_tr, uc3_tr_map)
    uc3_te_cm = exp_mod.build_classmap(uc3_te, uc3_te_map)

    (uc5_tr, uc5_tr_map), (_, _), (uc5_te, uc5_te_map) = exp_mod.build_protocol_splits(
        DATA_ROOT, "unseen_class", seed=42, n_test_classes=5
    )
    uc5_tr_cm = exp_mod.build_classmap(uc5_tr, uc5_tr_map)
    uc5_te_cm = exp_mod.build_classmap(uc5_te, uc5_te_map)

    stores = {
        112: exp_mod.FastImageStore(target_size=112),
        224: exp_mod.FastImageStore(target_size=224),
    }

    jobs = [
        ("cross_signer", "20cls_U6_23w", 3, [2, 3], cs_tr,  cs_tr_cm,  cs_te,  cs_te_cm,  8100),
        ("cross_signer", "20cls_U6_5w",  5, [5],    cs_tr,  cs_tr_cm,  cs_te,  cs_te_cm,  8200),
        ("unseen_class", "14/3/3",       3, [2, 3], uc3_tr, uc3_tr_cm, uc3_te, uc3_te_cm, 8300),
        ("unseen_class", "12/3/5",       5, [5],    uc5_tr, uc5_tr_cm, uc5_te, uc5_te_cm, 8400),
    ]

    for bb in models_order:
        for goal, split_tag, n_train, n_eval_list, tr_s, tr_cm, te_s, te_cm, seed_base in jobs:
            if is_done(goal, split_tag, bb):
                print(f"  [SKIP DONE] {bb:18s} | {goal:12s} | {split_tag}", flush=True)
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
                enc = sim_tr.apply_checkpointing(bb, enc)
                chunk = 64 if res == 112 else 25
                model = sim_tr.ChunkedProtoNet(enc, tau_init=10.0, chunk_size=chunk)

                model = sim_tr.train_transformer_protonet(
                    model, tr_s, tr_cm, stores[res], n_train, k_train, q_query, device,
                    lr_enc=lr_enc, meta_iters=200, seed=seed,
                )

                for n_w in n_eval_list:
                    for k_s in k_list:
                        rng = random.Random(seed_base + seed * 31 + n_w * 17 + k_s * 7)
                        eps = [exp_mod.sample_episode_indices(te_cm, n_w, k_s, q_query, rng) for _ in range(eval_eps)]
                        accs = sim_tr.eval_single_stream(model, te_s, stores[res], eps, n_w, device)
                        agg.setdefault((n_w, k_s), []).extend(accs)

                del model, enc
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for (n_w, k_s), vals in sorted(agg.items()):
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
            s_txt = ", ".join([f"K={k}:{np.mean(agg[(n_show, k)]):.2f}±{np.std(agg[(n_show, k)], ddof=1):.2f}%" for k in k_list])
            print(f"  [DONE] {bb:18s} | {goal:12s} | {split_tag:12s} ({n_show}w) | [{s_txt}] ({time.time()-t0:.1f}s)", flush=True)

    print(f"\nALL TABLE 2 MISSING CS & UC TRANSFORMER ENTRIES COMPLETED in {(time.time()-t_global)/60:.2f} min!", flush=True)
    print(f"Saved to: {OUT_DIR / OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
