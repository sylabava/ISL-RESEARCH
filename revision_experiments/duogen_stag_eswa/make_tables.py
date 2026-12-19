"""Write the LaTeX result tables of the paper from the finished runs.

Purpose : every number in the results tables comes from this script, so that no
          value is copied by hand.
Inputs  : argv[1] = runs directory, argv[2] = output directory for the .tex files,
          argv[3] (optional) = tag (default adamw3000cos_val)
Outputs : <out>/tab_main_<dataset>.tex, tab_paired.tex, tab_gate.tex, tab_pair2.tex (two other branch pairs),
          tab_splits.tex, tab_loso.tex, tab_occlusion.tex and numbers.txt (the same
          values as plain text, for checking the prose against).
Notes   : the trained model (seed) is the unit. A (model, seed) is used only if all
          cells of the split are present. Paired tests use the seeds both models share.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import duogen_exp as D
from aggregate import REGIMES, load

NAMES = {
    "stag": r"\textbf{DuoGen-STAG} (pre-pooling gate)", "chanpre": "Post-pooling gate, same projections",
    "channel": "Channel gating, linear projections", "nogate": "Pre-pooling, no gate (0.5/0.5)",
    "spatial1": r"Pre-pooling gate, one channel", "stag5": r"Pre-pooling gate, $5\times5$ grid",
    "score": "Score fusion", "conv4": "Conv4", "liteformer": "SignLiteFormer", "vittiny": "ViT-Tiny, no conv.\\ stem",
    "resnet12": "ResNet-12", "resnet18": "ResNet-18",
    "stag_vt": "Pre-pooling gate", "chanpre_vt": "Post-pooling gate", "nogate_vt": "Pre-pooling, no gate",
}
MAIN = ["stag", "chanpre", "channel", "nogate", "spatial1", "stag5", "score", "conv4", "liteformer", "vittiny", "resnet12", "resnet18"]
HEAD = {"unseen_signers": "Unseen signers", "unseen_classes": "Unseen classes", "sim_same": "Sim., same",
        "sim_cross_a_to_b": r"Sim., cross A$\to$B", "sim_cross_b_to_a": r"Sim., cross B$\to$A"}
DATASETS = {"isl": "ISL", "asl": "ASL"}


def seed_table(run_dir, split, mode="learned"):
    """{model: {seed: {regime: acc, 'overall': acc}}} for complete (model, seed) only."""
    cell = load(run_dir, split)
    full = max(len(c) for c in cell.values())
    out = defaultdict(dict)
    for (m, s, md), c in cell.items():
        if md != mode or len(c) < full:
            continue
        r = {rg: float(np.mean([v for (g, _, _), v in c.items() if g == rg])) for rg in REGIMES if any(g == rg for g, _, _ in c)}
        r["overall"] = float(np.mean(list(c.values())))
        out[m][s] = r
    return out


def ms(vals):
    v = np.asarray(vals, float)
    return f"{v.mean():.2f} $\\pm$ {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def paired(a, b, key):
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s][key] - b[s][key] for s in seeds])
    p = stats.ttest_1samp(d, 0.0).pvalue if len(d) >= 3 else float("nan")
    return d.mean(), p, len(d)


def holm(pvals):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return adj


def fmt_p(p):
    return "$<$0.001" if p < 0.0005 else format(p, ".3f")


def params(kind):
    return sum(p.numel() for p in D.ProtoModel(kind).parameters())


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else "adamw3000cos_val"
    out.mkdir(parents=True, exist_ok=True)
    txt = []
    tabs = {d: seed_table(runs / d / tag, 42) for d in DATASETS}

    # ---- main table per dataset
    cols = REGIMES + ["overall"]
    for d, t in tabs.items():
        lines = [r"\begin{tabular}{@{}lrccccccc@{}}", r"\toprule",
                 "Model & Params & " + " & ".join(HEAD[r] for r in REGIMES) + r" & Overall & Seeds \\", r"\midrule"]
        for m in MAIN:
            if m not in t:
                continue
            row = [ms([t[m][s][c] for s in t[m]]) for c in cols]
            lines.append(f"{NAMES[m]} & {params(m):,} & " + " & ".join(row) + f" & {len(t[m])} \\\\")
            if m in ("stag5", "score"):
                lines.append(r"\midrule")
            txt.append(f"main {d} {m}: " + " | ".join(row) + f" | seeds {len(t[m])}")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / f"tab_main_{d}.tex").write_text("\n".join(lines) + "\n")

    # ---- paired differences STAG minus reference
    lines = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
             "Dataset & DuoGen-STAG minus & " + " & ".join(HEAD[r] for r in REGIMES) + r" & Overall & Holm $p$ \\", r"\midrule"]
    rows = []
    for d, t in tabs.items():
        for ref in ("chanpre", "channel", "nogate", "conv4", "score", "resnet12"):
            if ref not in t:
                continue
            cells = []
            for c in cols:
                diff, p, n = paired(t["stag"], t[ref], c)
                cells.append(f"${diff:+.2f}$ ({fmt_p(p)})")
            rows.append((d, ref, n, cells, p))
    hp = holm([r[4] for r in rows])
    for i, (d, ref, n, cells, p) in enumerate(rows):
        lines.append(f"{DATASETS[d]} & {NAMES[ref]} ($n={n}$) & " + " & ".join(cells) + f" & {fmt_p(hp[i])} \\\\")
        txt.append(f"paired {d} stag-{ref} n={n}: " + " | ".join(cells) + f" | holm {hp[i]:.4f}")
        if i + 1 < len(rows) and rows[i + 1][0] != d:
            lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_paired.tex").write_text("\n".join(lines) + "\n")

    # ---- test-time gate replacements on STAG
    modes = [("mean_spatial", "Spatial mean (same value at every location)"), ("shuffle", "Locations shuffled"),
             ("mean_channel", "Channel mean (one value per location)"), ("cnn_only", "$G=1$ (CNN branch only)"),
             ("tr_only", "$G=0$ (transformer branch only)")]
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{ISL} & \multicolumn{2}{c}{ASL} \\",
             r"Gate used at test time & Overall & Cross-signer & Overall & Cross-signer \\", r"\midrule"]
    learned = {d: tabs[d]["stag"] for d in DATASETS}
    graw = []
    for mode, label in modes:
        for d in DATASETS:
            alt = seed_table(runs / d / tag, 42, mode)["stag"]
            seeds = sorted(set(alt) & set(learned[d]))
            graw.append(stats.ttest_1samp([alt[s]["overall"] - learned[d][s]["overall"] for s in seeds], 0.0).pvalue)
    gholm = iter(holm(graw))
    for mode, label in modes:
        cells = []
        for d in DATASETS:
            alt = seed_table(runs / d / tag, 42, mode)["stag"]
            seeds = sorted(set(alt) & set(learned[d]))
            dv = np.array([alt[s]["overall"] - learned[d][s]["overall"] for s in seeds])
            ov, pv = dv.mean(), next(gholm)
            cr = np.mean([(alt[s]["sim_cross_a_to_b"] + alt[s]["sim_cross_b_to_a"]
                           - learned[d][s]["sim_cross_a_to_b"] - learned[d][s]["sim_cross_b_to_a"]) / 2 for s in seeds])
            cells += [f"${ov:+.2f}$ ({'$<$0.001' if pv < 0.0005 else format(pv, '.3f')})", f"${cr:+.2f}$"]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        txt.append(f"gate {mode}: " + " | ".join(cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_gate.tex").write_text("\n".join(lines) + "\n")

    # ---- other branch pairs: Conv4 + ViT-Tiny, ResNet-12 + SignLiteFormer
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{ISL} & \multicolumn{2}{c}{ASL} \\",
             r"Fusion & Overall & Seeds & Overall & Seeds \\", r"\midrule"]
    pairs = [("vt", r"\texttt{Conv4} + ViT-Tiny"), ("r12", r"\texttt{ResNet-12} + SignLiteFormer")]
    for i, (suf, title) in enumerate(pairs):
        lines.append(r"\multicolumn{5}{@{}l}{\textit{" + title + r"}} \\")
        for base, label in (("stag", "Pre-pooling gate"), ("chanpre", "Post-pooling gate"), ("nogate", "Pre-pooling, no gate")):
            m = f"{base}_{suf}"
            cells = []
            for d in DATASETS:
                t = tabs[d].get(m, {})
                cells += [ms([t[s]["overall"] for s in t]) if t else "--", str(len(t))]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
            txt.append(f"pair {m}: " + " | ".join(cells))
        for ref, label in (("chanpre", "Pre-pooling minus post-pooling"), ("nogate", "Pre-pooling gate minus no gate")):
            cells = []
            for d in DATASETS:
                a_, b_ = tabs[d].get(f"stag_{suf}", {}), tabs[d].get(f"{ref}_{suf}", {})
                if len(set(a_) & set(b_)) >= 3:
                    diff, p, n = paired(a_, b_, "overall")
                    cells += [f"${diff:+.2f}$ ({'$<$0.001' if p < 0.0005 else format(p, '.3f')})", str(n)]
                else:
                    cells += ["--", str(len(set(a_) & set(b_)))]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
            txt.append(f"pair paired {suf} stag-{ref}: " + " | ".join(cells))
        lines.append(r"\midrule" if i < len(pairs) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_pair2.tex").write_text("\n".join(lines) + "\n")

    # ---- three class splits (regimes that depend on the class split)
    split_models = ["stag", "chanpre", "channel", "nogate", "conv4"]
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Dataset & Model & Split 1 & Split 2 & Split 3 & Mean of splits \\", r"\midrule"]
    for d in DATASETS:
        per_split = {sp: seed_table(runs / d / tag, sp) for sp in (42, 1, 2)}
        keys = ["unseen_classes", "sim_same", "sim_cross_a_to_b", "sim_cross_b_to_a"]
        for m in split_models:
            cells, means = [], []
            for sp in (42, 1, 2):
                t = per_split[sp].get(m, {})
                seeds = [s for s in (42, 100, 2024) if s in t]
                v = [np.mean([t[s][k] for k in keys]) for s in seeds]
                cells.append(ms(v) if v else "--")
                if v:
                    means.append(np.mean(v))
            lines.append(f"{DATASETS[d]} & {NAMES[m]} & " + " & ".join(cells) + f" & {np.mean(means):.2f} \\\\")
            txt.append(f"splits {d} {m}: " + " | ".join(cells) + f" | mean {np.mean(means):.2f}")
        lines.append(r"\midrule" if d == "isl" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_splits.tex").write_text("\n".join(lines) + "\n")

    # ---- LOSO
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{ISL, 6 folds} & \multicolumn{2}{c}{ASL, 5 folds} \\",
             r"Model & 3-way 10-shot & 5-way 10-shot & 3-way 10-shot & 5-way 10-shot \\", r"\midrule"]
    loso = {}
    for d in DATASETS:
        acc = defaultdict(lambda: defaultdict(list))        # (model, n) -> seed -> [fold acc]
        for f in sorted((runs / d / tag).glob("*_LOSO_*.json")):
            j = json.loads(f.read_text())
            for n in (3, 5):
                acc[(j["model"], n)][j["seed"]].append(float(np.mean(j["results"][f"loso|{n}|10|learned"])))
        loso[d] = acc
    n_folds = {"isl": 6, "asl": 5}
    for m in ("stag", "channel", "nogate", "conv4"):
        cells = []
        for d in DATASETS:
            for n in (3, 5):
                per_seed = [np.mean(v) for v in loso[d][(m, n)].values() if len(v) == n_folds[d]]
                cells.append(ms(per_seed) if per_seed else "--")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
        txt.append(f"loso {m}: " + " | ".join(cells) + f" | seeds {[len([v for v in loso[d][(m, 5)].values() if len(v) == n_folds[d]]) for d in DATASETS]}")
    for d in DATASETS:
        for ref in ("channel", "nogate", "conv4"):
            for n in (3, 5):
                a, b = loso[d][("stag", n)], loso[d][(ref, n)]
                seeds = [s for s in a if s in b and len(a[s]) == n_folds[d] and len(b[s]) == n_folds[d]]
                diffs = np.array([np.mean(a[s]) - np.mean(b[s]) for s in seeds])
                if len(diffs):
                    txt.append(f"loso diff {d} {n}w stag-{ref}: {diffs.mean():+.2f} per seed {np.round(diffs, 2).tolist()}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_loso.tex").write_text("\n".join(lines) + "\n")

    # ---- LOSO per held-out signer, 5-way 10-shot, mean +- sd over seeds
    folds = {"isl": [f"User_{i}" for i in range(1, 7)], "asl": list("ABCDE")}
    short = {"isl": [f"U{i}" for i in range(1, 7)], "asl": list("ABCDE")}
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule"]
    for d in DATASETS:
        per = defaultdict(lambda: defaultdict(dict))          # model -> fold -> seed -> acc
        for f in sorted((runs / d / tag).glob("*_LOSO_*.json")):
            j = json.loads(f.read_text())
            per[j["model"]][j["job"].replace("LOSO_", "")][j["seed"]] = float(np.mean(j["results"]["loso|5|10|learned"]))
        pad = " & " * (6 - len(folds[d]))
        lines.append(f"{DATASETS[d]} held-out signer & " + " & ".join(short[d]) + pad + r" & Mean \\")
        lines.append(r"\midrule")
        for m in ("stag", "channel", "nogate", "conv4"):
            cells = [ms(list(per[m][fo].values())) if per[m][fo] else "--" for fo in folds[d]]
            mean = np.mean([np.mean(list(per[m][fo].values())) for fo in folds[d]])
            lines.append(f"{NAMES[m]} & " + " & ".join(cells) + pad + f" & {mean:.2f} \\\\")
            txt.append(f"loso fold {d} {m}: " + " | ".join(cells) + f" | mean {mean:.2f}")
        wins = {ref: sum(np.mean(list(per["stag"][fo].values())) > np.mean(list(per[ref][fo].values())) for fo in folds[d])
                for ref in ("channel", "nogate", "conv4")}
        txt.append(f"loso fold wins {d} stag over: {wins} of {len(folds[d])}")
        lines.append(r"\midrule" if d == "isl" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_loso_folds.tex").write_text("\n".join(lines) + "\n")

    # ---- occlusion (gate_vs_hand.json + occlusion2.json, same episodes) and gate against the hand mask
    keys = ("clean", "hand_erased", "box_erased", "outline_only", "background_erased")
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Dataset & Model & Clean & Hand erased & Hand box erased & Hand shape only & Background erased \\", r"\midrule"]
    for d in DATASETS:
        f, f2 = runs / d / tag / "gate_vs_hand.json", runs / d / tag / "occlusion2.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        j2 = json.loads(f2.read_text()) if f2.exists() else {}
        for m in ("stag", "chanpre", "nogate", "conv4"):
            if m in j:
                src = {k: (j2[m] if m in j2 and k in j2[m][0] else j[m]) for k in keys}
                cells = [ms([r[k] for r in src[k]]) if k in src[k][0] else "--" for k in keys]
                lines.append(f"{DATASETS[d]} & {NAMES[m]} & " + " & ".join(cells) + r" \\")
                txt.append(f"occlusion {d} {m}: " + " | ".join(cells) + f" | seeds {len(j[m])}")
        if "stag" in j:
            txt.append(f"gate-vs-hand {d}: auroc {ms([r['gate_auroc'] for r in j['stag']])}, center prior "
                       f"{j['stag'][0]['center_prior_auroc']:.3f}, hand-bg {ms([r['gate_hand_minus_bg'] for r in j['stag']])}")
        lines.append(r"\midrule" if d == "isl" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_occlusion.tex").write_text("\n".join(lines) + "\n")

    # ---- benchmark: size, computation, CPU throughput (cost_cpu_m5.json, cost_ref_m5.json) and accuracy
    here = Path(__file__).resolve().parent
    cost = json.loads((here / "cost_cpu_m5.json").read_text())
    ref = json.loads((here / "cost_ref_m5.json").read_text())
    lines = [r"\begin{tabular}{@{}lrrrcc@{}}", r"\toprule",
             r"Model & Params (M) & GFLOPs & CPU img/s & ISL & ASL \\", r"\midrule"]
    for m in MAIN:
        c = cost[m]
        acc = [ms([tabs[d][m][s]["overall"] for s in tabs[d][m]]) if m in tabs[d] else "--" for d in DATASETS]
        lines.append(f"{NAMES[m]} & {c['params']/1e6:.2f} & {c['gflops']:.2f} & {c['fps_median']:.0f} & " + " & ".join(acc) + r" \\")
        txt.append(f"bench {m}: {c['params']} {c['gflops']:.4f} {c['fps_median']:.1f} | " + " | ".join(acc))
        if m in ("stag5", "score"):
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{@{}l}{\textit{Large backbones, $224\times224$ input, speed only}} \\")
    for k, lab in (("vit_base_patch16_224", "ViT-B/16"), ("swin_tiny_patch4_window7_224", "Swin-T")):
        c = ref[k]
        lines.append(f"{lab} & {c['params']/1e6:.2f} & {c['gflops']:.2f} & {c['fps_median']:.0f} & -- & -- \\\\")
        txt.append(f"bench {k}: {c['params']} {c['gflops']:.4f} {c['fps_median']:.1f}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_bench.tex").write_text("\n".join(lines) + "\n")

    (out / "numbers.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
