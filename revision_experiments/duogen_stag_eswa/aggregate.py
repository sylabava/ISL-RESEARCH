"""Summarize duogen_exp.py results at the seed level.

Purpose : one number per (model, seed, regime) = mean over the 12 N-K cells of the
          mean episode accuracy; then mean and standard deviation over seeds.
          The trained model (seed) is the unit of replication, not the episode.
Inputs  : argv[1] = runs directory, argv[2] = dataset (isl|asl), argv[3] = tag,
          argv[4] (optional) = split seed (default 42)
Outputs : prints (a) accuracy per model and regime, (b) paired differences to a
          baseline per seed, (c) the effect of each test-time gate intervention.
          Writes <runs>/<dataset>/<tag>/summary_split<split>.csv
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REGIMES = ["unseen_signers", "unseen_classes", "sim_same", "sim_cross_a_to_b", "sim_cross_b_to_a"]


def load(run_dir: Path, split: int):
    """cell[(model, seed, mode)][(regime, N, K)] = mean episode accuracy."""
    cell = defaultdict(dict)
    for f in sorted(run_dir.glob(f"*_split{split}_*.json")):
        d = json.loads(f.read_text())
        if d["job"].startswith("LOSO"):
            continue
        for key, v in d["results"].items():
            regime, n, k, mode = key.split("|")
            cell[(d["model"], d["seed"], mode)][(regime, int(n), int(k))] = float(np.mean(v))
    return cell


def per_regime(cells: dict):
    out = {r: float(np.mean([v for (rg, _, _), v in cells.items() if rg == r])) for r in REGIMES
           if any(rg == r for rg, _, _ in cells)}
    out["overall"] = float(np.mean(list(cells.values())))
    out["n_cells"] = len(cells)
    return out


def main():
    run_dir = Path(sys.argv[1]) / sys.argv[2] / sys.argv[3]
    split = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    cell = load(run_dir, split)
    rows = [dict(model=m, seed=s, mode=mode, **per_regime(c)) for (m, s, mode), c in cell.items()]
    df = pd.DataFrame(rows)
    full = df["n_cells"].max()
    incomplete = df[df["n_cells"] < full]
    if len(incomplete):
        print(f"NOTE: {len(incomplete)} (model, seed, mode) rows are incomplete and are left out")
    df = df[df["n_cells"] == full]
    df.to_csv(run_dir / f"summary_split{split}.csv", index=False)
    cols = [c for c in REGIMES + ["overall"] if c in df]
    pd.set_option("display.width", 250)

    base = df[df["mode"] == "learned"]
    print(f"\n=== {sys.argv[2]} / {sys.argv[3]} / split {split}: mean over seeds (std over seeds), {full} cells ===")
    g = base.groupby("model")
    tab = g[cols].mean().round(2).astype(str) + " (" + g[cols].std().round(2).astype(str) + ")"
    tab["seeds"] = g["seed"].count()
    print(tab.sort_values("overall", ascending=False).to_string())

    for ref in ("channel", "conv4", "nogate", "chanpre"):
        if "stag" not in set(base["model"]) or ref not in set(base["model"]):
            continue
        a = base[base["model"] == "stag"].set_index("seed")[cols]
        b = base[base["model"] == ref].set_index("seed")[cols]
        diff = (a - b).dropna()
        print(f"\n--- stag minus {ref}, per seed (paired) ---")
        print(diff.round(2).to_string())
        if len(diff) >= 3:
            t = stats.ttest_1samp(diff, 0.0)
            print("mean    " + "  ".join(f"{c}: {diff[c].mean():+.2f} (p={p:.3f})" for c, p in zip(cols, t.pvalue)))

    print("\n=== test-time gate interventions: accuracy change vs the learned gate (mean over seeds) ===")
    for m in sorted(set(df["model"])):
        sub = df[df["model"] == m]
        if sub["mode"].nunique() < 2:
            continue
        ref = sub[sub["mode"] == "learned"].set_index("seed")[cols]
        lines = {}
        for mode in sorted(set(sub["mode"]) - {"learned"}):
            d = (sub[sub["mode"] == mode].set_index("seed")[cols] - ref).dropna()
            lines[mode] = d.mean().round(2)
        print(f"\n{m}")
        print(pd.DataFrame(lines).T.to_string())


if __name__ == "__main__":
    main()
