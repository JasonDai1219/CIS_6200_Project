"""Prediction accuracy on the unseen setups (Section 4, Table 1).

Grid: k = 24, delta = 4, L in {4, 6, 8}, W in {4, 8, 16, 32}. For every setup and seed the
measured g is searched (Appendix A.2) and compared with the prediction. The baseline always
guesses the median measured g.

Examples:
  python scripts/heldout.py --task khop --seeds 0 1 2      # trains (GPU recommended)
  python scripts/heldout.py --summary runs/heldout_khop.csv # only prints the table
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.train import ResultCache, find_g  # noqa: E402


def summarize(df):
    meas = pd.to_numeric(df.meas_g, errors="coerce")
    learned = meas.notna()
    err = (meas - df.pred_g)[learned]
    guess = float(np.round(meas[learned].median()))
    n = len(df)
    print(f"setups: {n}   not learned: {int((~learned).sum())}")
    print(f"exact:       framework {(err == 0).sum() / n:.0%}   baseline (always {guess:g}) {(meas[learned] == guess).sum() / n:.0%}")
    print(f"avg. error:  framework {err.abs().mean():.2f}   baseline {(meas[learned] - guess).abs().mean():.2f}   (learned setups)")
    print(f"needs more:  {(err > 0).mean():.0%}   needs fewer: {(err < 0).mean():.0%}   (learned setups)")


ap = argparse.ArgumentParser()
ap.add_argument("--task", default="khop", choices=["khop", "vt"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=30_000)
ap.add_argument("--out", default="runs")
ap.add_argument("--summary", default=None, help="CSV of (task, seed, L, W, pred_g, meas_g) to summarize")
a = ap.parse_args()

if a.summary:
    summarize(pd.read_csv(a.summary))
    sys.exit()

cache = ResultCache(os.path.join(a.out, "runs.csv"))
out_csv = os.path.join(a.out, f"heldout_{a.task}.csv")
rows = []
for seed in a.seeds:
    for L in [4, 6, 8]:
        for W in [4, 8, 16, 32]:
            print(f"[{a.task}] seed {seed}: L={L}, W={W}")
            pred, meas = find_g(cache, a.task, 24, 4, W, L, seed, steps=a.steps)
            print(f"  predicted {pred}, measured {meas}")
            rows.append(dict(task=a.task, seed=seed, L=L, W=W, pred_g=pred, meas_g=meas))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
summarize(pd.DataFrame(rows))
