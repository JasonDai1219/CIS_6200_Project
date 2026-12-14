"""Ranking setups under a fixed budget (Section 4, Figure 1).

Without --train: list the candidates, the framework's estimate and its pick (no GPU).
With --train: train every candidate and report the rank of the framework's pick.

Examples:
  python scripts/budget.py --task khop --budget flops
  python scripts/budget.py --task vt --budget depth --train
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.framework import make_pattern, plan_budget  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="khop", choices=["khop", "vt"])
ap.add_argument("--budget", default="flops", choices=["flops", "depth"],
                help="flops: same FLOPs as 8 local layers with W=8 at N=1024; depth: 5 layers")
ap.add_argument("--train", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=30_000)
ap.add_argument("--out", default="runs")
a = ap.parse_args()

K = 32 if a.task == "khop" else 24  # VT does not train at 32 hops within 30,000 steps
plan = pd.DataFrame(plan_budget(a.budget, a.task, K))
print(plan[["L", "W", "g", "depth", "flops", "pred_hops", "pick"]].to_string(index=False))
p = plan[plan.pick].iloc[0]
print(f"\nframework's pick: {p.L}L W{p.W} + {p.g}G (estimated {p.pred_hops} hops)")

if a.train:
    from hybrid_hops.train import ResultCache  # imported here so that listing needs no torch setup
    cache = ResultCache(os.path.join(a.out, "runs.csv"))
    hops = []
    for _, c in plan.iterrows():
        r = cache.get_or_train(a.task, K, 4, int(c.W), make_pattern(int(c.L), int(c.g)), a.seed,
                               marker_everywhere=(a.task == "khop"), steps=a.steps)
        hops.append(int(r["hops"]))
    plan["meas_hops"] = hops
    plan.to_csv(os.path.join(a.out, f"budget_{a.task}_{a.budget}_s{a.seed}.csv"), index=False)
    pick = int(plan[plan.pick].meas_hops.iloc[0])
    rank = 1 + int((plan.meas_hops > pick).sum())
    print(plan[["L", "W", "g", "pred_hops", "meas_hops", "pick"]].to_string(index=False))
    print(f"\npick reaches {pick} hops; best reaches {plan.meas_hops.max()}; rank {rank} / {len(plan)}")
