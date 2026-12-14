"""Train one model and report how many hops it reaches.

Example:
  python scripts/train_one.py --task khop --K 24 --delta 4 --L 8 --W 8 --g 2
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.framework import make_pattern  # noqa: E402
from hybrid_hops.train import DEVICE, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="khop", choices=["khop", "vt"])
ap.add_argument("--K", type=int, default=24, help="largest hop count")
ap.add_argument("--delta", type=int, default=4, help="average hop length (VT: must be even)")
ap.add_argument("--L", type=int, default=8)
ap.add_argument("--W", type=int, default=8)
ap.add_argument("--g", type=int, default=2)
ap.add_argument("--placement", default="top", choices=["top", "interleaved", "bottom"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=30_000)
ap.add_argument("--marker-everywhere", action="store_true", help="as in the k-hop fixed-budget runs")
ap.add_argument("--pool-size", type=int, default=60_000, help="training pool; smaller is faster to build")
ap.add_argument("--save-model", default=None, help="path to save the trained weights")
a = ap.parse_args()

pattern = make_pattern(a.L, a.g, a.placement)
print(f"device: {DEVICE}   task: {a.task}   pattern: {pattern}   W={a.W}")
r = train(a.task, a.K, a.delta, a.W, pattern, a.seed, steps=a.steps,
          marker_everywhere=a.marker_everywhere, pool_size=a.pool_size, save_model=a.save_model)
accs = json.loads(r["acc_by_k"])
print("accuracy by hop count:", " ".join(f"{k}:{acc:.2f}" for k, acc in enumerate(accs, 1)))
print(f"solves 1..k with >= 90% up to k = {r['max_k']} (of {a.K});  steps {r['steps']},  {r['minutes']} min")
