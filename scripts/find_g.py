"""Measure the fewest global layers for one setup and compare with the prediction.

Example:
  python scripts/find_g.py --task khop --K 24 --delta 4 --L 8 --W 8
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.train import ResultCache, find_g  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="khop", choices=["khop", "vt"])
ap.add_argument("--K", type=int, default=24)
ap.add_argument("--delta", type=int, default=4)
ap.add_argument("--L", type=int, default=8)
ap.add_argument("--W", type=int, default=8)
ap.add_argument("--placement", default="top", choices=["top", "interleaved", "bottom"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=30_000)
ap.add_argument("--out", default="runs/runs.csv", help="result cache (finished runs are not trained again)")
a = ap.parse_args()

cache = ResultCache(a.out)
pred, meas = find_g(cache, a.task, a.K, a.delta, a.W, a.L, a.seed, placement=a.placement, steps=a.steps)
print(f"predicted g = {pred}   measured g = {meas if meas is not None else 'not learned (up to prediction + 4)'}")
