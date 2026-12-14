"""Predict the number of global layers before training (no GPU, no training).

Examples:
  python scripts/predict.py --k 24 --delta 4 --W 8 --L 8
  python scripts/predict.py --grid          # the unseen setups of Section 4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.framework import local_H, predicted_g  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=24, help="hop count to reach")
ap.add_argument("--delta", type=int, default=4, help="average hop length in tokens")
ap.add_argument("--W", type=int, default=8, help="local window")
ap.add_argument("--L", type=int, default=8, help="number of local layers")
ap.add_argument("--placement", default="top", choices=["top", "interleaved", "bottom"])
ap.add_argument("--grid", action="store_true", help="print the unseen-setup grid (k=24, delta=4)")
a = ap.parse_args()

if a.grid:
    print(f"{'L':>3} {'W':>4} {'r':>5} {'H':>4} {'g':>3}")
    for L in [4, 6, 8]:
        for W in [4, 8, 16, 32]:
            print(f"{L:>3} {W:>4} {W / 4:>5.1f} {local_H(L, W, 4):>4} {predicted_g(24, W, L, 4):>3}")
else:
    H = local_H(a.L, a.W, a.delta)
    g = predicted_g(a.k, a.W, a.L, a.delta, a.placement)
    print(f"k={a.k}  delta={a.delta}  W={a.W}  L={a.L}  r=W/delta={a.W / a.delta:g}")
    print(f"H (hops reached by the local layers) = {H}")
    print(f"predicted number of global layers g = {g}  ({a.placement})")
