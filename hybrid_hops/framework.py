"""The training-free framework (Section 3.3 of the report) and the fixed-budget candidates (Appendix A.5).

Same logic as `pattern_hops`, `predicted_gmin` and the candidate code in
cis6200_exp_CDE.ipynb and cis6200_iso_compute_v2.ipynb.
"""
import math

import numpy as np


def make_pattern(n_local, g, placement="top"):
    """Layer order from bottom to top: 'L' = local layer, 'G' = global layer."""
    if placement == "top":
        return "L" * n_local + "G" * g
    if placement == "bottom":
        return "G" * g + "L" * n_local
    if placement == "interleaved":  # local layers split into g + 1 blocks, global layers in between
        blocks = np.array_split(np.arange(n_local), g + 1)
        return "G".join("L" * len(b) for b in blocks)
    raise ValueError(placement)


def pattern_hops(pattern, W, delta):
    """Hops a position knows after the layers in `pattern` (bottom to top).

    Layer 1 only reads the previous token (0 hops), the next layer makes the first hop.
    A global layer doubles the hops known. A local layer doubles while the position it
    must read is inside the window (h <= r = W / delta), then adds r hops per layer.
    """
    r = W / delta
    r = 2 ** int(math.floor(math.log2(r))) if r >= 1 else 0
    h = 0
    for i, t in enumerate(pattern):
        if i == 0:
            continue
        if h == 0:
            h = 1 if (t == "G" or r >= 1) else 0
        elif t == "G":
            h = 2 * h
        else:
            h = h + min(h, r)
    return h


def local_H(L, W, delta):
    """H: hops reached by L local layers (Step 2)."""
    return pattern_hops("L" * L, W, delta)


def predicted_g(k, W, L, delta, placement="top", gmax=12):
    """Fewest global layers g with hops >= k (Step 3: g = ceil(log2(k / H)), 0 if H >= k)."""
    for g in range(1 if L == 0 else 0, gmax + 1):
        if pattern_hops(make_pattern(L, g, placement), W, delta) >= k:
            return g
    return None


def setup_hops(L, W, g, delta, cap=None):
    """The framework read the other way: hops a setup with L, W, g reaches (H * 2^g)."""
    h = pattern_hops(make_pattern(L, g, "top"), W, delta) if L + g > 0 else 0
    return min(h, cap) if cap else h


# ---------------- fixed-budget candidates (Appendix A.5) ----------------
WIDTH = 128
N_MAT = 3 * WIDTH * WIDTH + WIDTH * WIDTH + 2 * WIDTH * 4 * WIDTH  # matrix parameters in one block
WINDOWS = [4, 8, 16, 32]


def cost_local(W):
    return 2 * N_MAT + 4 * WIDTH * W


def cost_global(N):
    return 2 * N_MAT + 2 * WIDTH * N


def flops(L, W, g, N):
    """FLOPs per token."""
    return L * cost_local(W) + g * cost_global(N)


def candidate_filter(L, W, delta=4):
    """Candidate filter used in the original runs (kept so that the picks are the same)."""
    if L == 0:
        return True
    return W >= delta and L >= math.log2(W / delta) + 3


def candidates_same_depth(depth=5):
    out = []
    for g in range(0, depth):
        for W in (WINDOWS if g <= 3 else [8]):
            out.append((depth - g, W, g))
    out.append((0, 0, depth))
    return out


def candidates_same_flops(budget_local8=8, N=1024):
    """All (L, W, g) that cost about `budget_local8` local layers with W = 8, plus the all-global model."""
    B = budget_local8 * cost_local(8)
    out = set()
    for g in range(0, 10):
        for W in WINDOWS:
            L = int(math.floor((B - g * cost_global(N)) / cost_local(W) + 1e-9))
            if L < 0 or L + g < 1:
                continue
            out.add((L, W if L > 0 else 0, g))
    out = {c for c in out if not (c[0] == 1 and c[1] != 8)}
    out.add((0, 0, int(math.floor(B / cost_global(N)))))
    return sorted(out)


def plan_budget(kind, task, k_cap=None, delta=4):
    """Candidates of one budget with the framework's estimate and pick.

    kind: 'flops' (same FLOPs, N = 1024) or 'depth' (5 layers).
    The pick is the candidate with the most estimated hops; ties go to fewer global
    layers, then the smaller window, then fewer local layers.
    VT keeps only candidates with at least one global layer.
    """
    if k_cap is None:
        k_cap = 32 if task == "khop" else 24
    cands = candidates_same_flops(8, 1024) if kind == "flops" else candidates_same_depth(5)
    N = 1024 if kind == "flops" else 8192
    rows = []
    for L, W, g in cands:
        if task == "vt" and g < 1:
            continue
        rows.append(dict(L=L, W=W, g=g, depth=L + g, flops=flops(L, W, g, N),
                         pred_hops=setup_hops(L, W, g, delta, k_cap), kept=candidate_filter(L, W, delta)))
    kept = [r for r in rows if r["kept"]]
    best = max(r["pred_hops"] for r in kept)
    tied = sorted([r for r in kept if r["pred_hops"] == best], key=lambda r: (r["g"], r["W"], r["L"]))
    for r in rows:
        r["pred_best"] = r in tied
        r["pick"] = r is tied[0]
    return rows
