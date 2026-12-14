"""Quick checks (CPU, seconds): python tests/test_framework.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_hops.data import khop_jumps, khop_sequences, labels_upto, vt_sequences  # noqa: E402
from hybrid_hops.framework import (cost_global, cost_local, local_H, plan_budget,  # noqa: E402
                                   predicted_g)

# Framework: the example in Section 3.3 / Appendix A.9 and the formula g = ceil(log2(k / H)).
assert local_H(8, 8, 4) == 12
for delta in [4, 8]:
    for k in [8, 12, 16, 24, 32]:
        for L in range(2, 9):
            for W in [4, 8, 16, 32, 64]:
                if W < delta:
                    continue
                r, h = W / delta, [0, 0, 1]
                for _ in range(2, L):
                    h.append(2 * h[-1] if h[-1] <= r else h[-1] + r)
                H = h[L]
                expect = 0 if H >= k else int(np.ceil(np.log2(k / H)))
                assert predicted_g(k, W, L, delta) == expect, (k, W, L, delta)

# Budgets: one global layer = 1.65 local layers (W = 8) at N = 1024; the picks in Figure 1.
assert abs(cost_global(1024) / cost_local(8) - 1.65) < 0.01
pick = lambda task, kind: next((r["L"], r["W"], r["g"]) for r in plan_budget(kind, task) if r["pick"])
assert pick("khop", "flops") == (6, 32, 1)
assert pick("khop", "depth") == (5, 16, 0)
assert pick("vt", "flops") == (6, 16, 1)
assert pick("vt", "depth") == (4, 8, 1)
assert len(plan_budget("flops", "khop")) == 18 and len(plan_budget("depth", "khop")) == 18
assert len(plan_budget("flops", "vt")) == 14 and len(plan_budget("depth", "vt")) == 14


# Labels agree with following the hops one by one.
def brute(x, p, k, find):
    for _ in range(k):
        p = find(x, p)
        if p < 0:
            return -100
    return x[p]


def find_khop(x, p):
    for q in range(p - 1, -1, -1):
        if x[q] == x[p]:
            return q + 1
    return -1


x = khop_sequences(2, 150, 4, np.random.default_rng(0))
Y = labels_upto(x, khop_jumps(x), 5)
assert all(brute(list(x[b]), q, k, find_khop) == Y[k - 1, b, q] for b in range(2) for q in range(150) for k in range(1, 6))
xv, jv = vt_sequences(2, 40, 2, np.random.default_rng(0))
Yv = labels_upto(xv, jv, 5)
for b in range(2):
    for q in range(1, 80, 2):
        pos = q
        for k in range(1, 6):
            pos = jv[b, pos] if pos >= 0 else -1
            assert Yv[k - 1, b, q] == (xv[b, pos] if pos >= 0 else -100)

print("all checks passed")
