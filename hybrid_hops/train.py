"""Training, evaluation, a result cache, and the search for the fewest global layers.

Training (Appendix A.1): cross-entropy on every position's answer; AdamW (lr 1e-3, betas
0.9/0.98, weight decay 0.01), 300 warm-up steps and cosine decay to 10%; batch 64; up to
30,000 steps; stop early once accuracy at k = K is >= 99%.
Solving (Appendix A.2): accuracy >= 90% at every hop count 1..K on 512 fixed sequences.
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Task
from .framework import make_pattern, predicted_g
from .model import HybridTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()

_TASKS = {}


def get_task(task, K, delta, pool_size=60_000):
    key = (task, K, delta, pool_size)
    if key not in _TASKS:
        t = time.time()
        _TASKS[key] = Task(task, K, delta, DEVICE, pool_size)
        print(f"  (data for {task}, K={K}, delta={delta}: {time.time() - t:.0f}s, built once)")
    return _TASKS[key]


@torch.no_grad()
def evaluate(model, data, ks=None):
    model.eval()
    accs = []
    for k in (ks or range(1, data.K + 1)):
        x, y = data.eval_inputs(k)
        correct = total = 0
        for s in range(0, len(x), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                pred = model(x[s:s + 128]).argmax(-1)
            ok = y[s:s + 128] != -100
            correct += ((pred == y[s:s + 128]) & ok).sum().item()
            total += ok.sum().item()
        accs.append(correct / max(total, 1))
    model.train()
    return accs


def max_k_of(accs, thresh=0.9):
    """Largest k such that every hop count 1..k has accuracy >= thresh."""
    m = 0
    for a in accs:
        if a < thresh:
            break
        m += 1
    return m


def train(task, K, delta, W, pattern, seed=0, steps=30_000, batch=64, lr=1e-3, eval_every=500,
          marker_everywhere=False, pool_size=60_000, verbose=True, save_model=None):
    if "L" not in pattern:
        W = 0
    data = get_task(task, K, delta, pool_size)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridTransformer(data.vocab, pattern, W, marker_everywhere=marker_everywhere).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    t0, step = time.time(), 0
    for step in range(1, steps + 1):
        x, y = data.batch(batch, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, data.vocab), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            a = evaluate(model, data, [K])[0]
            if verbose and step % 5000 == 0:
                print(f"    step {step:5d}  loss {loss.item():.3f}  acc@{K} {a:.3f}")
            if a >= 0.99:
                break
    accs = evaluate(model, data)
    if save_model:
        os.makedirs(os.path.dirname(save_model) or ".", exist_ok=True)
        torch.save(model.state_dict(), save_model)
    return dict(task=task, K=K, delta=delta, W=W, pattern=pattern, n_local=pattern.count("L"),
                n_global=pattern.count("G"), seed=seed, marker_everywhere=marker_everywhere,
                max_k=max_k_of(accs),
                hops=max([k for k, a in enumerate(accs, 1) if a >= 0.9], default=0),
                acc_K=accs[-1], acc_by_k=json.dumps([round(a, 4) for a in accs]),
                steps=step, minutes=round((time.time() - t0) / 60, 2))


class ResultCache:
    """Results stored in a CSV; a setup that is already there is read instead of trained again."""

    KEY = ["task", "K", "delta", "W", "pattern", "seed", "marker_everywhere"]

    def __init__(self, path):
        self.path = path

    def lookup(self, **key):
        if not os.path.exists(self.path):
            return None
        df = pd.read_csv(self.path)
        for c in self.KEY:
            df = df[df[c].astype(str) == str(key[c])]
        return df.iloc[-1].to_dict() if len(df) else None

    def get_or_train(self, task, K, delta, W, pattern, seed=0, marker_everywhere=False, **kw):
        if "L" not in pattern:
            W = 0
        key = dict(task=task, K=K, delta=delta, W=W, pattern=pattern, seed=seed, marker_everywhere=marker_everywhere)
        r = self.lookup(**key)
        if r is not None:
            return r
        r = train(task, K, delta, W, pattern, seed, marker_everywhere=marker_everywhere, **kw)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        pd.DataFrame([r]).to_csv(self.path, mode="a", header=not os.path.exists(self.path), index=False)
        print(f"    {pattern:>14s} W={W:<3d} seed={seed}  max_k={r['max_k']:>2d}/{K}  "
              f"acc@{K}={r['acc_K']:.3f}  steps={r['steps']}  {r['minutes']:.1f} min")
        return r


def find_g(cache, task, K, delta, W, L, seed=0, extra=4, placement="top", **kw):
    """Measured g (Appendix A.2): start at the prediction; if solved, go down until it is not;
    otherwise go up to prediction + `extra`. Returns (predicted g, measured g or None)."""
    pred = predicted_g(K, W, L, delta, placement)
    floor = 1 if L == 0 else 0
    solved = lambda g: int(cache.get_or_train(task, K, delta, W, make_pattern(L, g, placement), seed, **kw)["max_k"]) >= K
    g = max(pred, floor)
    if solved(g):
        while g > floor and solved(g - 1):
            g -= 1
        return pred, g
    for g in range(pred + 1, pred + extra + 1):
        if solved(g):
            return pred, g
    return pred, None
