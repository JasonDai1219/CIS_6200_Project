"""k-hop and variable tracking (VT) data, as in cis6200_exp_CDE.ipynb and cis6200_grid_seeds.ipynb.

Training batches are drawn from a fixed pool of sequences (seed 999); evaluation uses
512 fixed sequences (seed 12345). The hop count of each training sequence is drawn with
probability proportional to the hop count, and is given by a marker token at the start.
"""
import numpy as np

POOL_SEED, EVAL_SEED, EVAL_N = 999, 12345, 512


def hop_probs(K):
    p = np.arange(1, K + 1, dtype=float)
    return p / p.sum()


# ------------------------------- k-hop -------------------------------
def khop_seq_len(K, d):
    return max(128, 2 * K * d + 64)


def khop_sequences(B, N, d, rng):
    """d symbols; a symbol does not appear again within d // 2 positions (average gap d)."""
    m, lo = d, d // 2
    x = np.zeros((B, N), dtype=np.int64)
    last = np.tile(-np.arange(1, m + 1)[::-1], (B, 1)).astype(np.int64)
    last = last - rng.integers(0, m, size=(B, m))
    rows = np.arange(B)
    for p in range(N):
        eligible = (p - last) >= lo
        s = (rng.random((B, m)) * eligible).argmax(1)
        x[:, p] = s
        last[rows, s] = p
    return x


def khop_jumps(x):
    """jump[p] = position right after the previous occurrence of x[p]; -1 if none."""
    B, N = x.shape
    m = int(x.max()) + 1
    last = np.full((B, m), -1, dtype=np.int64)
    prev = np.full((B, N), -1, dtype=np.int64)
    rows = np.arange(B)
    for p in range(N):
        s = x[:, p]
        prev[:, p] = last[rows, s]
        last[rows, s] = p
    return np.where(prev >= 0, prev + 1, -1)


# ------------------------------- VT -------------------------------
V_NAMES = 256
ROOT = V_NAMES        # token used by the first statements
VT_BASE = V_NAMES + 1  # hop-count markers start here


def vt_statements(K, gbar):
    return K * gbar + 32


def vt_sequences(n, M, gbar, rng):
    """M statements 'name = rhs' (2 tokens each); rhs was defined 1 .. 2*gbar-1 statements earlier.
    Returns tokens x and jump: from a right-hand side to the right-hand side of its definition."""
    names = np.argsort(rng.random((n, V_NAMES)), axis=1)[:, :M]
    gaps = rng.integers(1, 2 * gbar, size=(n, M))
    t = np.arange(M)[None, :]
    tgt = t - gaps
    rows = np.arange(n)[:, None]
    rhs = np.where(tgt >= 0, names[rows, np.clip(tgt, 0, None)], ROOT)
    x = np.empty((n, 2 * M), np.int64)
    x[:, 0::2] = names
    x[:, 1::2] = rhs
    jmp = np.full((n, 2 * M), -1, np.int64)
    jmp[:, 1::2] = np.where(tgt >= 0, 2 * tgt + 1, -1)
    return x, jmp


# ------------------------------- shared -------------------------------
def labels_upto(x, jump, K):
    """Labels for every hop count 1..K: array (K, B, N), -100 where undefined."""
    B, N = x.shape
    out = np.full((K, B, N), -100, dtype=np.int64)
    pos = np.tile(np.arange(N), (B, 1))
    for j in range(K):
        ok = pos >= 0
        pos = np.where(ok, np.take_along_axis(jump, np.where(ok, pos, 0), 1), -1)
        out[j] = np.where(pos >= 0, np.take_along_axis(x, np.where(pos >= 0, pos, 0), 1), -100)
    return out


class Task:
    """One task setting: task in {'khop', 'vt'}, K = largest hop count, delta = average hop length."""

    def __init__(self, task, K, delta, device, pool_size=60_000):
        import torch
        assert task in ("khop", "vt")
        self.task, self.K, self.delta, self.device = task, K, delta, device
        if task == "khop":
            self.N = khop_seq_len(K, delta)
            self.marker0 = delta
            self.vocab = delta + K
            rng = np.random.default_rng(POOL_SEED)
            xs = [khop_sequences(min(10_000, pool_size - s), self.N, delta, rng) for s in range(0, pool_size, 10_000)]
            x = np.concatenate(xs)
            j = khop_jumps(x)
            ex = khop_sequences(EVAL_N, self.N, delta, np.random.default_rng(EVAL_SEED))
            ej = khop_jumps(ex)
        else:
            assert delta % 2 == 0, "VT: delta = 2 * average statement gap"
            gbar = delta // 2
            M = vt_statements(K, gbar)
            self.N = 2 * M
            self.marker0 = VT_BASE
            self.vocab = VT_BASE + K
            x, j = vt_sequences(pool_size, M, gbar, np.random.default_rng(POOL_SEED))
            ex, ej = vt_sequences(EVAL_N, M, gbar, np.random.default_rng(EVAL_SEED))
        self.px, self.pj = torch.from_numpy(x).to(device), torch.from_numpy(j).to(device)
        self.ex = torch.from_numpy(ex).to(device)
        self.ey = torch.from_numpy(labels_upto(ex, ej, K)).to(device)
        self.p = hop_probs(K)

    def batch(self, B, rng):
        import torch
        dev = self.device
        idx = torch.from_numpy(rng.integers(0, len(self.px), size=B)).to(dev)
        ks = torch.from_numpy(rng.choice(np.arange(1, self.K + 1), size=B, p=self.p)).to(dev)
        xb, jb = self.px[idx], self.pj[idx]
        pos = torch.arange(self.N, device=dev).expand(B, self.N).clone()
        y = torch.full_like(xb, -100)
        for a in range(1, self.K + 1):
            pos = torch.where(pos >= 0, jb.gather(1, pos.clamp(min=0)), torch.full_like(pos, -1))
            lab = torch.where(pos >= 0, xb.gather(1, pos.clamp(min=0)), torch.full_like(pos, -100))
            y = torch.where((ks == a)[:, None], lab, y)
        xin = torch.cat([(self.marker0 + ks - 1)[:, None], xb], 1)
        yin = torch.cat([torch.full((B, 1), -100, device=dev), y], 1)
        return xin, yin

    def eval_inputs(self, k):
        import torch
        n = len(self.ex)
        x = torch.cat([torch.full((n, 1), self.marker0 + k - 1, device=self.device), self.ex], 1)
        y = torch.cat([torch.full((n, 1), -100, device=self.device), self.ey[k - 1]], 1)
        return x, y
