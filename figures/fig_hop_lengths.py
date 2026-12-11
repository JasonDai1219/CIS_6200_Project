# 跳距分布：直接用实验里的数据生成函数（k-hop: gen_seq_spread 默认设置；VT: gen_vt），不训练，CPU 即可
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

def gen_seq_spread(B, N, m, lo, rng):               # 和 cis6200_exp_CDE 里的 default 设置一致（hi=None, skew=0）
    x = np.zeros((B, N), dtype=np.int64)
    last = np.tile(-np.arange(1, m + 1)[::-1], (B, 1)).astype(np.int64) - rng.integers(0, m, size=(B, m))
    rows = np.arange(B)
    for p in range(N):
        eligible = (p - last) >= lo
        s = (rng.random((B, m)) * eligible).argmax(1)
        x[:, p] = s; last[rows, s] = p
    return x

def find_from_x(x):
    B, N = x.shape; m = int(x.max()) + 1
    last = np.full((B, m), -1, np.int64); prev = np.full((B, N), -1, np.int64); rows = np.arange(B)
    for p in range(N):
        s = x[:, p]; prev[:, p] = last[rows, s]; last[rows, s] = p
    return np.where(prev >= 0, prev + 1, -1)

def khop_hop_lengths(d, K=24, n=2000, seed=1):
    N = max(128, 2 * K * d + 64)
    x = gen_seq_spread(n, N, d, d // 2, np.random.default_rng(seed)); f = find_from_x(x)
    p = np.arange(N)[None, :]; ok = (f >= 0) & (p > 100)
    return (p - f + 1)[ok]                            # 一跳往回走的 token 数

def vt_hop_lengths(gbar=2, n=2000, M=80, seed=1):
    rng = np.random.default_rng(seed)
    gaps = rng.integers(1, 2 * gbar, size=(n, M))     # 和 gen_vt 一样：引用 1..2*gbar-1 条之前的赋值
    return (2 * gaps).ravel()                          # 每条赋值 2 个 token

panels = [('k-hop, $d=4$ (unseen setups)', khop_hop_lengths(4)),
          ('k-hop, $d=8$ (rule-building)', khop_hop_lengths(8)),
          ('VT ($\\Delta = 4$)', vt_hop_lengths())]
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, (title, h) in zip(axes, panels):
    vals, cnt = np.unique(h, return_counts=True); frac = cnt / cnt.sum() * 100
    cut = np.searchsorted(np.cumsum(frac), 99.5) + 1           # 只画到 99.5%，长尾在文字里说
    ax.bar(vals[:cut], frac[:cut], width=0.8, color='#13306F')
    top = frac[:cut].max(); ax.set_ylim(0, top * 1.22)
    mean = h.mean(); ax.axvline(mean, color='#C2571A', lw=1.5, ls='--')
    ax.text(mean, top * 1.1, f' mean {mean:.1f}', color='#C2571A', fontsize=9)
    ax.set_title(title, fontsize=10.5); ax.set_xlabel('tokens one hop crosses')
    ax.grid(axis='y', color='#E5E5E5', lw=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    print(f'{title}: mean {mean:.2f}, median {np.median(h):.0f}, min {h.min()}, 90% <= {np.percentile(h, 90):.0f}, '
          f'99% <= {np.percentile(h, 99):.0f}, max {h.max()}')
axes[0].set_ylabel('% of hops')
plt.tight_layout(); plt.savefig('hop_lengths.pdf'); plt.savefig('hop_lengths.png', dpi=200)
