import matplotlib.pyplot as plt, numpy as np
import os, glob, pandas as pd
# 读取放置实验结果那一格存下的 expE_placement_all.csv（在 Drive 里自动找）
try:
    from google.colab import drive; drive.mount('/content/drive'); roots = ['/content/drive/MyDrive', '.']
except Exception:
    roots = ['.']
hits = [p for r in roots for p in glob.glob(os.path.join(r, '**', 'expE_placement_all.csv'), recursive=True)]
assert hits, '没找到 expE_placement_all.csv：先运行放置实验 notebook 的"结果"那一格'
path = max(hits, key=os.path.getmtime); print('读取：', path)
R = pd.read_csv(path)
W = sorted(R.W.unique())
col = lambda c: {w: R[(R.W == w)][c].dropna().astype(int).tolist() for w in W}
top, inter, bot = col('top'), col('interleaved'), col('bottom')   # bottom 是下限（bottom_lower_bound 列）
assert R.loc[R.bottom.notna(), 'bottom_lower_bound'].astype(bool).all(), '有全局层在前的准确值，图例里的 lower bound 要改'
print(R.to_string(index=False))
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(4.6, 3.0))
series = [(top, '#13306F', 'o', 'global on top', -0.09, False),
          (inter, '#C2571A', 's', 'interleaved', 0.0, False),
          (bot, '#7A7A7A', '^', 'local on top', 0.09, True)]
for data, col, mk, lab, off, lb in series:
    for w in W:
        vals = data[w]; uniq, cnt = np.unique(vals, return_counts=True)
        for v, c in zip(uniq, cnt):
            x = np.log2(w) + off
            ax.scatter(x, v, s=36 if c == 1 else 66, marker=mk, facecolor='white' if lb else col,
                       edgecolor=col, linewidth=1.5, zorder=3)
            if lb: ax.annotate('', xy=(x, v + 0.7), xytext=(x, v + 0.15),
                               arrowprops=dict(arrowstyle='->', color=col, lw=1.1), zorder=2)
    ax.scatter([], [], marker=mk, facecolor='white' if lb else col, edgecolor=col, linewidth=1.5, label=lab)
ax.set_xticks(np.log2(W), [str(w) for w in W]); ax.set_xlabel('local window $W$  ($k=24$, $\\Delta=8$, 6 local layers)')
ax.set_ylabel('global layers needed'); ax.set_yticks(range(0, 11)); ax.set_ylim(0, 10.5)
ax.grid(axis='y', color='#E5E5E5', lw=0.8); ax.set_axisbelow(True)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc='upper right')
plt.tight_layout(); plt.savefig('placement3.pdf'); plt.savefig('placement3.png', dpi=200)
