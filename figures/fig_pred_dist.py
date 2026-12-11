# ===== 附录图：held-out 预测误差分布（读 result1_pred_vs_meas.csv，不训练，CPU 即可）=====
import os, glob, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.ticker
try:
    from google.colab import drive; drive.mount('/content/drive'); roots = ['/content/drive/MyDrive', '.']
except Exception:
    roots = ['.']
hits = [p for r in roots for p in glob.glob(os.path.join(r, '**', 'result1_pred_vs_meas.csv'), recursive=True)]
assert hits, '没找到 result1_pred_vs_meas.csv：先在 grid_seeds notebook 里运行 Result 1 那一格'
path = max(hits, key=os.path.getmtime); print('读取：', path)
OUT_DIR = '.'   # 存在 Colab 当前文件夹（/content），在左边文件栏下载
R1 = pd.read_csv(path)
R1 = R1[R1.group.str.startswith('held-out')].copy()
R1['task'] = np.where(R1.group.str.contains('VT'), 'Variable tracking', 'k-hop')
bins = ['≤ −2', '−1', '0', '+1', '+2', '≥ +3', 'not\nlearned']
def binof(e):
    if e != e: return 'not\nlearned'
    e = int(round(e))
    return '≤ −2' if e <= -2 else '≥ +3' if e >= 3 else (f'+{e}' if e > 0 else ('0' if e == 0 else f'−{-e}'))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, task in zip(axes, ['k-hop', 'Variable tracking']):
    T = R1[R1.task == task]; n = len(T)
    C = float(np.round(T.meas.median()))
    print(f'{task}（held-out，{n} 个）：常数猜 {C:.0f}；完全对 框架 {(T.err == 0).mean():.0%} vs 常数 {((T.meas - C) == 0).mean():.0%}；'
          f'平均差几层 框架 {T.err.abs().mean():.2f} vs 常数 {(T.meas - C).abs().mean():.2f}；'
          f'多要 {(T.err > 0).mean():.0%} 少要 {(T.err < 0).mean():.0%} 没学会 {int(T.meas.isna().sum())}')
    ours = T.err.map(binof).value_counts().reindex(bins, fill_value=0) / n * 100
    base = (T.meas - C).map(binof).value_counts().reindex(bins, fill_value=0) / n * 100
    x = np.arange(len(bins)); w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, ours.values, w, color='#13306F', label='framework (before training)')
    b2 = ax.bar(x + w / 2 + 0.01, base.values, w, color='#B4B2A9', label='baseline: always guess the median measured $g$ (uses trained results)')
    for bars, vals, col in [(b1, ours.values, '#13306F'), (b2, base.values, '#6E6C66')]:
        for rect, v in zip(bars, vals):
            if v: ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f'{v:.0f}%', ha='center', fontsize=9, color=col)
    ax.axvspan(1.5, 2.5, color='#E8EEF9', zorder=0, lw=0)
    ax.set_xticks(x, bins, fontsize=10); ax.set_xlabel('measured − predicted global layers', fontsize=10.5)
    ax.set_title(f'{task} ({n} held-out results)', fontsize=11.5, color='#13306F')
    ax.grid(axis='y', alpha=0.25)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axes[0].set_ylabel('% of results', fontsize=11)
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
top = max(p.get_height() for a in axes for p in a.patches); axes[0].set_ylim(0, top * 1.15)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc='upper center', ncol=2)
plt.tight_layout(rect=(0, 0, 1, 0.9))
plt.savefig(os.path.join(OUT_DIR, 'result1_heldout.pdf')); plt.savefig(os.path.join(OUT_DIR, 'result1_heldout.png'), dpi=300); plt.show()
