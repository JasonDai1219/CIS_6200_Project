# ===== Result 2：k-hop 和 VT 的等算力结果合成一张图（只读结果文件，不用 GPU） =====
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
import glob
# 自动在 Google Drive 里找这两个文件（可以在不同文件夹）；找不到就让你上传
try:
    from google.colab import drive
    drive.mount('/content/drive')
    ROOTS = ['/content/drive/MyDrive', '.']
except Exception:
    ROOTS = ['.']

def find_file(name):
    hits = []
    for r in ROOTS:
        hits += glob.glob(os.path.join(r, '**', name), recursive=True)
    if hits:
        path = max(hits, key=os.path.getmtime)          # 有多个时用最新的
        print('读取：', path)
        return path
    from google.colab import files
    print(f'没找到 {name}，请上传：')
    return next(iter(files.upload()))

KH_PATH, VT_PATH = find_file('iso_compute_v3.csv'), find_file('iso_vt_K24_result.csv')
KH, VT = pd.read_csv(KH_PATH), pd.read_csv(VT_PATH)
OUT_DIR = os.path.dirname(os.path.abspath(KH_PATH))     # 图存到 k-hop 结果所在的文件夹
for name, df in [('iso_compute_v3.csv', KH), ('iso_vt_K24_result.csv', VT)]:
    assert {'group', 'meas_hops', 'pipeline_pick'} <= set(df.columns), f'{name} 的列不对：{list(df.columns)}'

def pick_group(df, prefix):
    s = df[df.group.astype(str).str.startswith(prefix)].dropna(subset=['meas_hops'])
    s = s.assign(pipeline_pick=s.pipeline_pick.astype(str).str.lower().isin(['true', '1']))
    assert len(s) and s.pipeline_pick.sum() == 1, f'{prefix} 组找不到唯一的框架挑选'
    return s

PANELS = [('k-hop (hop cap 32)', 32, [('Parallel\n(same FLOPs)', pick_group(KH, 'P2')), ('Serial\n(same depth)', pick_group(KH, 'S'))]),
          ('Variable tracking (hop cap 24)', 24, [('Parallel\n(same FLOPs)', pick_group(VT, 'P2')), ('Serial\n(same depth)', pick_group(VT, 'S'))])]

NAVY, GRAY, INK = '#13306F', '#A9A79F', '#3D3D3A'
fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
for ax, (title, cap, groups) in zip(axes, PANELS):
    for xi, (lab, s) in enumerate(groups):
        vals = s.meas_hops.astype(float).values; pk = float(s[s.pipeline_pick].meas_hops.iloc[0])
        # 同样数值的点横向错开，免得叠在一起
        xs = np.full(len(vals), float(xi))
        for v in np.unique(vals):
            idx = np.where(vals == v)[0]
            xs[idx] = xi + (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.07
        notpk = ~s.pipeline_pick.values
        ax.scatter(xs[notpk], vals[notpk], s=26, color=GRAY, zorder=2, label='other configs' if xi == 0 else None)
        ax.scatter(xs[~notpk], vals[~notpk], s=95, marker='D', color=NAVY, edgecolor='white', lw=1.2, zorder=3,
                   label='framework pick' if xi == 0 else None)
        rank = int((vals > pk).sum()) + 1
        ax.text(xi + 0.3, pk, f'rank {rank}/{len(vals)}', va='center', fontsize=9, color=NAVY, fontweight='bold')
    ax.set_xticks([0, 1], [g[0] for g in groups], fontsize=9.5)
    allv = np.concatenate([g[1].meas_hops.astype(float).values for g in groups])
    lo, hi = allv.min(), allv.max()
    ax.set_xlim(-0.5, 2.0); ax.set_ylim(lo - 1.5, cap + 2)
    ax.set_yticks([t for t in range(0, cap + 1, 5) if lo <= t <= hi])   # 只标数据范围内的刻度
    ax.spines['left'].set_bounds(lo, hi)
    ax.axhline(cap, color=GRAY, ls=':', lw=1); ax.text(1.98, cap + 0.4, f'cap {cap}', ha='right', fontsize=8, color=INK)
    ax.set_title(title, fontsize=11, color=INK)
    ax.grid(axis='y', alpha=0.25)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axes[0].set_ylabel('hops the trained model reaches')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc='upper center', ncol=2)
plt.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ['png', 'pdf']: plt.savefig(os.path.join(OUT_DIR, f'result2_report.{ext}'), dpi=300)
plt.show()
