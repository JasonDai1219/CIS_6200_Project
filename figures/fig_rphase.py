# 数据来自 cis6200_grid_seeds.ipynb 第 31 格（k-hop，8 个局部层，W = 8，Δ = 4）
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
con = [0, 0, 1, 2, 4, 6, 8, 10, 12]      # 框架
got = [0, 0, 1, 2, 3, 3, 5, 5, 6]        # 训练出的完整模型（探针）
alone = 12                               # 局部层单独训练
layers = list(range(9)); r_start = 5     # 从第 5 层起框架每层只加 r
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(5.2, 3.3))
ax.axvspan(r_start - 0.5, 8.4, color='#FBE9E7', lw=0, zorder=0)
ax.text((r_start + 8) / 2, 15.2, 'add-$r$ phase', ha='center', fontsize=9.5, color='#B3261E')
ax.plot(layers, con, marker='o', color='#8F8E89', lw=2, label='framework')
ax.plot(layers, got, marker='s', color='#13306F', lw=2, label='trained model (probe)')
ax.axhline(alone, color='#13306F', ls=':', lw=1.4)
ax.text(0.1, alone - 1.2, f'local layers trained alone: {alone}', fontsize=9, color='#13306F')
ax.set_xticks(layers, ['emb'] + [f'L{j}' for j in range(1, 9)])
ax.set_xlabel('after local layer'); ax.set_ylabel('hops known'); ax.set_ylim(0, 16.5); ax.set_xlim(-0.3, 8.5)
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9, loc='upper left')
for s in ['top', 'right']: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('rphase.pdf'); plt.savefig('rphase.png', dpi=200)
