import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
W = np.array([8, 16, 32, 64]); x = np.log2(W)
data = {'4 local layers': ([5, 4, 4, 4], [3, 3, 3, 3], '#C2571A', '^'),
        '8 local layers': ([5, 2, 1, 0], [2, 1, 1, 0], '#13306F', 'o')}
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(4.4, 2.9))
for lab, (meas, pred, col, mk) in data.items():
    ax.plot(x, meas, color=col, lw=2, marker=mk, ms=7, mec='white', mew=1.5, label=f'{lab}: measured', zorder=3)
    ax.plot(x, pred, color=col, lw=1.3, ls='--', alpha=0.8, label=f'{lab}: framework', zorder=2)
ax.set_xticks(x, [str(w) for w in W]); ax.set_xlabel('local window $W$  ($\\Delta = 8$)')
ax.set_ylabel('global layers needed'); ax.set_yticks(range(0, 7)); ax.set_ylim(-0.3, 6.5)
ax.grid(axis='y', color='#E5E5E5', lw=0.8); ax.set_axisbelow(True)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=1)
plt.tight_layout(); plt.savefig('local_phases.pdf'); plt.savefig('local_phases.png', dpi=200)
