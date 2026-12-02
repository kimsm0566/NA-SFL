"""SplitFed v2 vs DT-Rand vs FedOptima (100R + virtual-time extension), 2026-12-02.

Three panels: accuracy vs cumulative virtual time (h, full linear) | zoom on 0..DT-Rand budget | accuracy vs round.
SplitFed/DT-Rand/FedOptima-100R: faint per-round + bold 5-round trailing mean.
FedOptima extension: only evaluated rounds (every 10, every round once >=60%); markers + line, no MA5 across gaps.
Writes docs/12-01/03-meeting-comparison/fedoptima_extended_vs_splitfed_dtrand.png and per-eval CSV. Read-only.
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve(); AAAAA = HERE.parents[2]; STORE = AAAAA / 'hsfl_results_store'
OUT = AAAAA / 'docs/12-01/03-meeting-comparison'; OUT.mkdir(parents=True, exist_ok=True)
FO = STORE / '20261202_fedoptima_vt_gpu0'
DENSE = [('SplitFed v2', AAAAA / 'src/results/20261128_nasfl_v2_gpu0/main/seed42/SplitFed/round_metrics.csv', '#257de0'),
         ('DT-Rand (decoupled ETF + dynamic deadline)', STORE / '20261201_dynamic_deadline_gpu0/main/seed42/DT-Rand-F25/round_metrics.csv', '#f2a600'),
         ('FedOptima, 100 rounds (every round evaluated)', FO / 'main/round_metrics.csv', '#00b894')]
EXT = ('FedOptima extended (evaluated rounds only)', FO / 'extend_vt7524/round_metrics_corrected.csv', '#e24d8b')


def load(p):
    rows = [r for r in csv.DictReader(open(p)) if r['server_only_accuracy'] not in ('', None)]
    f = lambda k: np.array([float(r[k]) for r in rows])
    return dict(round=f('round').astype(int), t=f('virtual_cumulative_time'), acc=f('server_only_accuracy'))


def ma(x, k=5): return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
dense = [(lab, load(p), c) for lab, p, c in DENSE]
ext = load(EXT[1]) if EXT[1].exists() else None
budget_h = dense[1][1]['t'][-1] / 3600
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
for lab, d, c in dense:
    for a, x in zip(ax, (d['t'] / 3600, d['t'] / 3600, d['round'])):
        a.plot(x, d['acc'], color=c, lw=.8, alpha=.28)
        a.plot(x, ma(d['acc']), color=c, lw=2, label=lab)
if ext is not None and len(ext['acc']):
    for a, x in zip(ax, (ext['t'] / 3600, ext['t'] / 3600, ext['round'])):
        a.plot(x, ext['acc'], color=EXT[2], lw=1.4, marker='o', ms=3, label=EXT[0])
for a in ax:
    a.axhline(60, color='#555', lw=.9, ls='--'); a.set_ylim(0, 80)
    a.text(.01, 60.6, '60%', transform=a.get_yaxis_transform(), fontsize=8, color='#555')
ax[1].set_xlim(0, budget_h * 1.03)
ax[0].set_xlabel('Cumulative virtual time (h)'); ax[1].set_xlabel(f'Cumulative virtual time (h), zoom 0-{budget_h:.2f} h (DT-Rand budget)')
ax[2].set_xlabel('Round'); ax[0].set_ylabel('Test accuracy, server-side (%)')
ax[2].legend(loc='lower right', frameon=False, fontsize=8)
fig.suptitle('FedOptima vs SplitFed v2 vs DT-Rand (same virtual-time model)', x=.01, ha='left', fontsize=11)
fig.text(.01, .005, 'CIFAR-10, ResNet18 cut 2, 10 clients (10/50/100 Mbps), Dirichlet 0.1, seed 42. FedOptima round = 30,000 local sample visits '
         '(no barrier). Bold = 5-round trailing mean, faint = per round; extension = evaluated rounds only.', fontsize=7.5, color='#666')
fig.tight_layout(rect=(0, .03, 1, 1))
fig.savefig(OUT / 'fedoptima_extended_vs_splitfed_dtrand.png', dpi=200); plt.close(fig)
if ext is not None:
    with open(OUT / 'fedoptima_extended_per_eval.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['round', 'virtual_cumulative_time_s', 'server_only_accuracy'])
        for r, t, a in zip(ext['round'], ext['t'], ext['acc']): w.writerow([r, f'{t:.2f}', f'{a:.2f}'])
    print('rounds =', ext['round'].tolist()); print('t =', [round(x, 2) for x in ext['t']]); print('acc =', ext['acc'].tolist())
print('wrote', OUT)
