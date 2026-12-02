"""SplitFed v2 vs DT-Rand vs FedOptima (virtual-time baseline, 2026-12-02).

Left: server-only test accuracy vs cumulative virtual time (h); right: vs round.
Faint = per-round, bold = 5-round trailing mean, dashed = 60%.
Writes docs/12-01/03-meeting-comparison/fedoptima_vs_splitfed_dtrand{,_logx}.png and prints a summary.
Read-only: round_metrics.csv only.
usage: python plot_fedoptima_comparison_20261202.py [FEDOPTIMA_ROUND_METRICS]
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve(); AAAAA = HERE.parents[2]
STORE = AAAAA / 'hsfl_results_store'
OUT = AAAAA / 'docs/12-01/03-meeting-comparison'; OUT.mkdir(parents=True, exist_ok=True)
FO = Path(sys.argv[1]) if len(sys.argv) > 1 else STORE / '20261202_fedoptima_vt_gpu0/main/round_metrics.csv'
RUNS = [('SplitFed v2', AAAAA / 'src/results/20261128_nasfl_v2_gpu0/main/seed42/SplitFed/round_metrics.csv', '#257de0'),
        ('DT-Rand (decoupled ETF + dynamic deadline)', STORE / '20261201_dynamic_deadline_gpu0/main/seed42/DT-Rand-F25/round_metrics.csv', '#f2a600'),
        ('FedOptima (100 rounds)', FO, '#00b894'),
        ('FedOptima extended (to 65% or DT-Rand budget; eval/10R)', STORE / '20261202_fedoptima_vt_gpu0/extend_vt7524/round_metrics.csv', '#e24d8b')]


def load(p):
    rows = [r for r in csv.DictReader(open(p)) if r['server_only_accuracy'] not in ('', None)]  # extension: eval every 10
    f = lambda k: np.array([float(r[k]) for r in rows])
    return dict(round=f('round').astype(int), t=f('virtual_cumulative_time'), acc=f('server_only_accuracy'))


def ma(x, k=5): return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


def at(d, i):
    return 'never' if i is None else '%ss (round %d)' % (format(d['t'][i], ',.0f'), d['round'][i])


def summary(lab, d):
    m5 = ma(d['acc']); i = next((i for i in range(len(m5)) if m5[i] >= 60), None)
    c3 = next((i + 2 for i in range(len(d['acc']) - 2) if (d['acc'][i:i + 3] >= 60).all()), None)
    print(f"{lab:45s} R={len(d['acc'])} last10={d['acc'][-10:].mean():.2f} best={d['acc'].max():.2f} "
          f"total_vtime={d['t'][-1]:,.0f}s ({d['t'][-1] / 3600:.2f}h) "
          f"MA5>=60: {at(d, i)}  3consec>=60: {at(d, c3)}")


plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
data = [(lab, d, c) for lab, p, c in RUNS if p.exists() for d in [load(p)] if len(d['acc'])]
for lab, d, _ in data: summary(lab, d)
for logx in (False, True):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for lab, d, c in data:
        for a, x in zip(ax, (d['t'] / 3600, d['round'])):
            a.plot(x, d['acc'], color=c, lw=.8, alpha=.28)
            a.plot(x, ma(d['acc']), color=c, lw=2, label=lab)
    for a in ax:
        a.axhline(60, color='#555', lw=.9, ls='--'); a.set_ylim(0, 80)
        a.text(.01, 60.6, '60%', transform=a.get_yaxis_transform(), fontsize=8, color='#555')
    if logx: ax[0].set_xscale('log')
    ax[0].set_xlabel('Cumulative virtual time (h)' + (' — log scale' if logx else '')); ax[1].set_xlabel('Round')
    ax[0].set_ylabel('Test accuracy, server-side (%)'); ax[1].legend(loc='lower right', frameon=False)
    fig.suptitle('FedOptima vs SplitFed v2 vs DT-Rand (same virtual-time model)', x=.01, ha='left', fontsize=11)
    fig.text(.01, .005, 'CIFAR-10, ResNet18 cut 2, 10 clients (10/50/100 Mbps), Dirichlet 0.1, seed 42. FedOptima round = 30,000 local '
             'sample visits (no barrier). Bold = 5-round trailing mean; faint = per round.', fontsize=7.5, color='#666')
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(OUT / f"fedoptima_vs_splitfed_dtrand{'_logx' if logx else ''}.png", dpi=200); plt.close(fig)
print('wrote', OUT)
