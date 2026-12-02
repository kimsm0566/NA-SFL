"""Professor-meeting summary (2026-12-02): all seed-42 100-round NA-SFL runs.

Prints a results table (server-only accuracy = full model through the server head; local-only = client aux head)
and writes two figures + per-round CSV:
  decoupled_vs_splitfed.png : SplitFed v2 vs AL-A0 vs AL-Med-ETF vs DT-Rand (acc vs round | acc vs virtual time)
  etf_vs_noetf.png          : AL-A0 (learnable server FC) vs AL-Med-ETF (fixed simplex-ETF server FC)
Read-only: uses round_metrics.csv only.

usage: python plot_meeting_comparison_20261201.py [RESULTS_ROOT] [OUT_DIR]
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve()
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'results'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parents[2] / 'docs/12-01/03-meeting-comparison'
OUT.mkdir(parents=True, exist_ok=True)

V2, AL, MED = '20261128_nasfl_v2_gpu0', '20261130_nasfl_align_gpu0', '20261130_nasfl_align_med_gpu0'
FB, EQ, DT = '20261130_fixed_budget_sweep_shared_gpu0', '20261201_deadline_matched_budget_gpu0', '20261201_dynamic_deadline_gpu0'
# (label, bundle, method, note)
RUNS = [
    ('SplitFed (v2)', V2, 'SplitFed', 'baseline, server 3'),
    ('V2-A0', V2, 'V2-A0', 'server 3'), ('V2-A1', V2, 'V2-A1', 'server 3'), ('V2-A2', V2, 'V2-A2', 'server 3'),
    ('V2-A3', V2, 'V2-A3', 'server 3'), ('V2-A4', V2, 'V2-A4', 'server 3'),
    ('AL-A0', AL, 'AL-A0', 'decoupled, learnable server FC'),
    ('AL-AuxAvg', AL, 'AL-AuxAvg', 'CRASHED round 2'),
    ('AL-Med', MED, 'AL-Med', 'shared aux, learnable FC'),
    ('AL-Med-ETF', MED, 'AL-Med-ETF', 'fixed ETF server FC (= slow 100%)'),
    ('FB-S50', FB, 'FB-S50-Med-ETF', 'slow SD 50%'), ('FB-S25', FB, 'FB-S25-Med-ETF', 'slow SD 25%'),
    ('FB-S10', FB, 'FB-S10-Med-ETF', 'slow SD 10%'),
    ('FB-EQ', EQ, 'FB-EQ-Med-ETF', 'slow10/med50/fast100'),
    ('DT-Rand-F25', DT, 'DT-Rand-F25', 'dynamic deadline, random'), ('DT-Rand-F10', DT, 'DT-Rand-F10', 'dynamic deadline, random'),
    ('DT-ETF-F25', DT, 'DT-ETF-F25', 'dynamic deadline, ETF-dist'), ('DT-ETF-F10', DT, 'DT-ETF-F10', 'dynamic deadline, ETF-dist'),
]


STORE = HERE.parents[2] / 'hsfl_results_store'  # host copy; src/results/2026113x links point to the container path /mnt/data


def path(b, m):
    p = R / b / 'main/seed42' / m / 'round_metrics.csv'
    return p if p.exists() else STORE / b / 'main/seed42' / m / 'round_metrics.csv'


def load(b, m):
    rows = list(csv.DictReader(open(path(b, m))))
    f = lambda k: np.array([float(r[k]) if r.get(k) not in ('', None) else np.nan for r in rows])
    return dict(round=f('round').astype(int), t=f('virtual_cumulative_time'), rt=f('virtual_round_time'),
                acc=f('server_only_accuracy'), loc=f('local_only_accuracy'))


def ma(x, k=5):
    return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


def tta(d, thr):
    a, t = d['acc'], d['t']
    raw = next((t[i] for i in range(len(a)) if a[i] >= thr), None)
    m5 = ma(a)
    sm = next((t[i] for i in range(len(a)) if m5[i] >= thr), None)
    c3 = next((t[i + 2] for i in range(len(a) - 2) if (a[i:i + 3] >= thr).all()), None)
    return raw, sm, c3


fmt = lambda v: '-' if v is None else f'{v:,.0f}'
data = {}
print('| Run | Note | R | Final | Best | Last10 | Local last10 | Total vtime (s) | Mean round (s) | TTA50 raw/MA5/3c | TTA60 raw/MA5/3c |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for lab, b, m, note in RUNS:
    if not path(b, m).exists():
        print(f'| {lab} | MISSING | | | | | | | | | |'); continue
    d = load(b, m); data[lab] = d
    t50, t60 = tta(d, 50), tta(d, 60)
    loc10 = '-' if np.isnan(d['loc']).all() else f"{np.nanmean(d['loc'][-10:]):.2f}"
    print(f"| {lab} | {note} | {len(d['acc'])} | {d['acc'][-1]:.2f} | {d['acc'].max():.2f} | {d['acc'][-10:].mean():.2f} | "
          f"{loc10} | {d['t'][-1]:,.0f} | {d['rt'].mean():.1f} | "
          f"{' / '.join(map(fmt, t50))} | {' / '.join(map(fmt, t60))} |")

# per-round CSV for redraw
with open(OUT / 'per_round_server_acc.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['run', 'round', 'virtual_time_s', 'acc'])
    for lab in ['SplitFed (v2)', 'AL-A0', 'AL-Med', 'AL-Med-ETF', 'DT-Rand-F25']:
        d = data[lab]
        for r, t, a in zip(d['round'], d['t'], d['acc']):
            w.writerow([lab, r, f'{t:.1f}', f'{a:.2f}'])

C = {'SplitFed (v2)': '#257de0', 'AL-A0': '#f47230', 'AL-Med-ETF': '#00b894', 'DT-Rand-F25': '#f2a600', 'AL-Med': '#e24d8b'}
NAMES = {'SplitFed (v2)': 'SplitFed v2', 'AL-A0': 'Decoupled non-ETF (AL-A0)',
         'AL-Med-ETF': 'Decoupled ETF, shared aux (AL-Med-ETF)', 'DT-Rand-F25': 'Decoupled ETF + dynamic deadline (DT-Rand)',
         'AL-Med': 'Decoupled non-ETF, shared aux (AL-Med)'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})


def two_panel(labels, title, fname, annotate=False):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for lab in labels:
        d = data[lab]
        for a, x in zip(ax, (d['round'], d['t'])):
            a.plot(x, d['acc'], color=C[lab], lw=.8, alpha=.28)
            a.plot(x, ma(d['acc']), color=C[lab], lw=2, label=NAMES[lab])
        if annotate:
            l10 = d['acc'][-10:].mean()
            for a, x in zip(ax, (d['round'], d['t'])):
                a.hlines(l10, x[-10], x[-1], color=C[lab], lw=1.2, ls='--')
                a.annotate(f'last-10 mean {l10:.1f}%', (x[-1], l10), xytext=(-4, 8 if lab == 'AL-Med-ETF' else -24),
                           textcoords='offset points', ha='right', fontsize=8.5, color='#333')
    for a in ax:
        a.axhline(60, color='#555', lw=.9, ls=':')
        a.text(a.get_xlim()[0] if False else 0.01, 60.6, '60%', transform=a.get_yaxis_transform(), fontsize=8, color='#555')
        a.set_ylim(0, 80)
    ax[0].set_xlabel('Round'); ax[1].set_xlabel('Cumulative virtual time (s)')
    ax[0].set_ylabel('Test accuracy, server-side (%)')
    ax[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax[0].legend(loc='lower right', frameon=False)
    fig.suptitle(title, x=.01, ha='left', fontsize=11)
    fig.text(.01, .005, 'CIFAR-10, ResNet18 cut 2, 10 clients, Dirichlet 0.1, seed 42, 100 rounds. '
             'Bold = 5-round trailing mean; faint = raw per-round accuracy.', fontsize=7.5, color='#666')
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(OUT / fname, dpi=200); plt.close(fig)


two_panel(['SplitFed (v2)', 'AL-A0', 'AL-Med-ETF', 'DT-Rand-F25'], 'Decoupled training vs SplitFed v2',
          'decoupled_vs_splitfed.png')
two_panel(['AL-A0', 'AL-Med-ETF'], 'Decoupled non-ETF (AL-A0) vs Decoupled ETF (AL-Med-ETF)', 'etf_vs_noetf.png', annotate=True)
two_panel(['AL-Med', 'AL-Med-ETF'], 'ETF ablation, shared aux: non-ETF (AL-Med) vs ETF (AL-Med-ETF)', 'etf_ablation_med.png', annotate=True)


def time_only(labels, title, fname, annotate=False, xkey='t'):
    """User request 2026-12-02: compare on the virtual-time axis only. Marker = stable TTA60 (3 consecutive rounds >= 60%)."""
    fig, a = plt.subplots(figsize=(9, 4.8))
    for i, lab in enumerate(labels):
        d = data[lab]
        x = d[xkey]
        a.plot(x, d['acc'], color=C[lab], lw=.8, alpha=.25)
        c3 = tta(d, 60)[2]
        a.plot(x, ma(d['acc']), color=C[lab], lw=2,
               label=f"{NAMES[lab]} - 60% " + ('never' if c3 is None else
                     (f'at {c3:,.0f} s' if xkey == 't' else f"at round {d['round'][list(d['t']).index(c3)]}")))
        if c3 is not None:
            a.plot([c3 if xkey == 't' else d['round'][list(d['t']).index(c3)]], [60], marker='o', ms=8, color=C[lab], mec='white', mew=2, zorder=5)
        if annotate:
            l10 = d['acc'][-10:].mean()
            a.hlines(l10, x[-10], x[-1], color=C[lab], lw=1.2, ls='--')
            a.annotate(f'last-10 mean {l10:.1f}%', (x[-1], l10), xytext=(-4, 8 if i == len(labels) - 1 else -24),
                       textcoords='offset points', ha='right', fontsize=8.5, color='#333')
    a.axhline(60, color='#555', lw=.9, ls=':')
    a.text(0.01, 60.6, '60%', transform=a.get_yaxis_transform(), fontsize=8, color='#555')
    a.set_ylim(0, 80); a.set_xlim(left=0)
    a.set_xlabel('Cumulative virtual time (s)' if xkey == 't' else 'Round'); a.set_ylabel('Test accuracy, server-side (%)')
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
    a.legend(loc='lower right', frameon=False, fontsize=8.5)
    a.set_title(title, loc='left', fontsize=11)
    fig.text(.01, .005, 'CIFAR-10, ResNet18 cut 2, 10 clients, Dir 0.1, seed 42, 100 rounds. Bold = 5-round trailing mean; '
             'faint = raw. Dot = stable TTA60 (3 consecutive rounds >= 60%).', fontsize=7, color='#666')
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(OUT / fname, dpi=200); plt.close(fig)


time_only(['SplitFed (v2)', 'AL-A0', 'AL-Med-ETF', 'DT-Rand-F25'], 'Decoupled training vs SplitFed v2 (virtual time)', 'decoupled_vs_splitfed_time.png')
time_only(['AL-Med', 'AL-Med-ETF'], 'ETF ablation, shared aux: non-ETF vs ETF (virtual time)', 'etf_ablation_med_time.png', annotate=True)
time_only(['AL-A0', 'AL-Med-ETF'], 'Decoupled non-ETF (AL-A0) vs Decoupled ETF (AL-Med-ETF) (virtual time)', 'etf_vs_noetf_time.png', annotate=True)
for args in [(['SplitFed (v2)', 'AL-A0', 'AL-Med-ETF', 'DT-Rand-F25'], 'Decoupled training vs SplitFed v2 (per round)', 'decoupled_vs_splitfed_round.png', False),
             (['AL-Med', 'AL-Med-ETF'], 'ETF ablation, shared aux: non-ETF vs ETF (per round)', 'etf_ablation_med_round.png', True),
             (['AL-A0', 'AL-Med-ETF'], 'Decoupled non-ETF (AL-A0) vs Decoupled ETF (AL-Med-ETF) (per round)', 'etf_vs_noetf_round.png', True)]:
    time_only(*args, xkey='round')
print('wrote', OUT)
