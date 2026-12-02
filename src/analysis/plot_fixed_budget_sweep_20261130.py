"""Server-only accuracy vs round and vs cumulative virtual time: fixed slow-client SD budget sweep
(AL-Med-ETF + Random, slow clients 0-2 at 100/50/25/10%) vs SplitFed and AL-A0. 5-round trailing mean. Seed 42."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/HSFL/src/results');OUT=Path(sys.argv[2])
SW='20261130_fixed_budget_sweep_shared_gpu0'
RUNS=[('SplitFed (srv3)','20261128_nasfl_v2_gpu0','SplitFed','#6a4ce2'),('AL-A0','20261130_nasfl_align_gpu0','AL-A0','#9a9a9a'),
      ('Med-ETF slow 100%','20261130_nasfl_align_med_gpu0','AL-Med-ETF','#00b894'),('slow 50%',SW,'FB-S50-Med-ETF','#257de0'),
      ('slow 25%',SW,'FB-S25-Med-ETF','#f47230'),('slow 10%',SW,'FB-S10-Med-ETF','#ec4647')]
ma=lambda y,k=5:[sum(y[max(0,i-k+1):i+1])/len(y[max(0,i-k+1):i+1]) for i in range(len(y))]
fig,axs=plt.subplots(1,2,figsize=(13,5.2),dpi=200,sharey=True)
for lab,b,m,c in RUNS:
    r=list(csv.DictReader(open(R/b/'main/seed42'/m/'round_metrics.csv')))
    y=ma([float(v['server_only_accuracy']) for v in r]);x=[int(v['round']) for v in r];t=[float(v['virtual_cumulative_time'])/3600 for v in r]
    axs[0].plot(x,y,color=c,lw=2,label=lab);axs[1].plot(t,y,color=c,lw=2,label=lab)
for ax,xl in zip(axs,['Round','Cumulative virtual time (h)']):
    ax.axhline(60,color='#bbb',lw=.8,ls=':');ax.set_xlabel(xl);ax.grid(axis='y',color='#e5e5e5',lw=.8);ax.set_axisbelow(True)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['left','bottom']:ax.spines[s].set_color('#999')
axs[0].set_ylabel('Server-only test accuracy (%, 5-round mean)');axs[0].set_ylim(0,80);axs[1].set_xlim(0,18.5)
axs[0].set_title('vs round',loc='left',fontsize=10);axs[1].set_title('vs cumulative virtual time (dotted: 60%)',loc='left',fontsize=10)
fig.suptitle('Fixed slow-client SD budget sweep — AL-Med-ETF + Random, CIFAR-10, seed 42',x=.01,ha='left',fontsize=11)
axs[1].legend(fontsize=8,frameon=False,loc='lower right')
fig.tight_layout();fig.savefig(OUT,bbox_inches='tight',facecolor='white')
