"""Server-only accuracy vs round: 2026-11-30 server-4 alignment runs + v2 (server 3) SplitFed / A0-A4.
Raw per-round as faint line, 5-round trailing mean as solid. Single seed 42; physical GPUs differ (A5000 vs 4070 SUPER)."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/HSFL/src/results')
OUT=Path(sys.argv[2] if len(sys.argv)>2 else 'server_only_vs_v2.png')
V2='20261128_nasfl_v2_gpu0'
MAIN=[('SplitFed (v2, srv3)',V2,'SplitFed','#6a4ce2'),('V2-A0 (srv3)',V2,'V2-A0','#f2a600'),
      ('AL-A0 (srv4)','20261130_nasfl_align_gpu0','AL-A0','#257de0'),
      ('AL-Med (srv4)','20261130_nasfl_align_med_gpu0','AL-Med','#f47230'),
      ('AL-Med-ETF (srv4)','20261130_nasfl_align_med_gpu0','AL-Med-ETF','#00b894')]
GRAY=[(f'V2-{a} (srv3)',V2,f'V2-{a}') for a in ['A1','A2','A3','A4']]
def load(b,m):
    r=list(csv.DictReader(open(R/b/'main/seed42'/m/'round_metrics.csv')))
    return [int(v['round']) for v in r],[float(v['server_only_accuracy']) for v in r]
ma=lambda y,k=5:[sum(y[max(0,i-k+1):i+1])/len(y[max(0,i-k+1):i+1]) for i in range(len(y))]
fig,ax=plt.subplots(figsize=(10,5.8),dpi=200);ends=[]
for i,(lab,b,m) in enumerate(GRAY):
    x,y=load(b,m);ax.plot(x,ma(y),color='#b8b8b8',lw=1.2,label='V2-A1–A4 (srv3, 5R mean)' if i==0 else None,zorder=1)
for lab,b,m,c in MAIN:
    x,y=load(b,m);s=ma(y)
    ax.plot(x,y,color=c,lw=.8,alpha=.25,zorder=2);ax.plot(x,s,color=c,lw=2.2,label=lab,zorder=3)
    l10=sum(y[-10:])/10;ends.append([s[-1],s[-1],f'{lab.split(" (")[0]}  last10 {l10:.1f}'])
ends.sort(key=lambda e:e[0])
for i in range(1,len(ends)):ends[i][1]=max(ends[i][1],ends[i-1][1]+3.2)
for v,p,t in ends:ax.annotate(t,(100,v),xytext=(102,p),textcoords='data',fontsize=8,color='#333',va='center',
                              arrowprops=dict(arrowstyle='-',color='#bbb',lw=.6))
ax.set_xlabel('Round');ax.set_ylabel('Server-only test accuracy (%)');ax.set_xlim(1,100);ax.set_ylim(0,80)
ax.set_title('Server-only accuracy — CIFAR-10, ResNet18 cut2, seed 42  (thick: 5-round mean, faint: per round)',fontsize=10.5,loc='left')
ax.grid(axis='y',color='#e5e5e5',lw=.8);ax.set_axisbelow(True)
for s in ['top','right']:ax.spines[s].set_visible(False)
for s in ['left','bottom']:ax.spines[s].set_color('#999')
ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.12))
fig.tight_layout();fig.savefig(OUT,bbox_inches='tight',facecolor='white')
