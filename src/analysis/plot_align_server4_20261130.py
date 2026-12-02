"""Accuracy-vs-round for the 2026-11-30 server-4 alignment runs (AL-A0, AL-Med, AL-Med-ETF).
Server-only (primary) solid, Local-only (diagnostic) dashed. Single seed 42, RTX 4070 SUPER."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/HSFL/src/results')
OUT=Path(sys.argv[2] if len(sys.argv)>2 else 'accuracy_by_round.png')
RUNS=[('AL-A0','20261130_nasfl_align_gpu0','#257de0'),('AL-Med','20261130_nasfl_align_med_gpu0','#f47230'),('AL-Med-ETF','20261130_nasfl_align_med_gpu0','#00b894')]
fig,ax=plt.subplots(figsize=(10,5.6),dpi=200);ends=[]
for m,b,c in RUNS:
    r=list(csv.DictReader(open(R/b/'main/seed42'/m/'round_metrics.csv')))
    x=[int(v['round']) for v in r]
    for key,ls,lab in [('server_only_accuracy','-','Server-only'),('local_only_accuracy','--','Local-only')]:
        y=[float(v[key]) for v in r];ax.plot(x,y,color=c,lw=2,ls=ls,label=f'{m} {lab}');ends.append([y[-1],y[-1]])
ends.sort(key=lambda e:e[0])
for i in range(1,len(ends)):ends[i][1]=max(ends[i][1],ends[i-1][1]+2.6)  # de-collide end labels
for v,p in ends:ax.annotate(f'{v:.1f}',(100,v),xytext=(103,p),textcoords='data',fontsize=8,color='#333',va='center',
                            arrowprops=dict(arrowstyle='-',color='#bbb',lw=.6) if abs(p-v)>.5 else None)
ax.set_xlabel('Round');ax.set_ylabel('Test accuracy (%)');ax.set_xlim(1,109);ax.set_ylim(0,100)
ax.set_title('NA-SFL alignment ladder — CIFAR-10, ResNet18 cut2, seed 42 (server 4, RTX 4070 SUPER)',fontsize=11,loc='left')
ax.grid(axis='y',color='#e5e5e5',lw=.8);ax.set_axisbelow(True)
for s in ['top','right']:ax.spines[s].set_visible(False)
for s in ['left','bottom']:ax.spines[s].set_color('#999')
ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.12))
fig.tight_layout();fig.savefig(OUT,bbox_inches='tight',facecolor='white')
