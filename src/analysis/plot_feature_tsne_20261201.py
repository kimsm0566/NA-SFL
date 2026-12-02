"""2D t-SNE of Server-side penultimate features on a class-balanced CIFAR-10 Test subset, with class anchors.
Runs: AL-A0 (learned fc 512->10), AL-Med-ETF (fixed simplex ETF), DT-Rand-F25 (Med-ETF + dynamic deadline).
Feature = the vector the Server classifier compares with its class vectors:
  linear fc   -> avgpool feature h (512), anchors = fc weight rows w_k
  ETF server  -> proj(h) (512),            anchors = ETF columns m_k
Both features and anchors are L2-normalized (cosine geometry) and embedded jointly by exact t-SNE (torch, no sklearn).
Inference only (eval mode, final_inference_checkpoint.pt). Diagnostic figure; Test is not used for training/control.
Usage: python analysis/plot_feature_tsne_20261201.py <results_root> <out_dir> [per_class]"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from models.model import ClientModel, ServerModel
from data.na_sfl_data import load_local_cifar10
from data.data import build_loader
from nasfl_align_20261130.modules import etf_server_classifier
from nasfl_align_20261130.config import ETF

R=Path(sys.argv[1]);OUT=Path(sys.argv[2]);PER=int(sys.argv[3]) if len(sys.argv)>3 else 200
RUNS=[('AL-A0 (learned FC)','20261130_nasfl_align_gpu0','AL-A0'),
      ('AL-Med-ETF (fixed ETF)','20261130_nasfl_align_med_gpu0','AL-Med-ETF'),
      ('DT-Rand (Med-ETF + dynamic deadline)','20261201_dynamic_deadline_gpu0','DT-Rand-F25')]
CLASSES=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
COLORS=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647','#5b5b5b','#8c564b']
dev=torch.device('cuda')

def tsne(X,perplexity=30.,iters=1000,seed=0):
    """Exact t-SNE (van der Maaten 2008) with early exaggeration; X: (n,d) float64 tensor on GPU."""
    g=torch.Generator(device=X.device).manual_seed(seed);n=len(X)
    D=torch.cdist(X,X).pow(2);P=torch.zeros_like(D);target=np.log(perplexity)
    beta=torch.ones(n,dtype=X.dtype,device=X.device);lo=torch.full_like(beta,0.);hi=torch.full_like(beta,float('inf'))
    mask=~torch.eye(n,dtype=torch.bool,device=X.device)
    for _ in range(64):  # vectorized binary search on beta for every row
        W=torch.exp(-D*beta[:,None])*mask;S=W.sum(1).clamp_min(1e-300);Pr=W/S[:,None]
        H=torch.log(S)+beta*(D*Pr).sum(1);diff=H-target
        lo=torch.where(diff>0,beta,lo);hi=torch.where(diff>0,hi,beta)
        beta=torch.where(torch.isinf(hi),beta*2,(lo+hi)/2)
    P=(Pr+Pr.T)/(2*n);P=P.clamp_min(1e-12)
    Y=1e-4*torch.randn(n,2,dtype=X.dtype,device=X.device,generator=g);vel=torch.zeros_like(Y);gains=torch.ones_like(Y)
    for it in range(iters):
        ex=12. if it<250 else 1.;mom=.5 if it<250 else .8
        num=1/(1+torch.cdist(Y,Y).pow(2))*mask;Q=(num/num.sum()).clamp_min(1e-12)
        PQ=(ex*P-Q)*num;grad=4*(PQ.sum(1)[:,None]*Y-PQ@Y)
        gains=torch.where((grad>0)!=(vel>0),gains+.2,gains*.8).clamp_min(.01)
        vel=mom*vel-200.*gains*grad;Y=Y+vel;Y=Y-Y.mean(0)
    return Y.cpu().numpy()

def run(bundle,method,images,labels,ids):
    ck=torch.load(R/bundle/'main/seed42'/method/'final_inference_checkpoint.pt',map_location='cpu',weights_only=False)
    client=ClientModel('resnet18_cifar',2);client.load_state_dict(ck['global_client'])
    server=ServerModel('resnet18_cifar',2);etf='classifier.etf.etf' in ck['server']
    if etf:server.classifier=etf_server_classifier(ck['server']['classifier.etf.etf'],ETF)
    server.load_state_dict(ck['server']);client.to(dev).eval();server.to(dev).eval()
    feats=[];preds=[]
    loader=build_loader(images,labels,ids,256,False,0,torch.Generator().manual_seed(0))
    with torch.inference_mode():
        for x,y,_ in loader:
            h=torch.flatten(server.features(client(x.to(dev))),1)
            f=server.classifier.proj(h) if etf else h
            feats.append(f.double());preds.append(server.classifier(h).argmax(1).cpu())
    anchors=(server.classifier.etf.etf.T if etf else server.classifier[0].weight if isinstance(server.classifier,torch.nn.Sequential) else server.classifier.weight).double()
    return torch.cat(feats),anchors.detach(),torch.cat(preds).numpy(),etf

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=load_local_cifar10('/workspace/HSFL/src/datasets');rng=np.random.default_rng(0)
    ids=np.concatenate([rng.choice(np.where(data[3]==c)[0],PER,replace=False) for c in range(10)])
    images=data[2][ids];labels=data[3][ids];summary=[]
    fig,axs=plt.subplots(1,len(RUNS),figsize=(6.2*len(RUNS),6.4),dpi=200)
    for ax,(title,bundle,method) in zip(axs,RUNS):
        f,a,pred,etf=run(bundle,method,images,labels,ids)
        fn=F.normalize(f,dim=1);an=F.normalize(a,dim=1)
        cos_own=float((fn*an[torch.as_tensor(labels,device=dev)]).sum(1).mean())
        Y=tsne(torch.cat([fn,an]),seed=0);P,A=Y[:-10],Y[-10:]
        acc=float((pred==labels).mean()*100)
        for c in range(10):
            m=labels==c;ax.scatter(P[m,0],P[m,1],s=4,color=COLORS[c],alpha=.55,lw=0,label=CLASSES[c])
        for c in range(10):
            ax.scatter(A[c,0],A[c,1],s=170,marker='*',color=COLORS[c],edgecolor='black',linewidth=1.1,zorder=5)
        ax.set_title(f'{title}\nServer acc on subset {acc:.1f}%, mean cos(feature, own-class anchor) {cos_own:.2f}',fontsize=9.5,loc='left')
        ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():s.set_color('#ccc')
        summary.append(dict(run=method,etf=etf,subset_acc=acc,mean_cos_own_anchor=cos_own))
    h,l=axs[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([],[],ls='',marker='*',ms=6,color='white',markeredgecolor='black',label='class anchor (FC row / ETF vertex)'))
    fig.legend(handles=h,loc='lower center',ncol=11,fontsize=8,frameon=False,markerscale=2.2,bbox_to_anchor=(.5,-.02))
    fig.suptitle(f'Server penultimate features, t-SNE (cosine-normalized, perplexity 30) — CIFAR-10 Test, {PER} per class, final round 100, seed 42',
                 fontsize=11,x=.01,ha='left')
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(OUT/'server_feature_tsne.png',bbox_inches='tight',facecolor='white')
    (OUT/'server_feature_tsne_summary.json').write_text(json.dumps(summary,indent=1))
    print(json.dumps(summary,indent=1))

if __name__=='__main__':main()
