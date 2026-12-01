"""Inter-client Cut-layer alignment on a fixed class-balanced Test probe (diagnostic only).

Pre-FedAvg: every Local Backbone encodes the SAME probe images. v = AvgPool4x4(z) (2048-d).
mu[i,k] = client i class-k mean. Reported (scale-free ratios are primary):
  same_class_inter_client_dist = mean_k mean_{i<j} |mu_ik-mu_jk|
  between_class_dist           = mean_{k<l} |mubar_k-mubar_l|,  mubar_k = mean_i mu_ik
  misalignment_ratio           = same_class_inter_client_dist / between_class_dist
  same_class_inter_client_cos  = mean cos(mu_ik,mu_jk)
  server_on_local_accuracy     = current Server on each Local Backbone's z
Post-FedAvg (Global Backbone): within/between class scatter of v and their ratio.
"""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

def probe_ids(test_labels,per_class,seed):
    labels=np.asarray(test_labels);key=hashlib.sha256(f'{seed}:alignment_probe_v1'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(key[:8],'little'))
    ids=np.concatenate([np.sort(rng.permutation(np.flatnonzero(labels==k))[:per_class]) for k in range(10)])
    return ids.astype(np.int64)

def class_means(v,y,classes=10):
    return torch.stack([v[y==k].mean(0) for k in range(classes)])

def pairwise_mean(x):
    """x: [n,d] -> mean L2 distance over i<j."""
    d=torch.cdist(x.double(),x.double());n=len(x);iu=torch.triu_indices(n,n,1)
    return float(d[iu[0],iu[1]].mean())

def local_metrics(features,labels):
    """features: list over clients of [N,D] (same probe), labels: [N]."""
    mu=torch.stack([class_means(v.double(),labels) for v in features])  # C x K x D
    C,K,_=mu.shape
    same=float(np.mean([pairwise_mean(mu[:,k]) for k in range(K)]))
    bar=mu.mean(0);between=pairwise_mean(bar)
    unit=F.normalize(mu,dim=2);iu=torch.triu_indices(C,C,1)
    cos=float(np.mean([float((unit[:,k]@unit[:,k].T)[iu[0],iu[1]].mean()) for k in range(K)]))
    to_consensus=[float((mu[i]-bar).norm(dim=1).mean())/between for i in range(C)]
    return dict(same_class_inter_client_dist=same,between_class_dist=between,misalignment_ratio=same/between,
        same_class_inter_client_cos=cos,mean_feature_norm=float(torch.cat(features).double().norm(dim=1).mean())),to_consensus

def global_metrics(v,labels):
    v=v.double();mu=class_means(v,labels);center=mu.mean(0)
    within=float(((v-mu[labels])**2).sum(1).mean());between=float(((mu-center)**2).sum(1).mean())
    return dict(global_within_class_scatter=within,global_between_class_scatter=between,
        global_within_between_ratio=within/between,global_between_class_dist=pairwise_mean(mu))

@torch.inference_mode()
def encode(model,images,device,pool,batch=250):
    out=[]
    for s in range(0,len(images),batch):
        z=model(images[s:s+batch].to(device));out.append(F.adaptive_avg_pool2d(z,pool).flatten(1).float().cpu())
    return torch.cat(out)

class Probe:
    def __init__(self,data,cfg,seed):
        from data.data import build_loader
        self.ids=probe_ids(data[3],cfg['probe_per_class'],seed);self.pool=cfg['pool']
        loader=build_loader(np.asarray(data[2])[self.ids],np.asarray(data[3])[self.ids],self.ids,len(self.ids),False,0,
            torch.Generator().manual_seed(seed))
        xs,ys=[],[]
        for x,y,_ in loader:xs.append(x);ys.append(y)
        self.x=torch.cat(xs);self.y=torch.cat(ys).long()
        assert len(self.y)==10*cfg['probe_per_class'] and torch.equal(torch.bincount(self.y,minlength=10),torch.full((10,),cfg['probe_per_class']))

    def _guard(self,modules,device,fn):
        from utils.na_sfl_train import model_digest
        hashes=[model_digest(m) for m in modules];states=[m.training for m in modules]
        cpu=torch.random.get_rng_state().clone();cuda=torch.cuda.get_rng_state(device).clone()
        try:
            for m in modules:m.eval()
            return fn()
        finally:
            for m,s in zip(modules,states):m.train(s)
            assert hashes==[model_digest(m) for m in modules]
            assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state(device))

    def pre_fedavg(self,owner,rid):
        backbones=[n.model for n in owner.clients];server=owner.server.model;device=owner.device
        def run():
            feats=[];acc=[]
            with torch.inference_mode():
                for m in backbones:
                    feats.append(encode(m,self.x,device,self.pool))
                    correct=0
                    for s in range(0,len(self.x),250):
                        correct+=int((server(m(self.x[s:s+250].to(device))).argmax(1).cpu()==self.y[s:s+250]).sum())
                    acc.append(100*correct/len(self.y))
            summary,consensus=local_metrics(feats,self.y)
            summary.update(round=rid,server_on_local_accuracy_mean=float(np.mean(acc)),server_on_local_accuracy_min=float(np.min(acc)))
            clients=[dict(round=rid,client_id=i,server_on_local_accuracy=acc[i],distance_to_consensus_ratio=consensus[i]) for i in range(len(acc))]
            return summary,clients
        return self._guard(backbones+[server],device,run)

    def post_fedavg(self,owner,rid):
        model=owner.clients[0].model;device=owner.device
        def run():return dict(round=rid,**global_metrics(encode(model,self.x,device,self.pool),self.y))
        return self._guard([model],device,run)
