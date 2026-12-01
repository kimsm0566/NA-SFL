from pathlib import Path
import numpy as np


class Recorder:
    def __init__(self,out,rid):
        self.out=Path(out);self.rid=rid;self.parts=[]

    def add(self,aux,server,h,y,ids,cid):
        def array(t):return t.detach().cpu().numpy()
        self.parts.append(dict(auxiliary_logits=array(aux),server_logits=array(server),
            entropy=array(h),label=array(y),sample_id=np.asarray(ids.cpu() if hasattr(ids,'cpu') else ids,dtype=np.int64),
            client_id=np.full(len(y),cid,dtype=np.int64)))

    def finish(self,result):
        x={k:np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        assert len(x['label'])==10000 and sorted(x['sample_id'].tolist())==list(range(10000))
        a=x['auxiliary_logits'].argmax(1);s=x['server_logits'].argmax(1)
        accepted=x['entropy']<=.5;ac=a==x['label'];sc=s==x['label']
        assert int(ac.sum())==result['local_correct'] and int(sc.sum())==result['server_correct']
        assert int(accepted.sum())==result['accepted']
        assert int((ac&accepted).sum())==result['accepted_correct']
        assert int((sc&~accepted).sum())==result['routed_correct']
        x.update(auxiliary_prediction=a,server_prediction=s,accepted=accepted)
        dest=self.out/'test_predictions';dest.mkdir(exist_ok=True)
        path=dest/f'round{self.rid:03d}.npz';assert not path.exists()
        np.savez_compressed(path,**x)
