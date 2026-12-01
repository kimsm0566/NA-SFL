"""Integer budgets and stratified sampling; no model, device or global RNG."""
import hashlib
import json
import math
import random
from collections import Counter


def ceil_count(batch_size, ratio):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be positive integer')
    if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('ratio must be finite in (0,1]')
    # Decimal input has at most two places; avoid ceil(1.0000000000000002).
    return min(batch_size,max(1,math.ceil(ratio*batch_size-1e-12)))


def _rng(seed,job_id):
    if type(seed) is not int or seed < 0 or len(job_id)!=3 or any(type(x) is not int or x<0 for x in job_id):
        raise ValueError('invalid sampling seed/job identity')
    raw=json.dumps([seed,*job_id],separators=(',',':')).encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest()[:8],'big'))


def uniform_indices(batch_size,ratio,seed,job_id):
    from utils.na_sfl_hybrid import sample_indices
    count=ceil_count(batch_size,ratio)
    # Reuse legacy v6 dedicated permutation, change only its integer budget.
    return sample_indices(batch_size,count/batch_size,seed,job_id).tolist()


class StratifiedSampler:
    def __init__(self,seed):
        self.seed=seed
        self.last_covered={}
        self.clock=0

    def select(self,labels,count,job_id):
        labels=[int(x) for x in labels]
        if not labels or any(x<0 for x in labels) or type(count) is not int or not 1<=count<=len(labels):
            raise ValueError('invalid labels or selection budget')
        rng=_rng(self.seed,job_id)
        members={c:[i for i,y in enumerate(labels) if y==c] for c in sorted(set(labels))}
        classes=list(members); rng.shuffle(classes)
        quota={c:0 for c in classes}
        if count<len(classes):
            classes.sort(key=lambda c:self.last_covered.get(c,-1))
            for c in classes[:count]: quota[c]=1
        else:
            quota={c:1 for c in classes}
            remaining=count-len(classes)
            capacity={c:len(members[c])-1 for c in classes}
            total=sum(capacity.values())
            if remaining and total:
                fractions={c:remaining*capacity[c]/total for c in classes}
                for c in classes: quota[c]+=math.floor(fractions[c])
                missing=count-sum(quota.values())
                # Equal remainders break by seeded class order.
                ranked=sorted(classes,key=lambda c:-(fractions[c]-math.floor(fractions[c])))
                for c in ranked[:missing]: quota[c]+=1
        result=[]
        for c in classes:
            if quota[c]:
                result.extend(rng.sample(members[c],quota[c]))
                self.last_covered[c]=self.clock
        self.clock+=1
        if len(result)!=count or len(set(result))!=count:
            raise RuntimeError('stratified budget invariant failed')
        return sorted(result)


def sample_loss_weights(classes,counts,selected_labels):
    if len(classes)!=len(counts) or len(set(classes))!=len(classes) or not counts or any(type(n) is not int or n<=0 for n in counts):
        raise ValueError('invalid full batch class counts')
    full=dict(zip(classes,counts)); observed=Counter(selected_labels); batch=sum(counts)
    if not observed or any(c not in full or n>full[c] for c,n in observed.items()):
        raise ValueError('invalid selected class counts')
    return [full[c]/(batch*observed[c]) for c in selected_labels]


def weighted_sd_ce(logits,selected_labels,classes,counts):
    import torch
    import torch.nn.functional as F
    weights=sample_loss_weights(classes.detach().tolist(),counts.detach().tolist(),selected_labels.detach().tolist())
    return (F.cross_entropy(logits,selected_labels,reduction='none')*torch.tensor(weights,device=logits.device,dtype=logits.dtype)).sum()
