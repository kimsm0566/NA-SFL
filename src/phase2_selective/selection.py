"""Stateless selection; no global training, augmentation or initialization RNG."""
import hashlib
import math
import numpy as np

MODES=('full','random','entropy','local_ce')

def indices(mode,round_id,job_id,ce,entropy):
    if mode not in MODES or type(round_id) is not int or round_id<1:
        raise ValueError('invalid Phase2 mode or round')
    ce,entropy=np.asarray(ce),np.asarray(entropy)
    if ce.ndim!=1 or not len(ce) or entropy.shape!=ce.shape or not np.isfinite(ce).all() or not np.isfinite(entropy).all():
        raise ValueError('finite one-dimensional pre-step score arrays required')
    n=len(ce)
    if mode=='full' or round_id==1:return np.arange(n,dtype=np.int64)
    k=math.ceil(.2*n)
    if mode=='random':
        key=':'.join(map(str,(42,'phase2_sampling',*job_id))).encode()
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
        selected=rng.choice(n,k,replace=False)
    else:
        score=ce if mode=='local_ce' else entropy
        # Equal scores use original batch position; transmitted order is restored.
        selected=np.argsort(-score,kind='stable')[:k]
    return np.sort(selected).astype(np.int64)
