"""Variable ceil SD counts; old Phase2.5 RNG streams and tie/order rules."""
from decimal import Decimal,ROUND_HALF_UP
import hashlib
import math
import numpy as np
from phase25_selective import runtime

def counts(n,ratio,policy='mix80',fraction=.8):
    if type(n) is not int or n<1 or isinstance(ratio,bool) or not math.isfinite(ratio) or not 0<ratio<=1:raise ValueError('invalid n/ratio')
    if policy not in ('mix80','entropy_only','random_only') or not 0<=fraction<=1:raise ValueError('selection policy')
    m=max(1,min(n,math.ceil(ratio*n)))
    f=fraction if policy=='mix80' else (1. if policy=='entropy_only' else 0.)
    top=int((Decimal(str(f))*m).quantize(Decimal('1'),rounding=ROUND_HALF_UP))
    return m,top,m-top

def indices(entropy,ratio,policy,job_id,*,fraction=.8):
    entropy=np.asarray(entropy)
    if entropy.ndim!=1 or not len(entropy) or not np.isfinite(entropy).all():raise ValueError('finite entropy vector required')
    n=len(entropy);m,top,random_n=counts(n,ratio,policy,fraction)
    if m==n:return np.arange(n,dtype=np.int64)
    chosen=np.argsort(-entropy,kind='stable')[:top]
    if random_n:
        namespace='phase2_sampling' if policy=='random_only' else 'phase25_mix80'
        key=':'.join(map(str,(runtime.SEED,namespace,*job_id))).encode()
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
        remaining=np.setdiff1d(np.arange(n),chosen,assume_unique=True)
        chosen=np.r_[chosen,rng.choice(remaining,random_n,replace=False)]
    return np.sort(chosen).astype(np.int64)
