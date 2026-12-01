"""Fixed256-bin normalized entropy Otsu, lowest-threshold tie, safe .5 fallback."""
import numpy as np
BINS=256
EDGES=np.linspace(0.,1.,BINS+1)
CENTERS=(EDGES[:-1]+EDGES[1:])/2

def analyze(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError('finite nonempty normalized entropy in[0,1] required')
    hist=np.histogram(x,bins=EDGES)[0];prob=hist/len(x);w=np.cumsum(prob);mu=np.cumsum(prob*CENTERS);global_mu=mu[-1]
    valid=(w>0)&(w<1);score=np.full(BINS,-np.inf);score[valid]=(global_mu*w[valid]-mu[valid])**2/(w[valid]*(1-w[valid]))
    reason=None
    if np.ptp(x)<=1e-8:reason='near_constant'
    elif np.count_nonzero(hist)<2 or not valid.any():reason='no_valid_histogram_split'
    threshold=.5 if reason else float(CENTERS[int(np.argmax(score))])
    var=float(np.sum(prob*(CENTERS-global_mu)**2));separation=0. if reason or var<=0 else float(np.clip(np.max(score)/var,0,1))
    smooth=np.convolve(hist.astype(float),[1,2,3,2,1],mode='same')/9
    smooth=np.convolve(smooth,[1,2,3,2,1],mode='same')/9
    # Diagnostic only: plateau starts count as one peak; never changes threshold/budget.
    left=np.r_[0.,smooth[:-1]];right=np.r_[smooth[1:],0.]
    peaks=int(((smooth>left)&(smooth>=right)&(smooth>=.05*max(smooth.max(),1.))).sum())
    return dict(threshold=threshold,fallback=reason is not None,fallback_reason=reason or 'none',separation=separation,
        peak_count=peaks,weak_or_unimodal=bool(reason or peaks<2 or separation<.5),histogram=hist.tolist(),
        entropy_mean=float(x.mean()),entropy_median=float(np.median(x)),entropy_std=float(x.std()),entropy_min=float(x.min()),entropy_max=float(x.max()))
