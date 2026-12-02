"""HASFL Algorithm 2 (BCD over BS sub-problem P1 / Prop.1 and MS sub-problem P2 / Dinkelbach).

Objective (Eq.43 / 45), the constant 2*vartheta/gamma dropped (it does not change argmin):
    Theta(b, mu) = (T_S + T_A / I) / (eps - B * sum_i 1/b_i - 1{I>1} 4 beta^2 gamma^2 I^2 Gt[L_c])
    B = beta * gamma * sum_j sigma_j^2 / N^2,   Gt[c] = sum_{j<c} G_j^2 (cumulative over units of the first c stages)
"""
import itertools
import math
import numpy as np
from hasfl_vt_20261202.config import CUTS,SETTINGS


class Problem:
    def __init__(self,costs,links,est,N,I=None,gamma=None,eps=None):
        S=SETTINGS;self.c=costs;self.links=links;self.N=N;self.I=I or S['aggregation_interval'];self.gamma=gamma or S['lr']
        self.beta=est['beta'];self.sigma2=np.asarray(est['sigma2'],float);self.G2=np.asarray(est['G2'],float)
        self.Gt=np.concatenate([[0.],np.cumsum(self.G2)])            # Gt[c], c=0..4
        self.B=self.beta*self.gamma*self.sigma2.sum()/N**2
        self.kdrift=4*self.beta**2*self.gamma**2*self.I**2 if self.I>1 else 0.
        worst=self.B*N*1.+self.kdrift*self.Gt[max(CUTS)]
        self.eps=eps if eps is not None else S['epsilon_factor']*worst
        assert self.eps>worst,'denominator must be positive for every feasible (b, mu)'
        self.ul=np.array([l['ul_mbps'] for l in links]);self.dl=np.array([l['dl_mbps'] for l in links])
        self.bmax=S['b_max']

    # ---------------------------------------------------------------- true objective
    def denom(self,b,cuts):return self.eps-self.B*np.sum(1./np.asarray(b,float))-self.kdrift*self.Gt[int(np.max(cuts))]
    def theta(self,b,cuts):
        t=self.c.T_parts(cuts,b,self.links);return (t['TS']+t['TA']/self.I)/self.denom(b,cuts),t

    # ---------------------------------------------------------------- P1: batch sizes (Prop.1)
    def solve_bs(self,b,cuts):
        """Fix mu and T (T3..T6 from the current b, mu); Newton-Jacobi root of dTheta'/db = 0, then the
        candidate set {1, floor(bh), ceil(bh), floor(kappa)} (all within R3/R4 and b_max)."""
        cuts=np.asarray(cuts);N=self.N;i=np.arange(N);c=self.c;Lc=int(cuts.max())
        t=c.T_parts(cuts,b,self.links)
        Ci=c.server_per_sample(cuts)
        server_const=c.adam*(np.sum(c.cpar[Lc]-c.cpar[cuts])+c.total_params-c.cpar[Lc])/c.fs
        D=t['T3']+t['T4']+(t['T5']+t['T6'])/self.I+server_const
        A=self.eps-self.kdrift*self.Gt[Lc];B=self.B
        s3=c.cp[cuts]/c.f+(c.act[cuts]+17)*8/(self.ul*1e6);k3=24*8/(self.ul*1e6)
        s4=(c.act[cuts]+8)*8/(self.dl*1e6)+c.back*c.cp[cuts]/c.f;k4=24*8/(self.dl*1e6)+c.adam*c.cpar[cuts]/c.f
        kappa=np.minimum(self.bmax,np.minimum((t['T3']-k3)/s3,(t['T4']-k4)/s4)) # Prop.1 kappa_i (C4 -> b_max)
        kappa=kappa*(1+1e-12)                                                   # float slack for the binding client
        obj=lambda bb:(np.sum(bb*Ci)+D)/(A-B*np.sum(1./bb))
        # Newton-Jacobi (projected on b>=1): coordinate equations of Eq.52 multiplied by b_i^2:
        #   q_i(x) = C_i A'_i x^2 - 2 C_i B x - (S'_i + D) B = 0,  A'_i = A - B sum_{k!=i} 1/b_k, S'_i = sum_{k!=i} b_k C_k
        x=np.maximum(np.asarray(b,float),1.);its=0
        for its in range(1,SETTINGS['newton_max_iter']+1):
            Ap=A-B*(np.sum(1./x)-1./x);Sp=np.sum(x*Ci)-x*Ci
            assert (Ap>0).all()                                     # guaranteed by the epsilon rule
            y=np.maximum(x,B/Ap+1e-9)                               # right of the vertex of convex q_i
            for _ in range(100):                                    # scalar Newton per coordinate
                q=Ci*Ap*y**2-2*Ci*B*y-(Sp+D)*B;dq=2*Ci*Ap*y-2*Ci*B
                ny=y-q/dq
                if np.max(np.abs(ny-y)/np.maximum(1,y))<SETTINGS['newton_tol']:y=ny;break
                y=ny
            y=np.minimum(np.maximum(y,1.),1e9)
            done=np.max(np.abs(y-x)/np.maximum(1,x))<SETTINGS['newton_tol'];x=y
            if done:break
        bhat=x
        # one-time rounding with Prop.1 candidates, coordinate-wise in client order
        cur=np.clip(np.round(np.minimum(bhat,np.floor(kappa))),1,None)
        for k in range(N):
            cand={1,math.floor(bhat[k]),math.ceil(bhat[k]),math.floor(kappa[k])}
            cand=[v for v in cand if 1<=v<=max(1,math.floor(kappa[k]))]
            best=None
            for v in sorted(cand):
                cur[k]=v;val=obj(cur)
                if best is None or val<best[0]-1e-15:best=(val,v)
            cur[k]=best[1]
        return cur.astype(int),dict(bhat=bhat.tolist(),kappa=kappa.tolist(),newton_jacobi_sweeps=its,theta_fixedT=float(obj(cur)))

    # ---------------------------------------------------------------- P2: cut selection (Dinkelbach)
    def _grid(self):
        if not hasattr(self,'_mu'):
            self._mu=np.array(list(itertools.product(CUTS,repeat=self.N)),dtype=np.int64)
        return self._mu

    def solve_ms(self,b):
        """min_mu N(mu)/D(mu) with b fixed. Dinkelbach: lambda <- N/D of argmin_mu N - lambda D; the inner
        parametric problem (the MILP of the paper) is solved exactly by enumerating the 3^N cut vectors."""
        c=self.c;b=np.asarray(b,float);N=self.N;mu=self._grid();i=np.arange(N)
        tab=lambda f:np.stack([f(cc) for cc in CUTS],1)                     # (N, |CUTS|)
        a3=tab(lambda cc:c.fp(i,cc,b)+c.ul(cc,b,self.ul));a4=tab(lambda cc:c.dl(cc,b,self.dl)+c.bp(i,cc,b))
        a5=tab(lambda cc:c.model_up(cc,self.ul)+0*b);a6=tab(lambda cc:c.model_dn(cc,self.dl)+0*b)
        sv=tab(lambda cc:b*c.server_per_sample(cc)-c.adam*c.cpar[cc]/c.fs)
        col=mu-min(CUTS);g=lambda a:a[i,col]                                # (M, N)
        Lc=mu.max(1)
        num=(g(a3).max(1)+g(a4).max(1)+(g(a5).max(1)+g(a6).max(1))/self.I
             +g(sv).sum(1)+c.adam*(N*c.cpar[Lc]+c.total_params-c.cpar[Lc])/c.fs)
        den=self.eps-self.B*np.sum(1./b)-self.kdrift*self.Gt[Lc]
        assert (den>0).all()
        lam=num[0]/den[0];its=0
        for its in range(1,100):
            k=int(np.argmin(num-lam*den));F=num[k]-lam*den[k]
            lam_new=num[k]/den[k]
            if abs(F)<=SETTINGS['dinkelbach_tol']*max(1,abs(lam)):lam=lam_new;break
            lam=lam_new
        assert k==int(np.argmin(num/den)) or abs(num[k]/den[k]-np.min(num/den))<=1e-12*abs(np.min(num/den))
        return mu[k].copy(),dict(dinkelbach_iters=its,theta=float(lam))

    # ---------------------------------------------------------------- Algorithm 2
    def bcd(self,b0,mu0):
        b=np.asarray(b0,int);mu=np.asarray(mu0,int);prev=self.theta(b,mu)[0];log=[dict(iter=0,theta=prev,b=b.tolist(),cuts=mu.tolist())]
        for it in range(1,SETTINGS['bcd_max_iter']+1):
            b,info=self.solve_bs(b,mu)
            mu,minfo=self.solve_ms(b)
            th=self.theta(b,mu)[0]
            log.append(dict(iter=it,theta=th,b=b.tolist(),cuts=mu.tolist(),newton_sweeps=info['newton_jacobi_sweeps'],dinkelbach=minfo['dinkelbach_iters']))
            if abs(th-prev)<=SETTINGS['bcd_rel_tol']*abs(prev):break
            prev=th
        return b,mu,th,log

    def algorithm2(self,current=None):
        """BCD from the current (b, mu) and from uniform starts (paper gives no initialization); keep the best."""
        starts=[] if current is None else [tuple(map(tuple,current))]
        starts+=[((v,)*self.N,(cc,)*self.N) for v in SETTINGS['multistart_b'] for cc in CUTS]
        best=None;runs=[]
        for b0,m0 in starts:
            b,mu,th,log=self.bcd(b0,m0);runs.append(dict(start_b=list(b0),start_cuts=list(m0),theta=th,b=b.tolist(),cuts=mu.tolist(),bcd_iters=len(log)-1))
            if best is None or th<best[2]-1e-15:best=(b,mu,th,log)
        return best[0],best[1],dict(theta=best[2],eps=self.eps,B=self.B,kdrift=self.kdrift,Gt=self.Gt.tolist(),bcd_log=best[3],multistart=runs)
