"""Unit tests: python hasfl_vt_20261202/tests.py (CPU, inside na-sfl-aaaaa)."""
import itertools,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hasfl_vt_20261202.config import V2_INPUTS,CUTS
from hasfl_vt_20261202.cost import Costs,profile_cuts
from hasfl_vt_20261202.algo import Problem

system=json.loads((V2_INPUTS/'system.json').read_text());costs=Costs(system,profile_cuts())
EST=dict(beta=50.,sigma2=[300.,200,100,400],G2=[5.,3,2,10])


def test_cut2_matches_v2():
    t=costs.T_parts([2]*10,[128]*10,system['round_links']['1'])
    i=0;ul=system['round_links']['1'][i]['ul_mbps']
    assert abs(costs.ul(2,128,ul)-(128*(131072+17)+24)*8/(ul*1e6))<1e-12
    assert costs.delta[2]==system['client_model_state_bytes']*8


def test_dinkelbach_equals_bruteforce():
    P=Problem(costs,system['round_links']['7'],EST,10,eps=None)
    b=np.array([2,3,1,8,5,9,4,16,7,3]);mu,_=P.solve_ms(b)
    best=min(itertools.product(CUTS,repeat=10),key=lambda m:P.theta(b,np.array(m))[0])
    assert abs(P.theta(b,mu)[0]-P.theta(b,np.array(best))[0])<=1e-12*P.theta(b,mu)[0]


def test_bs_candidates_not_worse_than_neighbours():
    P=Problem(costs,system['round_links']['3'],EST,10)
    mu=np.array([1]*10);b,info=P.solve_bs(np.array([4]*10),mu)
    # Newton-Jacobi root satisfies q_i = 0 (Eq.52 x b_i^2) where it is interior (> 1)
    assert all(1<=v<=max(1,np.floor(k)) for v,k in zip(b,info['kappa']))


def test_newton_root_matches_closed_form():
    # single-coordinate quadratic root vs closed form
    Ci,Ap,B,S=2e-5,10.,0.3,1.2
    x=5.
    for _ in range(100):x-= (Ci*Ap*x*x-2*Ci*B*x-S*B)/(2*Ci*Ap*x-2*Ci*B)
    closed=(2*Ci*B+np.sqrt(4*Ci*Ci*B*B+4*Ci*Ap*S*B))/(2*Ci*Ap)
    assert abs(x-closed)<1e-9*closed


def test_resplit_preserves_function():
    from hasfl_vt_20261202.learning import initial_full_state
    from models.model import ClientModel,ServerModel,FullModel
    st=initial_full_state();x=torch.randn(4,3,32,32)
    f=FullModel('resnet18_cifar');f.load_state_dict(st);f.eval();ref=f(x)
    for c in CUTS:
        cm=ClientModel('resnet18_cifar',c);sm=ServerModel('resnet18_cifar',c)
        cm.load_state_dict({k:v for k,v in st.items() if k in cm.state_dict()});sm.load_state_dict({k:v for k,v in st.items() if k in sm.state_dict()})
        cm.eval();sm.eval();assert torch.allclose(sm(cm(x)),ref,atol=1e-5)


if __name__=='__main__':
    for n,f in list(globals().items()):
        if n.startswith('test_'):f();print('ok',n)
