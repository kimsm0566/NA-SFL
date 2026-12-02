"""CPU-only controls: no model forward/backward on real modules (shapes via meta)."""
import math
import torch
from nasfl_align_20261130.config import METHODS,ETF
from nasfl_align_20261130.modules import simplex_etf,build_aux,etf_server_classifier,transmitted_state,ETFHead
from nasfl_align_20261130.alignment import local_metrics,global_metrics,probe_ids
from nasfl_align_20261130.system import aux_cost,method_system,server_delta

def test_etf_geometry():
    m=simplex_etf(10,512,123).double()
    assert m.shape==(512,10)
    g=m.T@m
    assert torch.allclose(torch.diagonal(g),torch.ones(10,dtype=torch.float64),atol=1e-6)
    off=g[~torch.eye(10,dtype=torch.bool)]
    assert torch.allclose(off,torch.full_like(off,-1/9),atol=1e-6)
    assert torch.allclose(m.sum(1),torch.zeros(512,dtype=torch.float64),atol=1e-6)
    assert torch.equal(simplex_etf(10,512,123),simplex_etf(10,512,123))

def test_etf_head_math_is_scaled_cosine():
    etf=simplex_etf(10,512,1);h=ETFHead(etf,10.,True)
    x=etf[:,3].unsqueeze(0)*7.
    logit=h(x)  # tiny functional check of the head formula only
    assert torch.allclose(logit[0,3],torch.tensor(10.),atol=1e-4)
    assert torch.allclose(logit[0,0],torch.tensor(-10/9),atol=1e-4)
    assert math.log(1+9*math.exp(-10*10/9))<2e-4

def test_aux_shapes_and_params_meta():
    etf=simplex_etf(10,512,1).to('meta')
    expect={'tiny':128*512+512+1,'small':128*256+512+256*512+512+1,
            'medium':128*256*9+512+256*512+512+1,'medium_pool2':128*256*9+512+1024*512+512+1}
    for kind,n in expect.items():
        with torch.device('meta'):a=build_aux(dict(aux=kind,head='etf'),etf,ETF)
        assert sum(p.numel() for p in a.parameters())==n,kind
        assert tuple(a(torch.empty(4,128,16,16,device='meta')).shape)==(4,10)
        assert all(not k.endswith('.etf') for k in transmitted_state(a))
    with torch.device('meta'):a=build_aux(dict(aux='medium',head='linear'))
    assert sum(p.numel() for p in a.parameters())==128*256*9+512+256*512+512+5130

def test_server_head_meta():
    etf=simplex_etf(10,512,1).to('meta')
    with torch.device('meta'):c=etf_server_classifier(etf,ETF)
    assert tuple(c(torch.empty(2,512,device='meta')).shape)==(2,10)
    dflops,dparams=server_delta(simplex_etf(10,512,1),ETF)
    assert dparams==512*512+512+1-(512*10+10) and dflops>0

def test_system_bytes():
    base=dict(client_model_state_bytes=2709328,client_floating_state_elements=677312,server_forward_flops_per_sample=537896970,
        server_params=10498570,auxiliary_params=4195722,auxiliary_forward_flops_per_sample=8391434)
    etf=simplex_etf(10,512,1)
    a0=method_system(base,METHODS['AL-A0'],etf,ETF)
    assert a0['client_model_state_bytes']==base['client_model_state_bytes']
    assert a0['auxiliary_params']==4195722 and a0['auxiliary_forward_flops_per_sample']==8391434
    avg=method_system(base,METHODS['AL-AuxAvg'],etf,ETF)
    assert avg['client_model_state_bytes']==base['client_model_state_bytes']+4195722*4
    med=method_system(base,METHODS['AL-Med-ETF'],etf,ETF)
    assert med['auxiliary_state_bytes']<0.12*avg['auxiliary_state_bytes']
    assert med['server_params']>base['server_params']

def test_alignment_metric():
    torch.manual_seed(0);y=torch.arange(10).repeat_interleave(20)
    centers=torch.randn(10,2048)*5
    same=[centers[y]+.1*torch.randn(200,2048) for _ in range(4)]
    shifted=[centers[y]@torch.linalg.qr(torch.randn(2048,2048))[0]*(i>0)+centers[y]*(i==0)+.1*torch.randn(200,2048) for i in range(4)]
    a,_=local_metrics(same,y);b,_=local_metrics(shifted,y)
    assert a['misalignment_ratio']<.1<b['misalignment_ratio'] and a['same_class_inter_client_cos']>.99
    g=global_metrics(same[0],y);assert g['global_within_between_ratio']<.1

def test_probe_balanced():
    labels=torch.arange(10).repeat(1000).numpy()
    ids=probe_ids(labels,100,42)
    assert len(set(ids.tolist()))==1000 and all((labels[ids]==k).sum()==100 for k in range(10))

def test_a0_is_v2_a0():
    from nasfl_v2_20261128.config import METHODS as V2
    m=METHODS['AL-A0'];assert {k:m[k] for k in V2['V2-A0']}==V2['V2-A0'] and not m['aux_fedavg'] and not m['server_etf']


def test_fixed_budget_sweep_methods():
    base=METHODS['AL-Med-ETF']
    for r in (50,25,10):
        m=METHODS[f'FB-S{r}-Med-ETF']
        assert m['fixed_budget']==[r/100]*3+[1.]*7 and m['selection']=='random'
        assert not m['controller'] and not m['mkd'] and not m['coupled']
        assert {k:v for k,v in m.items() if k not in ('fixed_budget','selection')}=={k:v for k,v in base.items() if k!='selection'}
    from nasfl_v2_20261128.selection import budgets
    sel,mon=budgets(.1,[128]*23+[56]);assert sum(sel)==300 and sum(mon)==30


def test_deadline_matched_budget():
    m=METHODS['FB-EQ-Med-ETF'];assert m['fixed_budget']==[.1]*3+[.5]*4+[1.]*3 and m['selection']=='random'


def test_deadline_budgets_and_rho_rules():
    from nasfl_align_20261130.deadline import Deadline
    links=[dict(ul_mbps=10.)]*3+[dict(ul_mbps=50.)]*4+[dict(ul_mbps=100.)]*3
    d=Deadline(.25,[128]*23+[56],links)
    assert abs(d.rho0-2.)<1e-12
    c=d.budgets();assert [round(x,6) for x in c]==[.2]*3+[1.]*7
    st=lambda ce:[dict(count=30,server_ce_sum=30*ce)]*10
    d.update(1,links,st(2.));d.update(2,links,st(2.))
    for r in range(3,8):d.update(r,links,st(1.995))   # <1% improvement -> shrink
    assert abs(d.rho-1.6)<1e-12
    for r in range(8,13):d.update(r,links,st(2.2))    # >5% worse -> recover
    assert abs(d.rho-2.)<1e-12
    d.rho=.26
    for r in range(13,18):d.update(r,links,st(2.2))
    assert d.rho==.25
    d.rho=.25;assert min(d.budgets())==.05


def test_etf_selection_quota_and_top_fraction():
    import torch
    from nasfl_align_20261130.deadline import choose_etf
    y=torch.tensor([0]*60+[1]*40);s=torch.rand(100,generator=torch.Generator().manual_seed(0))
    sel,mask,comp=choose_etf(s,y,50,5,(1,2,3))
    assert len(sel)==50 and int(mask.sum())==5 and comp['monitoring']==5
    rest=sel[5:];assert abs(int((y[rest]==0).sum())-27)<=1     # class quota ~ proportional (54:41 available)
    assert comp['hard']+comp['random_easy']==45 and abs(comp['hard']-36)<=1
    again,_,_=choose_etf(s,y,50,5,(1,2,3));assert torch.equal(sel,again)


def test_etf_distance_hook():
    import torch
    from nasfl_align_20261130 import deadline as dt
    from nasfl_align_20261130.modules import ConvAux,simplex_etf
    aux=ConvAux('medium','etf',simplex_etf(10,512,1));h=dt.hook_observer(aux)
    z=torch.randn(4,128,16,16);aux(z);dt.CONTEXT['labels_cpu']=torch.tensor([0,1,2,3])
    dt.score_from_context(torch.device('cpu'));s=dt.CONTEXT['score']
    assert s.shape==(4,) and bool(((s>=0)&(s<=2)).all());h.remove()
