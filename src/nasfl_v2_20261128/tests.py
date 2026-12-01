import copy
import math
from types import SimpleNamespace
import numpy as np
import pytest
from nasfl_v2_20261128.config import DEFAULTS
from nasfl_v2_20261128.controller import Controller
from nasfl_v2_20261128.events import simulate,slack
from nasfl_v2_20261128.selection import allocate,budgets

def system():
    return dict(client_forward_flops_per_sample=1e9,auxiliary_forward_flops_per_sample=1e7,
        server_forward_flops_per_sample=2e9,saved_server_input_gradient_flops_per_sample=2e8,
        client_params=10000,server_params=20000,auxiliary_params=10000,backward_multiplier=2.,adam_flops_per_param=14.,
        client_tflops=[1.5]*3,server_tflops=.1,propagation_s=0.,client_model_state_bytes=10000,client_floating_state_elements=2000)

def test_round_batch_conservation_and_tail():
    for ratio in [.01,.015,.025,.333,1.]:
        a,m=budgets(ratio,[128]*23+[56])
        count=max(30,round(ratio*3000));assert sum(a)==count
        assert sum(m)==min(count,max(30,math.ceil(.1*count)))
        assert all(0<=mm<=aa<=nn for mm,aa,nn in zip(m,a,[128]*23+[56]))
    assert allocate(2,[1,1,1])==[1,1,0]
    assert allocate(0,[0,0])==[0,0]

def test_nonblocking_fcfs_queue_and_no_gradient_bytes():
    s=system();links=[dict(ul_mbps=1.,dl_mbps=1.)]*3
    r=simulate(s,links,[1.]*3,[128,56],True,3)
    for cid in range(3):
        a,b=[x for x in r['jobs'] if x['client_id']==cid]
        assert b['client_forward_start_s']==a['client_compute_done_s']
        assert b['client_forward_start_s']<a['download_end_s']
        assert b['upload_start_s']>=a['upload_tx_end_s']
    assert all(x['gradient_download_bytes']==0 for x in r['jobs'])
    assert r['training_time']>=max(x['server_end_s'] for x in r['jobs'])
    assert r['round_time']==r['training_time']+r['aggregation']['total_s']
    ordered=sorted(r['jobs'],key=lambda x:x['server_start_s'])
    assert [(x['sd_receive_complete_s'],x['client_id'],x['batch_id']) for x in ordered]==sorted((x['sd_receive_complete_s'],x['client_id'],x['batch_id']) for x in ordered)
    assert r['total_server_queue_wait_s']>0
    assert simulate(s,links,[1.]*3,[128,56],True,3)==r

def test_splitfed_coupled_dependency_and_payload():
    s=system();links=[dict(ul_mbps=10.,dl_mbps=10.)]*3
    r=simulate(s,links,[1.]*3,[128,56],False,1,True)
    for cid in range(3):
        a,b=[x for x in r['jobs'] if x['client_id']==cid]
        assert b['client_forward_start_s']>=a['download_end_s']+a['client_backward_s']
        assert a['gradient_download_bytes']==128*131072

def test_prediction_does_not_consult_future_trace():
    s=system();links=[dict(ul_mbps=10.,dl_mbps=10.)]*3
    a=simulate(s,links,[.5]*3,[128,56],False,1)
    s['round_links']={'999':[dict(ul_mbps=.001,dl_mbps=.001)]*3}
    assert simulate(s,links,[.5]*3,[128,56],False,1)==a

def test_slack_shared_queue_global_bound_and_tie():
    s=system();links=[dict(ul_mbps=x,dl_mbps=x) for x in [1.,100.,100.]]
    predict=lambda x:simulate(s,links,x,[128,56],True,8)['round_time']
    final,info=slack([.5,.1,.1],predict)
    assert predict(final)<=predict([.5,.1,.1])+1e-9
    assert all(a<=b<=1 for a,b in zip([.5,.1,.1],final))
    assert final[1]>.1 and final[2]>.1
    assert slack([.5,.1,.1],predict)==(final,info)

def run_window(gap,ce,controller=None,predict=None,start=1,end=7):
    c=controller or Controller(2,3000,DEFAULTS['controller'])
    p=predict or (lambda x:max(x))
    for rid in range(start,end+1):
        rows=c.update(rid,[dict(count=30,gap=gap,server_ce=ce,local_samples=3000)]*2,10.,p)
    return c,rows

def test_first_window_exact_and_joint_decrease():
    c,r=run_window(.01,1.,end=6);assert c.minimum==[1.,1.]
    c,r=run_window(.01,1.,c,start=7,end=7);assert c.minimum==[.95,.95]
    assert all(x['decision']=='decrease' for x in r)
    assert all(x['window_start_round']==3 and x['window_end_round']==7 for x in r)

def test_controller_gap_small_and_no_time_gain():
    c,r=run_window(.01,1.,predict=lambda x:1.);assert c.minimum==[1.,1.]
    assert all('no_predicted' in x['reason'] for x in r)

def test_controller_relative_improvement_and_hold_band():
    c,r=run_window(1.,1.,end=2)
    c,r=run_window(.5,1.,c,start=3,end=7);assert c.minimum==[.95,.95]
    c,r=run_window(1.,1.);assert c.minimum==[1.,1.]

def test_controller_recovery_priority_and_observation_time():
    c,r=run_window(.01,1.);assert c.trial==[True]*2
    c,r=run_window(.02,2.,c,start=8,end=11);assert c.minimum==[.95,.95]
    c,r=run_window(.02,2.,c,start=12,end=12)
    assert c.minimum==[1.,1.] and all(x['decision']=='recover' for x in r)
    assert all(x['learning_efficiency']<0 for x in r)

def test_controller_ce_unsafe_without_previous_trial_no_recovery():
    c,r=run_window(.01,1.,end=2);c,r=run_window(.01,2.,c,start=3,end=7)
    assert c.minimum==[1.,1.] and all(x['decision']=='hold' for x in r)

def test_controller_monitoring_floor_missing_and_ema():
    c=Controller(2,30,DEFAULTS['controller']);c,r=run_window(.01,1.,c)
    assert c.minimum==[1.,1.] and all(x['reason']=='monitoring_floor' for x in r)
    before=list(c.ema_gap)
    r=c.update(8,[dict(count=0,gap=None,server_ce=None,local_samples=30)]*2,10.,lambda x:max(x))
    assert c.ema_gap==before and all(x['observation_missing'] for x in r)

def test_cuda_selection_monitoring_hard_easy_cache_and_kd():
    import torch
    from nasfl_v2_20261128.selection import choose
    from nasfl_v2_20261128.kd import Cache,distill
    assert torch.cuda.is_available()
    h=torch.linspace(0,1,128,device='cuda');state=torch.cuda.get_rng_state().clone()
    a,m,k=choose(h,30,10,'monitoring_hard_random',(1,0,0))
    b,_,_=choose(h,30,10,'monitoring_hard_random',(1,0,0))
    assert torch.equal(a,b) and m.sum()==10 and len(torch.unique(a))==30
    assert k['monitoring']+k['hard']+k['random_easy']==30
    assert torch.equal(state,torch.cuda.get_rng_state())
    full,_,_=choose(h,128,10,'all',(1,0,0));assert len(torch.unique(full))==128
    cache=Cache();cache.begin(1);t=torch.tensor([[4.,0.],[0.,4.]],device='cuda')
    cache.put([10,20],t,1);idx,teacher=cache.targets([10],t.device);assert not len(idx)
    cache.rotate();cache.begin(2);idx,teacher=cache.targets([20,30,10],t.device)
    assert idx.tolist()==[0,2] and teacher.argmax(1).tolist()==[1,0]
    cache.rotate();cache.begin(3);idx,teacher=cache.targets([10,20],t.device);assert not len(idx)
    student=torch.zeros(2,2,device='cuda',requires_grad=True);labels=torch.tensor([0,0],device='cuda')
    loss,n=distill(student,t,labels);assert n==1;loss.backward()
    assert torch.count_nonzero(student.grad[1])==0 and torch.count_nonzero(student.grad[0])>0
    loss,n=distill(student,torch.tensor([[0.,4.],[0.,4.]],device='cuda'),labels)
    assert n==0 and float(loss)==0 and torch.isfinite(loss)

def test_cuda_decoupled_full_batch_gradient_and_pre_step_teacher():
    import torch
    from nasfl_v2_20261128.learning import Executor
    from nasfl_v2_20261128.kd import Cache
    from nasfl_v2_20261128.config import METHODS
    from lightweight_aux.architectures import build_auxiliary
    from utils.sflv2 import _optimizer
    from utils.na_sfl_train import model_digest
    backbone=torch.nn.Conv2d(3,128,1).cuda();aux=build_auxiliary('MLP128').cuda()
    node=SimpleNamespace(model=backbone,observer=aux,optimizer=torch.optim.Adam(backbone.parameters()),observer_optimizer=torch.optim.Adam(aux.parameters()),observer_steps=0,version=0)
    server=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(128,10)).cuda()
    top=SimpleNamespace(model=server,optimizer=torch.optim.Adam(server.parameters()),version=0)
    owner=SimpleNamespace(clients=[node],server=top,device=torch.device('cuda:0'))
    batch=(torch.randn(4,3,16,16),torch.tensor([1,2,3,4]),torch.tensor([101,102,103,104]))
    cache=Cache()
    cache.round=2;cache.previous={101:dict(round_id=2,server_logits=torch.tensor([0.,9.,0.,0.,0.,0.,0.,0.,0.,0.]))};cache.begin(3)
    executor=Executor(owner,{(0,0):batch},3,METHODS['V2-A4'],[cache])
    before=model_digest(backbone);meta=executor.client(dict(client_id=0,batch_id=0,server_samples=1,monitoring_budget=1))
    assert before!=model_digest(backbone) and node.observer_steps==1
    packet=executor.packets[0,0];assert len(packet['ids'])==1 and not packet['sd'].requires_grad
    snapshot=packet['sd'].clone();teacher=packet['aux_logits'].clone()
    executor.server(dict(client_id=0,batch_id=0,server_samples=1))
    assert torch.equal(packet['sd'],snapshot) and torch.equal(packet['aux_logits'],teacher)
    assert executor.records[0,0]['samples']==4 and executor.records[0,0]['server_gradient_bytes']==0
    assert meta['kd_s2a_count']==1
    assert all(p.grad is not None for p in server.parameters())

def test_cuda_evaluation_independent_modes(tmp_path,monkeypatch):
    import torch
    import nasfl_v2_20261128.evaluation as evaluation
    class Observer(torch.nn.Module):
        def __init__(self,cid):super().__init__();self.register_buffer('cid',torch.tensor(cid,device='cuda'))
        def forward(self,z):
            a=torch.zeros(len(z),10,device=z.device);a[z[:,0].long()%2==0,0 if int(self.cid)==0 else 1]=10.;return a
    class Server(torch.nn.Module):
        def forward(self,z):
            a=torch.zeros(len(z),10,device=z.device);a[:,1]=1.;return a
    def loader(images,labels,ids,*args):
        for start in range(0,len(ids),128):
            a=ids[start:start+128];yield torch.tensor(a,dtype=torch.float32)[:,None],torch.ones(len(a),dtype=torch.long),a
    monkeypatch.setattr(evaluation,'build_loader',loader)
    nodes=[SimpleNamespace(model=torch.nn.Identity().cuda(),observer=Observer(i)) for i in range(10)]
    owner=SimpleNamespace(clients=nodes,server=SimpleNamespace(model=Server().cuda()),device=torch.device('cuda:0'),_seed=lambda *x:42)
    partition=dict(ids=[list(range(i*1000,(i+1)*1000)) for i in range(10)])
    result,rows,classes=evaluation.evaluate(owner,[None,None,np.arange(10000)[:,None],np.ones(10000)],partition,False,tmp_path,1)
    assert result['server_only_accuracy']==100 and result['local_only_accuracy']==45 and result['early_exit_accuracy']==95
    assert sum(x['server_correct'] for x in classes)==10000
