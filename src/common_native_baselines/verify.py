"""New, bounded GPU1 numerical checks; no legacy GPU regression suite."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from common import B, admit, durable_progress, frozen, protected, public_functions, read, require_cuda, save


def main():
    frozen(); protected(); admission=admit()
    import torch
    from torch import nn
    import torch.nn.functional as F
    device=require_cuda(); native=public_functions()
    out=B/'verification'; out.mkdir()
    torch.manual_seed(101)
    # Independent local mean losses give an external reference for the public N/b gradient rule.
    top=nn.Linear(4,3).to(device)
    reference=copy.deepcopy(top)
    xs=[torch.randn(n,4,device=device) for n in (2,3)]
    ys=[torch.arange(n,device=device)%3 for n in (2,3)]
    expected=[]
    for x,y in zip(xs,ys):
        z=x.detach().clone().requires_grad_()
        expected.append(torch.autograd.grad(F.cross_entropy(reference(z),y),z)[0])
    refopt=torch.optim.SGD(reference.parameters(),lr=.1)
    refopt.zero_grad(); F.cross_entropy(reference(torch.cat(xs)),torch.cat(ys)).backward(); refopt.step()
    workers=[SimpleNamespace(config=SimpleNamespace(neighbor_paras=[x,y])) for x,y in zip(xs,ys)]
    opt=torch.optim.SGD(top.parameters(),lr=.1)
    native.merge(None,top,opt,[0,1],[2,3],workers,device)
    gradient_error=max(float((w.config.grad_in-g).abs().max()) for w,g in zip(workers,expected))
    top_error=max(float((a-b).abs().max()) for a,b in zip(top.parameters(),reference.parameters()))
    assert gradient_error<1e-6 and top_error==0
    # Private split Nesterov updates must equal a single unsplit optimizer, including moments.
    bottom=nn.Sequential(nn.Linear(4,5),nn.ReLU()).to(device)
    tail=nn.Linear(5,3).to(device)
    joined=nn.Sequential(copy.deepcopy(bottom),copy.deepcopy(tail))
    config=dict(lr=.01,momentum=.9,nesterov=True,weight_decay=.0001)
    bo=torch.optim.SGD(bottom.parameters(),**config); so=torch.optim.SGD(tail.parameters(),**config)
    jo=torch.optim.SGD(joined.parameters(),**config)
    for _ in range(3):
        x=torch.randn(7,4,device=device); y=torch.arange(7,device=device)%3
        jo.zero_grad(); F.cross_entropy(joined(x),y).backward(); jo.step()
        z=bottom(x)
        node=SimpleNamespace(server_net=tail,optimizer_server=so,criterion=F.cross_entropy)
        _,grad,_=native.hsfl_server(node,z.detach().requires_grad_(True),y)
        z.backward(grad); bo.step(); bo.zero_grad()
    split_error=max(float((a-b).abs().max()) for a,b in zip([*bottom.parameters(),*tail.parameters()],joined.parameters()))
    moment_error=max(float((o.state[p]['momentum_buffer']-jo.state[q]['momentum_buffer']).abs().max())
                     for m,o,ref in ((bottom,bo,joined[0]),(tail,so,joined[1]))
                     for p,q in zip(m.parameters(),ref.parameters()))
    assert split_error==moment_error==0
    full=nn.BatchNorm1d(3).to(device)
    states=[copy.deepcopy(full.state_dict()) for _ in range(2)]
    states[0]['num_batches_tracked'].fill_(2); states[1]['num_batches_tracked'].fill_(4)
    native.hsfl_average(SimpleNamespace(global_model=full,device=device),states,[{},{}],[.5,.5])
    assert int(full.num_batches_tracked)==3
    # Replay the exact transient-status pattern responsible for the previous false timeout.
    fixture=out/'watchdog_fixture'; fixture.mkdir()
    save(fixture/'rounds.json',[{'round':1},{'round':2}])
    save(fixture/'status.json',{'status':'running','round':3})
    assert durable_progress(fixture)==2
    from run import simulate_step
    system=read(B/'inputs/system.json')
    merge=simulate_step(system,'MergeSFL',dict.fromkeys(range(10),0.),dict.fromkeys(range(10),128),0,1,list(range(10)))
    hsfl=simulate_step(system,'HSFL',dict.fromkeys(range(10),0.),dict.fromkeys(range(10),128),0,1,list(range(10)))
    assert len({x['server_start_s'] for x in merge})==1
    assert merge[0]['server_start_s']==max(x['sd_receive_complete_s'] for x in merge)
    assert all(x['server_start_s']==x['sd_receive_complete_s'] for x in hsfl)
    assert sum(x['server_share_tflops'] for x in hsfl)==20.
    assert all(x['gradient_received_s']<x['client_complete_s'] for x in merge+hsfl)
    save(out/'numerical_checks.json',dict(status='passed',admission=admission,
        CUDA_device=torch.cuda.get_device_name(0),merge_gradient_max_error=gradient_error,
        merge_top_parameter_max_error=top_error,HSFL_split_parameter_max_error=split_error,
        HSFL_persistent_momentum_max_error=moment_error,native_integer_buffer_average=3,
        durable_watchdog_progress=2,virtual_merge_barrier_and_private_share_checks=True,
        legacy_gpu_regression_suite_executed=False))
    print('new GPU1 numerical checks passed',flush=True)


if __name__=='__main__': main()
