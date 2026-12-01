"""Bounded CUDA equivalence plus all200-round model-free controller feasibility."""
import copy
from types import SimpleNamespace
from common import B,admit,frozen,protected,read,save,require_cuda,public_functions
from adaptation import Planner,profile,migrate,FULL_LOCAL


def main():
    frozen();protected();admission=admit()
    import torch
    import torch.nn.functional as F
    from models.model import FullModel
    from paper_control.hsfl_control import ClientResource,optimize,resource_allocation
    device=require_cuda();torch.manual_seed(123)
    full=FullModel('resnet18_cifar').to(device)
    metadata,costs=profile(full,device)
    save(B/'verification/operation_profiles.json',metadata)
    native=public_functions();reference=copy.deepcopy(full)
    refopt=torch.optim.SGD(reference.parameters(),lr=.01,momentum=.9,nesterov=True,weight_decay=.0001)
    node=None;checks=[]
    # Every split boundary is compared with the unsplit network across cut changes.
    # Perturb weights between steps to emulate aggregation while keeping momentum.
    for step,cut in enumerate((3,1,5,6,2,4,3,3)):
        node=migrate(full,node,cut,.01)
        x=torch.randn(2,3,32,32,device=device);y=torch.tensor([step%10,(step+3)%10],device=device)
        refopt.zero_grad();ref_loss=F.cross_entropy(reference(x),y);ref_loss.backward();refopt.step()
        for opt in node['optimizers']:opt.zero_grad()
        bottom=node['models'][0];z=bottom(x)
        if cut==FULL_LOCAL:
            loss=F.cross_entropy(z,y);loss.backward();node['optimizers'][0].step()
        else:
            owner=SimpleNamespace(server_net=node['models'][1],optimizer_server=node['optimizers'][1],criterion=F.cross_entropy)
            loss,grad,_=native.hsfl_server(owner,z.detach().requires_grad_(True),y)
            z.backward(grad);node['optimizers'][0].step()
        state={};moments={}
        for model,opt in zip(node['models'],node['optimizers']):
            state.update(model.state_dict())
            moments.update({name:opt.state[p]['momentum_buffer'] for name,p in model.named_parameters()})
        error=max(float((v-reference.state_dict()[k]).abs().max()) for k,v in state.items())
        moment=max(float((moments[k]-refopt.state[p]['momentum_buffer']).abs().max()) for k,p in reference.named_parameters())
        assert error<1e-6 and moment<1e-6,(cut,error,moment)
        checks.append(dict(cut=cut,state_max_error=error,momentum_max_error=moment,lifecycle=node['lifecycle']))
        with torch.no_grad():
            for k in state:
                if state[k].is_floating_point():state[k].mul_(.999)
            full.load_state_dict(state);reference.load_state_dict(state)
        print('cut_migration_pass',cut,error,moment,flush=True)
    del node,full,reference,refopt
    # Unequal local batches: public N/b gradient, proportional LR and weighted bottom average.
    bottom=torch.nn.Linear(4,5).to(device);top=torch.nn.Linear(5,3).to(device)
    left=[copy.deepcopy(bottom) for _ in range(2)];expected=[copy.deepcopy(bottom) for _ in range(2)]
    expected_top=copy.deepcopy(top);sizes=[2,3];xs=[torch.randn(n,4,device=device) for n in sizes]
    ys=[torch.arange(n,device=device)%3 for n in sizes]
    for m,x,y,n in zip(expected,xs,ys,sizes):
        opt=torch.optim.SGD(m.parameters(),lr=.1*n/3)
        F.cross_entropy(expected_top(m(x)),y).backward();opt.step();expected_top.zero_grad()
    graphs=[m(x) for m,x in zip(left,xs)]
    workers=[SimpleNamespace(config=SimpleNamespace(neighbor_paras=[z.detach(),y])) for z,y in zip(graphs,ys)]
    native.merge(None,top,torch.optim.SGD(top.parameters(),lr=.1),[0,1],sizes,workers,device)
    for m,z,w,n in zip(left,graphs,workers,sizes):
        opt=torch.optim.SGD(m.parameters(),lr=.1*n/3);z.backward(w.config.grad_in);opt.step()
    error=max(float((a-b).abs().max()) for m,r in zip(left,expected) for a,b in zip(m.parameters(),r.parameters()))
    assert error<1e-6
    state={k:sum(m.state_dict()[k]*(n/5) for m,n in zip(expected,sizes)) for k in bottom.state_dict()}
    native.hsfl_average(SimpleNamespace(global_model=bottom,device=device),[m.state_dict() for m in left],[{},{}],[.4,.6])
    averaged=max(float((v-state[k]).abs().max()) for k,v in bottom.state_dict().items());assert averaged<1e-6
    bn=torch.nn.BatchNorm1d(3).to(device);states=[copy.deepcopy(bn.state_dict()) for _ in range(2)]
    states[0]['num_batches_tracked'].fill_(2);states[1]['num_batches_tracked'].fill_(4)
    native.hsfl_average(SimpleNamespace(global_model=bn,device=device),states,[{},{}],[.5,.5])
    assert int(bn.num_batches_tracked)==3
    save(B/'verification/numerical_checks.json',dict(status='passed',admission=admission,
         cut_migration=checks,unequal_batch_gradient_and_LR_max_error=error,weighted_bottom_max_error=averaged,
         integer_buffer_average=3,CUDA_only=True))
    system_all=read(B/'inputs/system.json');plans={}
    for method in ('MergeSFL','HSFL'):
        planner=Planner(metadata,costs);series=[]
        for rid in range(1,201):
            system=dict(system_all,links=system_all['round_links'][str(rid)])
            plan=planner.plan(method,system,rid);planner.completed(plan['selected_clients']);series.append(plan)
            assert all(1<=b<=128 for b in plan['batch_sizes'].values())
            if method=='MergeSFL':
                assert plan['decision']['kl']<=.05+1e-12 and sum(plan['batch_sizes'].values())<=1280
            else:assert sum(plan['server_shares_flops_s'].values())<=20e12*(1+1e-12)
            if rid%20==0:print('control_trace',method,rid,flush=True)
        plans[method]=series;save(B/'verification'/(method+'_control200.json'),series)
    # Changed network must change the strategy; identical decisions in the reference
    # environment alone are not evidence that a controller is disabled.
    fast=dict(system_all,links=[dict(ul_mbps=1e6,dl_mbps=1e6) for _ in range(10)])
    changed={method:Planner(metadata,costs).plan(method,fast,1) for method in plans}
    assert changed['MergeSFL']['batch_sizes']!=plans['MergeSFL'][0]['batch_sizes']
    assert changed['HSFL']['cuts']!=plans['HSFL'][0]['cuts']
    split_clients=[ClientResource(i,3000,.01e12,1e12,1e12) for i in range(10)]
    fixture=optimize(split_clients,costs,20e12,{i:128 for i in range(10)},max_iterations=64)
    assert any(cut!=6 for cut in fixture['selected']['cuts'].values())
    shares,level=resource_allocation(split_clients,{i:costs[2] for i in range(10)},20e12)
    assert abs(sum(shares.values())/20e12-1)<1e-6 and level>0
    save(B/'verification/control_checks.json',dict(status='passed',trace_rounds_per_method=200,
        first_plans={m:s[0] for m,s in plans.items()},changed_network=changed,synthetic_split_fixture=fixture,
        paper_KL_and_capacity_constraints=True,reference_full_local_choices_are_allowed=True))
    frozen();protected();print('all adaptive verification passed',flush=True)


if __name__=='__main__':main()
