"""Paper control integration; omitted settings and printed-equation repairs are explicit."""
import copy
import hashlib
from collections import OrderedDict
from types import SimpleNamespace

from common import B, read
import sys
sys.path.insert(0,str(B/'source'))

FULL_LOCAL = 6
MERGE_CUT = 3  # after layer2 == the reference environment's canonical cut2


def split_models(full, cut):
    import torch
    from torch import nn
    if cut == FULL_LOCAL:
        return copy.deepcopy(full), None
    ends = {1:'relu', 2:'layer1', 3:'layer2', 4:'layer3', 5:'avgpool'}
    if cut not in ends: raise ValueError('unknown ResNet residual boundary')
    layers = list(full.features.named_children())
    offset = next(i+1 for i,(name,_) in enumerate(layers) if name == ends[cut])
    class Part(nn.Module):
        def __init__(self, selected, classifier=None):
            super().__init__()
            self.features = copy.deepcopy(nn.Sequential(OrderedDict(selected)))
            if classifier is not None: self.classifier = copy.deepcopy(classifier)
        def forward(self,x):
            x=self.features(x)
            return self.classifier(torch.flatten(x,1)) if hasattr(self,'classifier') else x
    return Part(layers[:offset]),Part(layers[offset:],full.classifier)


def profile(full, device):
    import torch
    from torch import nn
    from torchvision.models.resnet import BasicBlock
    from paper_control.hsfl_control import CutCost
    def count(model,x):
        value=[0]; handles=[]; previous=model.training
        def hook(m,args,y):
            if isinstance(m,nn.Conv2d): value[0]+=y.numel()*(2*m.in_channels//m.groups*m.kernel_size[0]*m.kernel_size[1]+(m.bias is not None))
            elif isinstance(m,nn.Linear): value[0]+=y.numel()*(2*m.in_features+(m.bias is not None))
            elif isinstance(m,nn.BatchNorm2d): value[0]+=y.numel()*7
            elif isinstance(m,(nn.ReLU,BasicBlock)): value[0]+=y.numel()
            elif isinstance(m,nn.AdaptiveAvgPool2d): value[0]+=args[0].numel()
        for m in model.modules(): handles.append(m.register_forward_hook(hook))
        model.eval()
        try:
            with torch.no_grad(): y=model(x)
            return value[0]//len(x),y
        finally:
            for h in handles:h.remove()
            model.train(previous)
    def size(model): return sum(x.numel()*x.element_size() for x in model.state_dict().values())
    x=torch.zeros(1,3,32,32,device=device)
    total,_=count(full,x); metadata={}; costs=[]
    for cut in range(1,7):
        bottom,top=split_models(full,cut)
        cf,z=count(bottom,x)
        sf=0 if top is None else count(top,z)[0]
        assert cf+sf==total
        metadata[cut]=dict(client_forward=cf,server_forward=sf,
            client_params=sum(p.numel() for p in bottom.parameters()),
            server_params=sum(p.numel() for p in top.parameters()) if top else 0,
            model_bytes=size(bottom),activation_bytes=0 if top is None else z.numel()*z.element_size(),
            boundary_shape=None if top is None else list(z.shape[1:]))
        costs.append(CutCost(cut,3.*cf,3.*sf,metadata[cut]['activation_bytes'],size(bottom)))
    assert metadata[MERGE_CUT]['client_forward']==578060288
    assert metadata[MERGE_CUT]['boundary_shape']==[128,16,16]
    return metadata,costs


def migrate(full, old, cut, lr):
    """Move SGD momentum by canonical parameter name across a changing cut."""
    import torch
    if old is not None and old['cut']==cut:
        for opt in old['optimizers']:
            for group in opt.param_groups: group['lr']=lr
        old['lifecycle']=dict(cut_changed=False,optimizer_objects_preserved=True)
        return old
    moments={}
    if old:
        for model,opt in zip(old['models'],old['optimizers']):
            for name,p in model.named_parameters():
                if p in opt.state: moments[name]=copy.deepcopy(opt.state[p])
    bottom,top=split_models(full,cut)
    models=[bottom]+([top] if top is not None else [])
    opts=[torch.optim.SGD(m.parameters(),lr=lr,momentum=.9,nesterov=True,weight_decay=.0001) for m in models]
    for model,opt in zip(models,opts):
        for name,p in model.named_parameters():
            if name in moments: opt.state[p]=moments[name]
    return dict(cut=cut,models=models,optimizers=opts,
                lifecycle=dict(cut_changed=old is not None,optimizer_objects_preserved=False,
                               migrated_parameter_states=len(moments)))


def refine_nonnegative(base,times,v,target,settings):
    """Eq14 completion: minimize increased processing time, then integer repair.

    Printed Delta d is interpreted as a nonnegative increase from aligned batches.
    No artificial fixed-total constraint is imposed. The paper leaves the dual
    implementation unspecified; this convex primal is solved by SLSQP.
    """
    import numpy as np
    from scipy.optimize import minimize
    from paper_control.merge_control import mixed_kl,_integer_repair
    base=np.asarray(base,dtype=int)
    if mixed_kl(base,v,target)<=settings.epsilon:
        return base,dict(solver='already_feasible',kl=mixed_kl(base,v,target))
    unit=max(times); weights=np.asarray(times)/unit/len(base)
    result=minimize(lambda b: float(weights@(b-base)),
                    np.maximum(base,np.full(len(base),settings.max_batch,dtype=float)),
                    method='SLSQP',bounds=[(int(b),settings.max_batch) for b in base],
                    constraints=[dict(type='ineq',fun=lambda b:settings.epsilon-mixed_kl(b,v,target))],
                    options=dict(maxiter=settings.solver_iterations,ftol=1e-11))
    if not np.isfinite(result.x).all(): raise ArithmeticError('nonfinite Eq14 solution')
    integer=np.clip(np.rint(result.x),base,settings.max_batch).astype(int)
    # Bounded one-unit search repairs rounding without violating Delta>=0.
    score=mixed_kl(integer,v,target)
    for _ in range(settings.integer_repair_iterations):
        if score<=settings.epsilon+1e-12: break
        best=None
        for i in range(len(integer)):
            for step in (-1,1):
                candidate=integer.copy(); candidate[i]+=step
                if not base[i]<=candidate[i]<=settings.max_batch: continue
                value=mixed_kl(candidate,v,target)
                if value<score-1e-14 and (best is None or value<best[0]): best=value,candidate
        if best is None: break
        score,integer=best
    if score>settings.epsilon+1e-12:
        raise ValueError('selected GA group cannot meet the KL constraint under Eq14 bounds')
    return integer,dict(solver='SLSQP_Eq14_nonnegative_increment_then_integer_repair',
        scipy_success=bool(result.success),message=str(result.message),kl=score,
        delta_domain='nonnegative increase from aligned batches; explicit completion')


class Planner:
    def __init__(self,metadata,costs):
        import numpy as np
        from paper_control import merge_control
        self.metadata,self.costs=metadata,costs
        self.policy=read(B/'inputs/adaptive_policy.json')
        self.counts=[0]*10; self.estimated=None
        self.distributions=np.array([x['class_counts'] for x in read(B/'inputs/partition.json')['metadata']['clients']],float)/3000
        merge_control.refine_batches=refine_nonnegative

    def plan(self,method,system,rid):
        from paper_control import merge_control as merge
        from paper_control.hsfl_control import ClientResource,assign_batches,optimize
        if method=='MergeSFL':
            m=self.metadata[MERGE_CUT]
            mu=[3*m['client_forward']/(x*1e12) for x in system['client_tflops']]
            beta=[m['activation_bytes']*8*(1/x['ul_mbps']+1/x['dl_mbps'])/1e6 for x in system['links']]
            if self.estimated is None: estimated=(mu,beta)
            else: estimated=(merge.estimate_ema(self.estimated[0],mu,.8),merge.estimate_ema(self.estimated[1],beta,.8))
            self.estimated=estimated
            decision=merge.plan(list(range(10)),self.distributions,*estimated,self.counts,
                self.policy['MergeSFL']['sample_budget_B_over_c'],
                merge.SearchSettings(**self.policy['MergeSFL']['search']),seed=42+rid)
            decision['telemetry']=dict(observed_mu=mu,observed_beta=beta,
                estimated_mu=list(estimated[0]),estimated_beta=list(estimated[1]),ema_alpha=.8,
                source='declared current-round virtual Client/independent-link telemetry, no GPU wall normalization')
            selected=decision['selected_clients']; batches=decision['batch_sizes']
            cuts={cid:MERGE_CUT for cid in selected}; shares={cid:system['server_tflops']*1e12 for cid in selected}
        else:
            resources=[ClientResource(i,3000,system['client_tflops'][i]*1e12,
                       x['ul_mbps']*1e6/8,x['dl_mbps']*1e6/8) for i,x in enumerate(system['links'])]
            hs=self.policy['HSFL']
            batches=assign_batches(resources,{i:hs['batch_candidates'] for i in range(10)},
                         extreme_count=hs['extreme_count'],max_iteration_ratio=hs['max_iteration_ratio'])
            decision=optimize(resources,self.costs,system['server_tflops']*1e12,batches,
                              max_iterations=hs['max_iterations'],relative_tolerance=hs['relative_tolerance'])
            selected=list(range(10)); cuts=decision['selected']['cuts'];shares=decision['selected']['server_flops_per_s']
            assert sum(shares.values())<=system['server_tflops']*1e12*(1+1e-12)
        return dict(method=method,round=rid,selected_clients=selected,batch_sizes=batches,
                    cuts=cuts,server_shares_flops_s=shares,decision=decision)

    def completed(self,selected):
        for cid in selected:self.counts[cid]+=1
