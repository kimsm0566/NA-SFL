"""Per-method virtual-time inputs. Only Aux/Server-head FLOPs, params and FedAvg bytes change."""
import torch
from torch import nn
from simulation.profiles import profile_module
from nasfl_align_20261130.modules import build_aux,etf_server_classifier,transmitted_state

def etf_head_flops(dim=512,classes=10):
    # L2 norm: dim square + dim-1 add + sqrt; dim div; matmul 2*dim*K; scale exp+K mul.
    return (2*dim)+dim+2*dim*classes+1+classes

def _profile(module,shape):
    p=profile_module(module,shape);assert not p['unsupported_operations'],p['unsupported_operations'];return p['forward_flops']

def aux_cost(method,etf,etf_cfg):
    with torch.device('meta'):aux=build_aux(method,etf.to('meta') if etf is not None else None,etf_cfg)
    params=sum(p.numel() for p in aux.parameters())
    if method['aux']=='MLP128':flops=_profile(aux,(1,128,16,16))
    else:
        width=aux.proj.in_features
        # Profile conv/BN/ReLU; pooling counted as one add per input element (global and
        # disjoint 4x4 bins alike; the profiler rejects non-global AdaptiveAvgPool).
        stem=aux.body[:-2];x=torch.empty(1,128,16,16,device='meta')
        flops=(_profile(stem,(1,128,16,16)) if len(stem) else 0)+(stem(x) if len(stem) else x).numel()
        flops+=_profile(aux.proj,(1,width))
        flops+=etf_head_flops() if method['head']=='etf' else _profile(aux.head,(1,512))
    state=transmitted_state(aux)
    return dict(parameters=params,forward_flops_per_sample=flops,
        state_bytes=sum(t.numel()*t.element_size() for t in state.values()),
        floating_state_elements=sum(t.numel() for t in state.values() if t.is_floating_point()))

def server_delta(etf,etf_cfg):
    with torch.device('meta'):
        old=nn.Linear(512,10);new=etf_server_classifier(etf.to('meta'),etf_cfg)
    dflops=_profile(new.proj,(1,512))+etf_head_flops()-_profile(old,(1,512))
    dparams=sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())
    return dflops,dparams

def method_system(base,method,etf,etf_cfg):
    s=dict(base);a=aux_cost(method,etf,etf_cfg)
    s.update(auxiliary_params=a['parameters'],auxiliary_forward_flops_per_sample=a['forward_flops_per_sample'],
        auxiliary_state_bytes=a['state_bytes'],auxiliary_floating_state_elements=a['floating_state_elements'],
        backbone_model_state_bytes=base['client_model_state_bytes'],
        backbone_floating_state_elements=base['client_floating_state_elements'],auxiliary_fedavg=method['aux_fedavg'])
    if method['aux_fedavg']:
        # events.aggregation() charges one upload+broadcast+average of these fields.
        s['client_model_state_bytes']=base['client_model_state_bytes']+a['state_bytes']
        s['client_floating_state_elements']=base['client_floating_state_elements']+a['floating_state_elements']
    if method['server_etf']:
        dflops,dparams=server_delta(etf,etf_cfg)
        s['server_forward_flops_per_sample']=base['server_forward_flops_per_sample']+dflops
        s['server_params']=base['server_params']+dparams
    s['alignment_method']=dict(method)
    return s
