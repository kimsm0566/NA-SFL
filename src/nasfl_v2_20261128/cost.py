"""Documented scalar FLOP model; no physical GPU wall-time advances the clock."""
import math

def profile_input_gradient_saving():
    import torch
    from torch import nn
    from simulation.models import build_split_models
    _,_,model,_=build_split_models('resnet18_cifar')
    skipped=[];hooks=[]
    for name,layer in model.named_modules():
        if isinstance(layer,(nn.Conv2d,nn.Linear)):
            def hook(module,inputs,output,name=name):
                if not inputs[0].requires_grad:
                    fan=(module.in_channels//module.groups)*math.prod(module.kernel_size) if isinstance(module,nn.Conv2d) else module.in_features
                    skipped.append(dict(layer=name,operator=type(module).__name__,input_shape=list(inputs[0].shape),
                        output_shape=list(output.shape),input_gradient_flops=2*output.numel()*fan))
            hooks.append(layer.register_forward_hook(hook))
    model(torch.empty(1,128,16,16,device='meta',requires_grad=False))
    for h in hooks:h.remove()
    assert skipped
    return dict(saved_server_input_gradient_flops_per_sample=sum(x['input_gradient_flops'] for x in skipped),layers=skipped,
        assumption='Remove one forward-MAC-equivalent input-gradient term for Conv/Linear whose input does not require grad. Other backward=2*forward approximation retained; activation/BN backward not separately discounted.')

def costs(system,n,m,mkd,coupled=False,kd_client=None,kd_server=None):
    cp=system['client_forward_flops_per_sample'];ap=system['auxiliary_forward_flops_per_sample'];sp=system['server_forward_flops_per_sample']
    adam=system['adam_flops_per_param'];back=system['backward_multiplier']
    if coupled:
        return dict(forward=n*cp,backward=back*n*cp+adam*system['client_params'],
            server=(1+back)*m*sp+adam*system['server_params']+120*m)
    # Class=10. CE forward/back=12NC, entropy=8NC, selection=ceil(N log2 N)
    # comparison operations. KD gated forward/back=24NC + CE included once.
    kc=n if kd_client is None else kd_client;ks=m if kd_server is None else kd_server
    forward=n*(cp+ap)+160*n+80*m+math.ceil(n*math.log2(max(n,1)))
    backward=back*n*(cp+ap)+adam*(system['client_params']+system['auxiliary_params'])+40*n+(240*kc if mkd else 0)
    server=(1+back)*m*sp-m*system['saved_server_input_gradient_flops_per_sample']+adam*system['server_params']+120*m+4*m+(80*m+240*ks if mkd else 0)
    return dict(forward=forward,backward=backward,server=server)

def wire(m,mkd,coupled=False):
    # All methods: int64 labels + int64 IDs + 1B flags/sample, 3 int64 IDs/header.
    # Non-MKD v2 sends scalar aux CE, MKD sends 10 FP32 logits.
    aux=0 if coupled else m*(40 if mkd else 4)
    response=m*(131072+8)+24 if coupled else (m*(40+8)+24 if mkd else 0)
    return dict(sd_upload_bytes=m*131072,aux_logit_upload_bytes=m*40 if mkd and not coupled else 0,
        auxiliary_ce_upload_bytes=m*4 if not mkd and not coupled else 0,
        metadata_upload_bytes=24+17*m,upload_bytes=m*131072+aux+24+17*m,
        gradient_download_bytes=m*131072 if coupled else 0,
        server_logit_download_bytes=m*40 if mkd and not coupled else 0,download_bytes=response,
        metadata_download_bytes=m*8+24 if mkd or coupled else 0)
