import os
import numpy as np
import pytest
import torch
from lightweight_aux.architectures import build_auxiliary
from lightweight_aux.complexity import complexity


@pytest.mark.parametrize('name,params,flops',[('MLP128',4195722,8391434),('Linear',327690,655370)])
def test_spec_meta_shape_params_cost(name,params,flops):
    c=complexity(name);assert c['parameters']==params and c['forward_flops_per_sample']==flops
    with torch.device('meta'):m=build_auxiliary(name)
    for n in [1,56,128]:assert m(torch.empty(n,128,16,16,device='meta')).shape==(n,10)
    assert not any(isinstance(x,(torch.nn.BatchNorm2d,torch.nn.LayerNorm,torch.nn.Dropout,torch.nn.AdaptiveAvgPool2d,torch.nn.Softmax)) for x in m.modules())
    assert c['training_flops_per_round']==9000*flops+24*14*params


def test_cuda_detached_auxiliary_and_independent_models():
    if not torch.cuda.is_available():pytest.skip('CUDA fixture launched separately')
    name=os.environ['HSFL_AUX_ARCH']
    from phase25_selective.admission import admit
    admit()
    with torch.random.fork_rng(devices=[0]):
        models=[]
        for i in range(10):
            torch.manual_seed(100+i);torch.cuda.manual_seed(100+i)
            models.append(build_auxiliary(name).cuda())
        pointers=[p.data_ptr() for m in models for p in m.parameters()]
        assert len(pointers)==len(set(pointers))
        backbone=torch.nn.Conv2d(3,128,3,padding=1).cuda()
        x=torch.randn(4,3,16,16,device='cuda');y=torch.arange(4,device='cuda')
        z=backbone(x);z.retain_grad()
        optimizer=torch.optim.Adam(models[0].parameters(),lr=.001,weight_decay=.0005)
        before=[p.detach().clone() for p in models[0].parameters()]
        loss=torch.nn.functional.cross_entropy(models[0](z.detach()),y);loss.backward();optimizer.step()
        assert z.grad is None and all(p.grad is None for p in backbone.parameters())
        assert any(not torch.equal(p,b) for p,b in zip(models[0].parameters(),before))
        assert sum(t.numel()*t.element_size() for state in optimizer.state.values() for t in state.values() if isinstance(t,torch.Tensor))>=8*sum(p.numel() for p in models[0].parameters())
