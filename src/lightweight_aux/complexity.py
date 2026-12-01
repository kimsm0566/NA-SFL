from pathlib import Path
import json
import torch
from lightweight_aux.architectures import build_auxiliary
from simulation.profiles import profile_module


def complexity(name):
    with torch.device('meta'):model=build_auxiliary(name)
    p=profile_module(model,(1,128,16,16));assert not p['unsupported_operations']
    n=sum(v.numel() for v in model.parameters())
    assert n=={'MLP128':4195722,'Linear':327690}[name]
    return dict(architecture=name,parameters=n,weight_bytes_fp32=4*n,
        gradient_bytes_fp32=4*n,adam_moment_bytes_fp32=8*n,
        forward_flops_per_sample=p['forward_flops'],
        training_flops_per_round=3*3000*p['forward_flops']+24*14*n,
        auxiliary_virtual_s_per_round=(3*3000*p['forward_flops']+24*14*n)/1.5e12,
        profile=p)


def record_memory(owner,out):
    rows=[]
    for node in owner.clients:
        state=node.observer_optimizer.state
        tensors=[v for s in state.values() for v in s.values() if isinstance(v,torch.Tensor)]
        rows.append(dict(client_id=node.client_id,
            parameter_bytes=sum(p.numel()*p.element_size() for p in node.observer.parameters()),
            buffer_bytes=sum(p.numel()*p.element_size() for p in node.observer.buffers()),
            optimizer_state_tensor_bytes=sum(t.numel()*t.element_size() for t in tensors),
            gradient_bytes_if_materialized=sum(p.numel()*p.element_size() for p in node.observer.parameters()),
            auxiliary_steps=node.observer_steps))
    report=dict(clients=rows,peak_GPU_allocated_bytes_all_models=torch.cuda.max_memory_allocated(owner.device),
        auxiliary_only_peak_activation_bytes=None,
        memory_limit='Combined GPU peak measured. Auxiliary-only activation peak not isolated; do not subtract global peaks.',
        actual_aux_forward_backward_timing='Per-batch CUDA spans in sampling_batches.csv; separate from virtual time')
    (Path(out)/'auxiliary_memory.json').write_text(json.dumps(report,indent=2))
