"""Optional online virtual FCFS callbacks; requires an explicit resolved system.

Uses the earlier virtual-learning engine unchanged, width1 (one retained graph),
not a posthoc replay of wall-trained weights. No wall seconds advance this clock.
Full Auxiliary compute is explicitly charged before SD upload as a conservative
serialization assumption; its overlap is not represented by this engine.
"""
import hashlib
import math
from copy import deepcopy
from adaptive_sd.selection import counts

def validate_system(system,n):
    s=deepcopy(system)
    if s.get('test_fixture_only'):raise ValueError('unit timing fixtures are not training scenarios')
    if s.get('model')!='resnet18_cifar' or s.get('cut')!=2 or s.get('boundary_shape')!=[128,16,16]:raise ValueError('resolved ResNet18/cut2 system required; no VGG substitution')
    for key in ('client_tflops','links'):
        if len(s.get(key,[]))!=n:raise ValueError('one resolved capacity/link per Client')
    values=[*s['client_tflops'],s.get('server_tflops',0),s.get('client_forward_flops_per_sample',0),s.get('server_forward_flops_per_sample',0),s.get('auxiliary_forward_flops_per_sample',0)]
    for link in s['links']:values.extend([link.get('ul_mbps',0),link.get('dl_mbps',0)])
    if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0 for v in values):raise ValueError('positive explicit FLOPs/FLOPS and Mbps required')
    for key in ('client_params','server_params','auxiliary_params'):
        if type(s.get(key)) is not int or s[key]<1:raise ValueError(key)
    for key in ('backward_multiplier','adam_flops_per_param','propagation_s'):
        if key not in s or isinstance(s[key],bool) or not isinstance(s[key],(int,float)) or not math.isfinite(s[key]) or s[key]<0:raise ValueError('explicit '+key)
    if s.get('auxiliary_placement')!='serialized_before_upload':raise ValueError('explicit serialized Aux timing assumption required')
    return s

def validate_profile(s):
    """Only meta shape/FX accounting; never CPU storage-bearing model work."""
    import torch
    from simulation.profiles import profile_model,profile_module
    from phase1_difficulty.probe import ResidualAux
    p=profile_model('resnet18_cifar')
    if p['unsupported_operations']:raise ValueError('unaccounted model operations')
    for key in ('client_params','server_params','client_forward_flops_per_sample','server_forward_flops_per_sample'):
        if s[key]!=p[key]:raise ValueError('different actual-model cost profile: '+key)
    with torch.device('meta'):aux=ResidualAux()
    prof=profile_module(aux,(1,128,16,16))
    if prof['unsupported_operations'] or s['auxiliary_forward_flops_per_sample']!=prof['forward_flops'] or s['auxiliary_params']!=sum(p.numel() for p in aux.parameters()):raise ValueError('different Residual B cost profile')

def from_existing_config(config,links):
    """Explicit opt-in: copy resolved capacities and links, never invent them."""
    import torch
    from simulation.profiles import profile_model,profile_module
    from phase1_difficulty.probe import ResidualAux
    compute=config.get('compute_model')
    if config.get('model')!='resnet18_cifar' or config.get('cut')!=2 or not compute or compute.get('model_id')!='resnet18_cifar':raise ValueError('resolved matching ResNet18 compute config required')
    p=profile_model('resnet18_cifar')
    with torch.device('meta'):aux=ResidualAux()
    ap=profile_module(aux,(1,128,16,16))
    s=dict(model='resnet18_cifar',cut=2,boundary_shape=[128,16,16],client_tflops=compute['client_tflops'],server_tflops=compute['server_tflops'],
        links=links,client_params=p['client_params'],server_params=p['server_params'],auxiliary_params=sum(v.numel() for v in aux.parameters()),
        client_forward_flops_per_sample=p['client_forward_flops_per_sample'],server_forward_flops_per_sample=p['server_forward_flops_per_sample'],
        auxiliary_forward_flops_per_sample=ap['forward_flops'],backward_multiplier=compute['backward_multiplier'],adam_flops_per_param=compute['adam_flops_per_param'],
        propagation_s=0.,auxiliary_placement='serialized_before_upload',source='explicit supplied existing compute config and resolved links; RTT0 adapter')
    # Propagation is never silently assumed for a supplied physical environment.
    propagation=config.get('virtual_propagation_s')
    if propagation is None:raise ValueError('supply explicit virtual_propagation_s; no RTT override')
    s['propagation_s']=propagation
    return validate_system(s,len(compute['client_tflops']))

def spec(system,cid,bid,n,m):
    from adaptive_sd.reference_engine import JobSpec
    c=system['client_tflops'][cid]*1e12;v=system['server_tflops']*1e12
    back=system['backward_multiplier'];adam=system['adam_flops_per_param'];d=131072
    forward=(n*system['client_forward_flops_per_sample']+(1+back)*n*system['auxiliary_forward_flops_per_sample']+adam*system['auxiliary_params'])/c
    return JobSpec(cid,bid,n,0,'fast',forward,back*n*system['client_forward_flops_per_sample']/c,adam*system['client_params']/c,
        ((1+back)*m*system['server_forward_flops_per_sample']+adam*system['server_params'])/v,
        m*(d+8),m*d,system['links'][cid]['ul_mbps'],system['links'][cid]['dl_mbps'],propagation_s=system['propagation_s'])

def aggregation(owner,s):
    state=owner.clients[0].model.state_dict();n=len(owner.clients)
    b=sum(t.numel()*t.element_size() for t in state.values());floating=sum(t.numel() for t in state.values() if t.is_floating_point())
    upload=max(b*8/(r['ul_mbps']*1e6) for r in s['links']);broadcast=max(b*8/(r['dl_mbps']*1e6) for r in s['links'])
    fedavg=floating*(2*n-1)/(s['server_tflops']*1e12)
    return dict(model_upload_s=upload,model_broadcast_s=broadcast,fedavg_s=fedavg,total_s=upload+broadcast+fedavg)

def run_virtual_round(owner,data,parts,rid,plan,settings,system):
    from adaptive_sd.reference_engine import simulate_round
    # Refuse costs for a different trainable model/Aux even if dimensions match.
    for key,model in [('client_params',owner.clients[0].model),('server_params',owner.server.model),('auxiliary_params',owner.clients[0].observer)]:
        if sum(p.numel() for p in model.parameters())!=system[key]:raise ValueError('model parameter mismatch: '+key)
    batches={};specs=[]
    for cid in range(len(parts)):
        for bid,(x,y,ids) in owner._client_batches(data[0],data[1],parts[cid],rid,cid):
            batches[cid,bid]=(x,y,ids)
            m=counts(len(y),plan.rates[cid],plan.policy,settings.entropy_fraction)[0]
            specs.append(spec(system,cid,bid,len(y),m))
    records={};packets={};replies={};server_origin=owner.server.version
    class Executor:
        def begin_group(self,rows,now):assert len(rows)==1
        def forward(self,row):
            cid,bid=row['client_id'],row['batch_id'];job=(rid,cid,bid);x,y,ids=batches.pop((cid,bid));node=owner.clients[cid]
            digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            x,y=x.to(owner.device),y.to(owner.device)
            begin=node.begin(job,x);packet=node.prepare_sd_upload(job,begin,y);node.auxiliary_step(job,y)
            assert packet['activation'].numel()*4+len(packet['labels'])*8==row['upload_bytes']
            packets[cid,bid]=packet
            records[cid,bid]=dict(job_id=list(job),round=rid,client_id=cid,local_batch_index=bid,samples=len(ids),
                sample_ids=ids.tolist(),labels=y.cpu().tolist(),input_sha256=digest,selected_indices=packet['selected_indices'].cpu().tolist(),
                transmitted_labels=packet['labels'].cpu().tolist(),server_samples=len(packet['labels']),activation_bytes=packet['activation'].numel()*4,
                gradient_mode='server',gradient_scale_to_local_mean=1.,sd_loss_weight=1.,prototype_used=False,auxiliary_updated=True,
                client_version_before=node.version,client_phase_padding={},actual_clock_separate=True)
        def server(self,row):
            cid,bid=row['client_id'],row['batch_id'];p=packets.pop((cid,bid));result=owner.server.process((rid,cid,bid),p['activation'],p['labels'])
            assert result['version_before']==server_origin+row['server_version_before']
            replies[cid,bid]=result['cut_gradient']
            records[cid,bid].update(loss=result['loss'],correct=result['correct'],gradient_bytes=result['cut_gradient'].numel()*4,
                server_version_before=result['version_before'],server_version_after=result['version_after'])
        def backward(self,row):pass  # complete() includes the unchanged Client backward+Adam together.
        def optimizer(self,rows,now):
            assert len(rows)==1
            row=rows[0];cid,bid=row['client_id'],row['batch_id'];result=owner.clients[cid].complete((rid,cid,bid),replies.pop((cid,bid)))
            records[cid,bid]['client_version_after']=result['version_after']
    simulated=simulate_round(specs,'v5',rid,executor=Executor())
    assert not packets and not replies and not batches
    for row in simulated['jobs']:
        rec=records[row['client_id'],row['batch_id']]
        rec.update(client_forward_start_s=row['client_forward_start'],activation_ready_s=row['client_forward_end'],
            sd_send_start_s=row['upload_start'],sd_receive_complete_s=row['upload_end'],enqueue_s=row['upload_end'],dequeue_s=row['server_processing_start'],
            server_start_s=row['server_processing_start'],server_end_s=row['server_processing_end'],gradient_received_s=row['download_end'],
            client_backward_start_s=row['client_backward_start'],client_compute_done_s=row['client_optimizer_end'],client_complete_s=row['client_optimizer_end'],
            modeled_client_compute_s=row['forward_s']+row['backward_s']+row['optimizer_s'],service_seq=row['server_version_before'])
    return sorted(records.values(),key=lambda r:r['server_version_before']),simulated
