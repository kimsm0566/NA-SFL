"""CUDA-only exact old-policy controls, arbitrary-rate cut masks and FedAvg."""
from copy import deepcopy
import gc
import json
from pathlib import Path
import torch
from adaptive_sd.controller import Settings,RoundPlan
from adaptive_sd.train import admit,base_config,build_owner,attach,dump
from adaptive_sd.client import AdaptiveClient
from phase25_selective.client import SelectiveClient,SelectedServer
from phase1_difficulty.validate import identical
from utils.sflv2 import SFLV2Client,SFLV2Server,sflv2_fp32
from utils.na_sfl_train import model_digest

def verify(out):
    admission=admit(out.parent/'verification_admission.json');out.mkdir(parents=True,exist_ok=False)
    assert torch.cuda.is_available()
    cfg=base_config(out,'full',3,2);owner=build_owner(cfg,out)
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,42)
    # Read the real final56 batch despite smoke's separate two-batch cap.
    owner.args['max_batches_per_client']=None
    batches=list(owner._client_batches(data[0],data[1],parts[0],1,0));batches=[batches[0],batches[-1]]
    owner.args['max_batches_per_client']=2
    settings=Settings();checks=[]
    cases=[('mix80',1.,'full'),('mix80',.2,'mix80'),('entropy_only',.2,'entropy'),('random_only',.2,'random'),
           ('mix80',.1,None),('mix80',.37,None),('mix80',.9,None)]
    with sflv2_fp32():
        for policy,rate,old in cases:
            for bid,(x,y,_) in batches:
                x,y=x.to(owner.device),y.to(owner.device);job=(2,0,bid)
                node=AdaptiveClient(0,deepcopy(owner.clients[0].model),owner.client_optimizer_config,settings)
                node.set_plan(RoundPlan(2,1,(1.,)*10,rate,(rate,)*10,policy))
                ref=(SelectiveClient(0,deepcopy(owner.clients[0].model),owner.client_optimizer_config,old) if old else
                     SFLV2Client(0,deepcopy(owner.clients[0].model),owner.client_optimizer_config))
                top=SelectedServer(deepcopy(owner.server.model),owner.server_optimizer_config)
                refs=SFLV2Server(deepcopy(owner.server.model),owner.server_optimizer_config)
                start=node.begin(job,x);reference=ref.begin(job,x);z=node.pending.activation;z.retain_grad()
                packet=node.prepare_sd_upload(job,start,y);index=packet['selected_indices']
                node.auxiliary_step(job,y)
                assert z.grad is None and all(p.grad is None for p in node.model.parameters())
                if old:
                    control=ref.prepare_sd_upload(job,reference,y);ref.auxiliary_step(job,y)
                    assert torch.equal(index,control['selected_indices']) and torch.equal(packet['activation'],control['activation'])
                    assert identical(node.observer.state_dict(),ref.observer.state_dict())
                    assert identical(node.observer_optimizer.state_dict(),ref.observer_optimizer.state_dict())
                    refsd,reflabels=control['activation'],control['labels']
                else:refsd,reflabels=reference['activation'].index_select(0,index),y[index]
                a=top.process(job,packet['activation'],packet['labels']);b=refs.process(job,refsd,reflabels)
                assert torch.equal(a['cut_gradient'],b['cut_gradient'])
                scattered=torch.zeros_like(z).index_copy_(0,index,b['cut_gradient'])
                node.complete(job,a['cut_gradient']);ref.complete(job,b['cut_gradient'] if old else scattered)
                assert torch.equal(z.grad,scattered)
                assert identical(node.model.state_dict(),ref.model.state_dict()) and identical(node.optimizer.state_dict(),ref.optimizer.state_dict())
                assert identical(top.model.state_dict(),refs.model.state_dict()) and identical(top.optimizer.state_dict(),refs.optimizer.state_dict())
                assert all(int(m.num_batches_tracked)==1 for m in node.observer.modules() if isinstance(m,torch.nn.BatchNorm2d))
                checks.append(dict(policy=policy,ratio=rate,batch_size=len(y),selected=len(index),old_policy=old,
                    state_and_adam_max_error=0.,auxiliary_detached=True,omitted_direct_cut_gradient_zero=True,server_mean_ce_scaling=1.))
                del node,ref,top,refs,packet,reference,z,scattered,a,b,refsd,reflabels
                gc.collect();torch.cuda.empty_cache()
    owner=attach(owner,settings);plan=RoundPlan(1,0,(1.,)*10,1.,(1.,)*10,'mix80')
    for n in owner.clients:n.set_plan(plan)
    bid,(x,y,_) = batches[0];x,y=x.to(owner.device),y.to(owner.device);job=(1,0,bid);node=owner.clients[0]
    with sflv2_fp32():
        begin=node.begin(job,x);packet=node.prepare_sd_upload(job,begin,y);node.auxiliary_step(job,y)
        reply=owner.server.process(job,packet['activation'],packet['labels']);node.complete(job,reply['cut_gradient'])
    before=[(model_digest(n.observer),deepcopy(n.observer_optimizer.state_dict()),id(n.observer_optimizer)) for n in owner.clients]
    server=model_digest(owner.server.model);server_opt=deepcopy(owner.server.optimizer.state_dict());owner._aggregate([3000]*10,1)
    for n,(h,opt,identity) in zip(owner.clients,before):assert model_digest(n.observer)==h and id(n.observer_optimizer)==identity and identical(n.observer_optimizer.state_dict(),opt) and not n.optimizer.state
    assert model_digest(owner.server.model)==server and identical(owner.server.optimizer.state_dict(),server_opt)
    # Verify the optional online event executor on real CUDA tensors. These
    # arbitrary unit costs test callback mechanics, NOT a hardware scenario.
    from adaptive_sd.virtual import run_virtual_round
    unit=dict(client_tflops=[1.]*10,server_tflops=1.,links=[dict(ul_mbps=1.,dl_mbps=1.) for _ in range(10)],
        client_params=sum(p.numel() for p in owner.clients[0].model.parameters()),server_params=sum(p.numel() for p in owner.server.model.parameters()),
        auxiliary_params=sum(p.numel() for p in owner.clients[0].observer.parameters()),client_forward_flops_per_sample=1.,
        server_forward_flops_per_sample=1.,auxiliary_forward_flops_per_sample=1.,backward_multiplier=2.,adam_flops_per_param=14.,propagation_s=0.)
    plan=RoundPlan(2,1,(1.,)*10,.2,(.2,)*10,'mix80')
    for n in owner.clients:n.set_plan(plan)
    with sflv2_fp32():jobs,sim=run_virtual_round(owner,data,parts,2,plan,settings,unit)
    assert len(jobs)==20 and sum(j['server_samples'] for j in jobs)==520 and all(n.pending is None for n in owner.clients)
    dump(out/'virtual_executor_unit_cost_fixture.json',dict(test_fixture_only=True,hardware_or_tta_measurement=False,system=unit,metrics=sim['metrics']))
    proof=dict(status='passed',admission=admission,cases=checks,exact_fixed_policy_equivalence=True,
        auxiliary_model_optimizer_persist_after_fedavg=True,server_optimizer_persistent=True,client_optimizer_reset=True,
        virtual_executor_cuda_jobs=20,virtual_executor_test_fixture_not_system_measurement=True,
        no_network_performance_claim=True)
    dump(out/'verification.json',proof);print(json.dumps(proof),flush=True)
    return proof
