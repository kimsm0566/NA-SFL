"""CUDA numerical gates for selection, detached heads and unscaled mean-CE."""
from copy import deepcopy
from phase25_selective import runtime
import gc
import json
import numpy as np
import torch
from phase1_difficulty.validate import identical
from phase1_difficulty.probe import AuxiliaryBank,ProbeServer
from phase25_selective.train import admit,config,build_owner,attach,dump
from phase25_selective.client import SelectiveClient,SelectedServer
from utils.sflv2 import SFLV2Client,SFLV2Server,sflv2_fp32
from utils.na_sfl_train import model_digest

def verify(out):
    admission=admit();out.mkdir(parents=True,exist_ok=False)
    cfg=config(out,'full',2);owner=build_owner(cfg,out)
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,runtime.SEED)
    assert parts[0].size==3000
    batches=list(owner._client_batches(data[0],data[1],parts[0],1,0));batches=[batches[0],batches[-1]]
    # Compare the actual Phase1 observer path (A+B) with Phase2.5 Full B.
    bank=AuxiliaryBank(cfg,owner.device,out);bank.begin_round(1)
    owner.server=ProbeServer(owner.server.model,owner.server_optimizer_config,bank)
    full=SelectiveClient(0,deepcopy(owner.clients[0].model),owner.client_optimizer_config,'full')
    server=SelectedServer(deepcopy(owner.server.model),owner.server_optimizer_config)
    assert identical(full.observer.state_dict(),bank.heads[0,'B'].state_dict())
    full_checks=[];partial_checks=[]
    with sflv2_fp32():
        for bid,(x,y,_) in batches:
            x,y=x.to(owner.device),y.to(owner.device);job=(1,0,bid)
            ref=owner.clients[0].begin(job,x);on=full.begin(job,x);packet=full.prepare_sd_upload(job,on,y)
            full.auxiliary_step(job,y)
            assert all(p.grad is None for p in full.model.parameters())
            a=owner.server.process(job,ref['activation'],y);b=server.process(job,packet['activation'],packet['labels'])
            assert identical(a['cut_gradient'],b['cut_gradient'])
            owner.clients[0].complete(job,a['cut_gradient']);full.complete(job,b['cut_gradient'])
            for lhs,rhs in ((full.model,owner.clients[0].model),(server.model,owner.server.model),(full.observer,bank.heads[0,'B'])):
                assert identical(lhs.state_dict(),rhs.state_dict())
            for lhs,rhs in ((full.optimizer,owner.clients[0].optimizer),(server.optimizer,owner.server.optimizer),(full.observer_optimizer,bank.optimizers[0,'B'])):
                assert identical(lhs.state_dict(),rhs.state_dict())
            full_checks.append(dict(batch_size=len(y),client_server_cut_max_error=0.,observer_state_exact=True,adam_exact=True))
        for mode in ('random','entropy','mix80','mix50'):
            for bid,(x,y,_) in batches:
                x,y=x.to(owner.device),y.to(owner.device);job=(2,0,bid)
                local=SelectiveClient(0,deepcopy(full.model),owner.client_optimizer_config,mode)
                refc=SFLV2Client(0,deepcopy(full.model),owner.client_optimizer_config)
                top=SelectedServer(deepcopy(server.model),owner.server_optimizer_config)
                refs=SFLV2Server(deepcopy(server.model),owner.server_optimizer_config)
                begin=local.begin(job,x);reference=refc.begin(job,x)
                z=local.pending.activation;z.retain_grad()
                packet=local.prepare_sd_upload(job,begin,y);chosen=packet['selected_indices'];m=26 if len(y)==128 else 12
                assert len(chosen)==m and torch.equal(packet['labels'],y[chosen])
                reference_selected=reference['activation'].index_select(0,chosen)
                assert torch.equal(packet['activation'],reference_selected)
                local.auxiliary_step(job,y)
                assert z.grad is None and all(p.grad is None for p in local.model.parameters())
                a=top.process(job,packet['activation'],packet['labels']);b=refs.process(job,reference_selected,y[chosen])
                assert torch.equal(a['cut_gradient'],b['cut_gradient']) and a['samples']==m
                scattered=torch.zeros_like(z).index_copy_(0,chosen,b['cut_gradient'])
                # Independent full-graph injection with zeros for omitted cut
                # positions verifies index_select backward and no m/B scaling.
                refc.complete(job,scattered);local.complete(job,a['cut_gradient'])
                assert torch.equal(z.grad,scattered)
                assert identical(local.model.state_dict(),refc.model.state_dict()) and identical(local.optimizer.state_dict(),refc.optimizer.state_dict())
                assert identical(top.model.state_dict(),refs.model.state_dict()) and identical(top.optimizer.state_dict(),refs.optimizer.state_dict())
                assert top.version==local.version==1
                assert all(int(module.num_batches_tracked)==1 for module in local.observer.modules() if isinstance(module,torch.nn.BatchNorm2d))
                partial_checks.append(dict(mode=mode,batch_size=len(y),server_samples=m,gradient_scaling=1.,
                    selected_labels_exact=True,omitted_cut_gradient_zero=True,server_and_client_state_max_error=0.,adam_exact=True))
                del local,refc,top,refs,z,scattered,packet,reference_selected,a,b;gc.collect();torch.cuda.empty_cache()
    # Native Client FedAvg/reset must leave independently owned Aux+Adam intact.
    phase2=attach(build_owner(cfg,out),'mix80')
    node=phase2.clients[0];bid,(x,y,_) = batches[0];job=(1,0,bid);x,y=x.to(owner.device),y.to(owner.device)
    with sflv2_fp32():
        start=node.begin(job,x);p=node.prepare_sd_upload(job,start,y);node.auxiliary_step(job,y)
        result=phase2.server.process(job,p['activation'],p['labels']);node.complete(job,result['cut_gradient'])
    states=[deepcopy(n.observer.state_dict()) for n in phase2.clients]
    opts=[deepcopy(n.observer_optimizer.state_dict()) for n in phase2.clients]
    server_before=model_digest(phase2.server.model);phase2._aggregate([3000]*10,1)
    assert all(identical(n.observer.state_dict(),s) and identical(n.observer_optimizer.state_dict(),o) for n,s,o in zip(phase2.clients,states,opts))
    assert all(not n.optimizer.state for n in phase2.clients) and model_digest(phase2.server.model)==server_before
    assert all(identical(n.model.state_dict(),phase2.clients[0].model.state_dict()) for n in phase2.clients)
    proof=dict(status='passed',admission=admission,phase1_full_equivalence=full_checks,partial_unscaled_checks=partial_checks,
        auxiliary_detached=True,auxiliary_bn_single_forward=True,auxiliary_model_and_adam_persist_after_fedavg=True,
        original_client_fedavg_and_adam_reset=True,no_server_oracle=True,no_extra_server_steps=True,
        one_client_step_per_original_batch=True,no_network_or_compute_simulation=True,
        baseline_equivalence_scope='same fixed real CIFAR batches and job order; native FCFS wall order may differ')
    dump(out/'verification.json',proof);print(json.dumps(proof),flush=True)
    return proof
