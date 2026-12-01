"""CUDA D0 vs legacy plan, selected gradient, complete model and Adam equality."""
from copy import deepcopy
import gc
from pathlib import Path
import numpy as np
import torch
from phase_d.controller import Controller
from adaptive_sd.controller import Settings,Controller as Legacy,Observation
from adaptive_sd.client import AdaptiveClient,SelectedServer
from adaptive_sd.train import admit,base_config,build_owner,dump
from phase1_difficulty.validate import identical
from utils.sflv2 import sflv2_fp32

def verify(out):
    proof=admit(out.parent/'d0_cuda_admission.json');out.mkdir(parents=True,exist_ok=False);assert torch.cuda.is_available()
    cfg=base_config(out,'mix80',3,2);owner=build_owner(cfg,out)
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,42)
    owner.args['max_batches_per_client']=None;batches=list(owner._client_batches(data[0],data[1],parts[0],1,0));batches=[batches[0],batches[-1]]
    settings=Settings().variant('D');old=Legacy(10,settings,'virtual');new=Controller(10,settings,'virtual','D0');plans=[]
    for rid in range(1,10):
        a=old.start_round(rid);b=new.start_round(rid);assert a==b
        if rid in (1,8):plans.append((a,b))
        entropy={i:np.full(100,.1) for i in range(10)};st=new.observe(rid,entropy)
        obs={i:Observation(100,1.,st[i]['high_entropy_count'],float(i+1),0.,'virtual') for i in range(10)}
        expected=old.finish_round(rid,obs);actual=new.finish_round(rid,obs)
        assert all(all(actual[i][k]==v for k,v in expected[i].items()) for i in range(10))
    cases=[]
    with sflv2_fp32():
        for oldplan,newplan in plans:
            for bid,(x,y,_) in batches:
                x,y=x.to(owner.device),y.to(owner.device);job=(oldplan.round,0,bid)
                nodes=[AdaptiveClient(0,deepcopy(owner.clients[0].model),owner.client_optimizer_config,settings) for _ in range(2)]
                tops=[SelectedServer(deepcopy(owner.server.model),owner.server_optimizer_config) for _ in range(2)]
                packets=[];responses=[];grads=[]
                for node,top,plan in zip(nodes,tops,(oldplan,newplan)):
                    node.set_plan(plan);start=node.begin(job,x);node.pending.activation.retain_grad();z=node.pending.activation
                    packet=node.prepare_sd_upload(job,start,y);node.auxiliary_step(job,y)
                    assert z.grad is None and all(p.grad is None for p in node.model.parameters())
                    result=top.process(job,packet['activation'],packet['labels']);node.complete(job,result['cut_gradient'])
                    packets.append(packet);responses.append(result);grads.append(z.grad.detach().clone())
                assert torch.equal(packets[0]['selected_indices'],packets[1]['selected_indices']) and torch.equal(responses[0]['cut_gradient'],responses[1]['cut_gradient']) and torch.equal(grads[0],grads[1])
                for attr in ('model','observer','optimizer','observer_optimizer'):assert identical(getattr(nodes[0],attr).state_dict(),getattr(nodes[1],attr).state_dict())
                for attr in ('model','optimizer'):assert identical(getattr(tops[0],attr).state_dict(),getattr(tops[1],attr).state_dict())
                cases.append(dict(round=oldplan.round,batch=len(y),ratio=oldplan.rates[0],selected=len(packets[0]['labels']),gradient_model_optimizer_max_error=0.))
                del nodes,tops,packets,responses,grads,z,node,top,packet,result;gc.collect();torch.cuda.empty_cache()
    result=dict(status='passed',cases=cases,admission=proof,exact_d0_legacy_gradient_client_server_aux_adam=True);dump(out/'verification.json',result);print(result)
