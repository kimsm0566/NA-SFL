"""CUDA execution of paper-adaptive MergeSFL and HSFL in the frozen common environment."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from common import B,admit,frozen,protected,public_functions,read,require_cuda,save
from adaptation import FULL_LOCAL,MERGE_CUT,Planner,migrate,profile,split_models
from run import digest,evaluate
from paper_report import plot


def batch_stream(data,partition,cid,rid,batch,*,steps=None):
    """Independent deterministic shuffle/augmentation, variable paper-controlled batches.

    Merge has fixed tau full minibatches and cycles its local dataset as needed.
    HSFL makes exactly one pass, retaining the actual final batch.
    """
    import numpy as np
    import torch
    from data.data import build_loader
    def seed(*parts):
        text=':'.join(map(str,(42,*parts)))
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**63-1)
    ids=np.asarray(partition[cid]); index=0; epoch=0
    while True:
        generator=torch.Generator().manual_seed(seed('shuffle',rid,cid,epoch))
        loader=iter(build_loader(data[0][ids],data[1][ids],ids,batch,True,0,generator))
        while True:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed('augmentation',rid,cid,epoch,index))
                try:x,y,actual=next(loader)
                except StopIteration:break
            if steps is not None and len(y)!=batch:continue
            yield index,x,y,actual
            index+=1
            if steps is not None and index==steps:return
        if steps is None:return
        epoch+=1


def clock_event(system,meta,method,cid,bid,rid,n,before,share,server_start=None):
    capacity=system['client_tflops'][cid]*1e12
    link=system['links'][cid]
    ul,dl=link['ul_mbps']*1e6/8,link['dl_mbps']*1e6/8
    optimizer=2 if method=='MergeSFL' else 8
    local=meta['server_forward']==0
    base=dict(round=rid,client_id=cid,local_batch_index=bid,job_id=[rid,cid,bid],samples=n,
              cut_activation_shape=meta['boundary_shape'],server_samples=0 if local else n,
              activation_bytes=n*meta['activation_bytes'],sd_payload_bytes=0 if local else n*(meta['activation_bytes']+8),
              gradient_bytes=n*meta['activation_bytes'],clock='virtual',full_local=local)
    if local:
        end=before+(3*n*meta['client_forward']+optimizer*meta['client_params'])/capacity
        base.update(client_compute_start_s=before,client_complete_s=end)
        return base
    receipt=before+n*meta['client_forward']/capacity+base['sd_payload_bytes']/ul
    start=receipt if server_start is None else server_start
    end=start+(3*n*meta['server_forward']+optimizer*meta['server_params'])/share
    done=end+base['gradient_bytes']/dl+(2*n*meta['client_forward']+optimizer*meta['client_params'])/capacity
    base.update(sd_receive_complete_s=receipt,server_start_s=start,server_end_s=end,client_complete_s=done)
    return base


def run(method,output,smoke=False):
    frozen();protected();admission=admit()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from data.na_sfl_data import balanced_partitions,load_local_cifar10
    from models.model import FullModel,load_matching_state
    device=require_cuda();output=Path(output);output.mkdir()
    policy=read(B/'inputs/adaptive_policy.json')
    count=2 if smoke else 200
    save(output/'admission.json',admission)
    save(output/'config.json',dict(method=method,smoke=smoke,rounds=count,policy=policy))
    save(output/'device.json',dict(device='cuda:0',name=torch.cuda.get_device_name(0),physical_GPU=1,
                                  UUID=os.environ['CUDA_VISIBLE_DEVICES'],CPU_fallback=False))
    data=load_local_cifar10('/workspace/HSFL/src/datasets')
    partition=read(B/'inputs/partition.json')
    assert [x.tolist() for x in balanced_partitions(data[1],10,3000,.1,42)]==partition['ids']
    save(output/'partition.json',partition)
    torch.manual_seed(42);np.random.seed(42)
    full=FullModel('resnet18_cifar').to(device)
    reference_bottom,reference_top=split_models(full,MERGE_CUT)
    hashes=dict(client=digest(reference_bottom),server=digest(reference_top))
    target=read(B/'inputs/gpu0_initial_model_hashes.json')['base']
    assert all(hashes[k]==target[k] for k in hashes)
    save(output/'initial_model_hashes.json',hashes)
    del reference_bottom,reference_top
    metadata,costs=profile(full,device)
    save(output/'operation_profiles.json',metadata)
    planner=Planner(metadata,costs);native=public_functions()
    system_all=read(B/'inputs/system.json')
    pool={};top=None;rows=[];events=[];plans=[]
    cumulative=actual=control_total=0.;status='running';error=None;origin=time.perf_counter()
    save(output/'status.json',dict(status='running',phase='initial_test',completed_rounds=0,target_rounds=count))
    accuracy,loss=evaluate(full,data,device)
    save(output/'initial_evaluation.json',dict(test_accuracy=accuracy,test_loss=loss))
    try:
        for rid in range(1,count+1):
            frozen()
            save(output/'status.json',dict(status='running',round=rid,completed_rounds=len(rows),target_rounds=count))
            system=dict(system_all,links=system_all['round_links'][str(rid)])
            start=time.perf_counter();plan=planner.plan(method,system,rid)
            selected=plan['selected_clients'];batches=plan['batch_sizes'];cuts=plan['cuts'];shares=plan['server_shares_flops_s']
            lr=max(.005,.1*.993**(rid-1)) if method=='MergeSFL' else .0001+(.01-.0001)*(1+math.cos(math.pi*(rid-1)/200))/2
            if method=='MergeSFL':
                pool={}
                for cid in selected:
                    bottom,_=split_models(full,MERGE_CUT)
                    opt=torch.optim.SGD(bottom.parameters(),lr=lr*batches[cid]/128)
                    pool[cid]=dict(models=[bottom],optimizers=[opt],cut=MERGE_CUT)
                if top is None:_,top=split_models(full,MERGE_CUT)
                top.train();top_opt=torch.optim.SGD(top.parameters(),lr=lr)
            else:
                for cid in selected:pool[cid]=migrate(full,pool.get(cid),cuts[cid],lr)
                plan['optimizer_lifecycle']={cid:pool[cid]['lifecycle'] for cid in selected}
            for cid in selected:
                for model in pool[cid]['models']:model.train()
            control_s=time.perf_counter()-start;control_total+=control_s
            plan.update(base_learning_rate=lr,control_and_repartition_wall_s=control_s)
            plans.append(plan);save(output/'plans.json',plans)
            raw=output/'rounds'/f'{rid:03d}';save(raw/'plan.json',plan)
            finish={cid:metadata[cuts[cid]]['model_bytes']/(system['links'][cid]['dl_mbps']*1e6/8) for cid in selected}
            records=[];torch.cuda.synchronize();started=time.perf_counter()
            if method=='MergeSFL':
                steps=2 if smoke else policy['MergeSFL']['tau']
                streams={cid:iter(batch_stream(data,partition['ids'],cid,rid,batches[cid],steps=steps)) for cid in selected}
                for bid in range(steps):
                    graphs={};packets={};input_records={};arrivals={}
                    for cid in selected:
                        index,x,y,ids=next(streams[cid]);assert index==bid and len(y)==batches[cid]
                        input_records[cid]=dict(sample_ids=ids.tolist(),labels=y.tolist(),
                            input_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
                        x,y=x.to(device),y.to(device);z=pool[cid]['models'][0](x)
                        graphs[cid]=z;packets[cid]=SimpleNamespace(config=SimpleNamespace(neighbor_paras=[z.detach(),y]))
                        e=clock_event(system,metadata[MERGE_CUT],method,cid,bid,rid,len(y),finish[cid],system['server_tflops']*1e12)
                        arrivals[cid]=e['sd_receive_complete_s']
                    total_batch=sum(batches.values());service_start=max(arrivals.values())
                    m=metadata[MERGE_CUT]
                    service_end=service_start+(3*total_batch*m['server_forward']+2*m['server_params'])/(system['server_tflops']*1e12)
                    bsz=[batches.get(cid,0) for cid in range(10)]
                    loss,_=native.merge(None,top,top_opt,selected,bsz,[packets[cid] for cid in selected],device)
                    if not torch.isfinite(loss):raise ArithmeticError('nonfinite MergeSFL loss')
                    for cid in selected:
                        opt=pool[cid]['optimizers'][0];opt.zero_grad()
                        graphs[cid].backward(packets[cid].config.grad_in);opt.step()
                        n=batches[cid];link=system['links'][cid]
                        finish[cid]=service_end+n*m['activation_bytes']/(link['dl_mbps']*1e6/8)+(2*n*m['client_forward']+2*m['client_params'])/(system['client_tflops'][cid]*1e12)
                        e=dict(round=rid,client_id=cid,local_batch_index=bid,job_id=[rid,cid,bid],cut=MERGE_CUT,samples=n,
                            server_samples=n,full_local=False,activation_bytes=n*m['activation_bytes'],sd_payload_bytes=n*(m['activation_bytes']+8),
                            gradient_bytes=n*m['activation_bytes'],sd_receive_complete_s=arrivals[cid],server_start_s=service_start,
                            server_end_s=service_end,client_complete_s=finish[cid],shared_service_group=[rid,bid],
                            gradient_scale=total_batch/n,client_learning_rate=lr*n/128,**input_records[cid])
                        records.append(e)
                    del graphs,packets
            else:
                for cid in selected:
                    node=pool[cid];m=metadata[cuts[cid]]
                    for bid,x,y,ids in batch_stream(data,partition['ids'],cid,rid,batches[cid]):
                        if smoke and bid>=2:break
                        meta=dict(sample_ids=ids.tolist(),labels=y.tolist(),input_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
                        x,y=x.to(device),y.to(device);bottom=node['models'][0];opt=node['optimizers'][0]
                        if cuts[cid]==FULL_LOCAL:
                            opt.zero_grad();loss=F.cross_entropy(bottom(x),y)
                            if not torch.isfinite(loss):raise ArithmeticError('nonfinite HSFL local loss')
                            loss.backward();opt.step()
                        else:
                            z=bottom(x)
                            owner=SimpleNamespace(server_net=node['models'][1],optimizer_server=node['optimizers'][1],criterion=F.cross_entropy)
                            loss,grad,_=native.hsfl_server(owner,z.detach().requires_grad_(True),y)
                            if not torch.isfinite(loss):raise ArithmeticError('nonfinite HSFL split loss')
                            z.backward(grad);opt.step();opt.zero_grad()
                        e=clock_event(system,m,method,cid,bid,rid,len(y),finish[cid],shares[cid])
                        e.update(cut=cuts[cid],**meta);records.append(e);finish[cid]=e['client_complete_s']
            torch.cuda.synchronize();training_wall=time.perf_counter()-started
            started=time.perf_counter()
            if method=='MergeSFL':
                prefix=pool[selected[0]]['models'][0]
                native.hsfl_average(SimpleNamespace(global_model=prefix,device=device),
                    [pool[cid]['models'][0].state_dict() for cid in selected],[{} for cid in selected],
                    [batches[cid]/sum(batches.values()) for cid in selected])
                state=dict(prefix.state_dict());state.update(top.state_dict());full.load_state_dict(state)
                params=metadata[MERGE_CUT]['client_params']
            else:
                joined=[]
                for cid in selected:
                    state={}
                    for model in pool[cid]['models']:state.update(model.state_dict())
                    assert set(state)==set(full.state_dict());joined.append(state)
                native.hsfl_average(SimpleNamespace(global_model=full,device=device),joined,[{} for cid in selected],[.1]*10)
                for cid in selected:
                    for model in pool[cid]['models']:load_matching_state(model,full.state_dict())
                params=metadata[FULL_LOCAL]['client_params']
            for value in full.state_dict().values():
                if not value.is_cuda or not torch.isfinite(value).all():raise ArithmeticError('invalid aggregate state')
            torch.cuda.synchronize();agg_wall=time.perf_counter()-started
            aggregate_s=params*(2*len(selected)-1)/(system['server_tflops']*1e12)
            completion=max(finish[cid]+metadata[cuts[cid]]['model_bytes']/(system['links'][cid]['ul_mbps']*1e6/8) for cid in selected)
            horizon=max(finish.values());duration=completion+aggregate_s
            cumulative+=duration;actual+=training_wall+agg_wall
            started=time.perf_counter();accuracy,loss=evaluate(full,data,device);eval_wall=time.perf_counter()-started
            model_bytes=sum(metadata[cuts[cid]]['model_bytes'] for cid in selected)
            row=dict(round=rid,test_accuracy=accuracy,test_loss=loss,elapsed_wall_s=cumulative,
                virtual_training_s=horizon,virtual_aggregation_s=duration-horizon,
                virtual_training_fedavg_cumulative_s=cumulative,actual_training_fedavg_cumulative_s=actual,
                actual_training_wall_s=training_wall,actual_aggregation_wall_s=agg_wall,actual_evaluation_wall_s=eval_wall,
                actual_control_and_repartition_wall_s=control_s,control_wall_cumulative_s=control_total,
                raw_elapsed_wall_s=time.perf_counter()-origin,selected_clients=selected,batch_sizes=batches,cuts=cuts,
                server_shares_flops_s=shares,actual_samples=sum(x['samples'] for x in records),
                local_samples={cid:sum(x['samples'] for x in records if x['client_id']==cid) for cid in selected},
                server_steps=(steps if method=='MergeSFL' else sum(not x['full_local'] for x in records)),
                client_steps=len(records),full_local_clients=[cid for cid in selected if cuts[cid]==FULL_LOCAL],
                sd_payload_bytes=sum(x['sd_payload_bytes'] for x in records),gradient_bytes=sum(x['gradient_bytes'] for x in records),
                model_upload_bytes=model_bytes,model_broadcast_bytes=model_bytes,base_learning_rate=lr,
                adaptation_enabled=True,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
            save(raw/'jobs.json',records);save(raw/'metrics.json',row);save(raw/'system.json',dict(links=system['links'],client_tflops=system['client_tflops'],server_tflops=system['server_tflops']))
            rows.append(row);events.extend({k:v for k,v in x.items() if k not in ('sample_ids','labels','input_sha256')} for x in records if not x['full_local'])
            save(output/'rounds.json',rows);planner.completed(selected)
            save(output/'status.json',dict(status='running',completed_rounds=len(rows),target_rounds=count,latest=row))
            print(__import__('json').dumps(dict(event='round_complete',method=method,round=rid,accuracy=accuracy,
                  visits=row['actual_samples'],selected=selected,batches=batches,cuts=cuts,virtual_s=duration)),flush=True)
        status='completed'
    except BaseException:
        status='failed';error=traceback.format_exc();(output/'exception.log').write_text(error);raise
    finally:
        summary=dict(status=status,error=error,method=method,completed_rounds=len(rows),target_rounds=count,
            latest_accuracy=rows[-1]['test_accuracy'] if rows else None,
            final_accuracy=rows[-1]['test_accuracy'] if status=='completed' else None,
            best_accuracy=max(x['test_accuracy'] for x in rows) if rows else None,
            last10_mean=sum(x['test_accuracy'] for x in rows[-10:])/len(rows[-10:]) if rows else None,
            actual_samples=sum(x['actual_samples'] for x in rows),virtual_training_fedavg_s=cumulative,
            actual_training_fedavg_s=actual,control_and_repartition_wall_s=control_total,
            sd_payload_bytes=sum(x['sd_payload_bytes'] for x in rows),gradient_bytes=sum(x['gradient_bytes'] for x in rows),
            model_exchange_bytes=sum(x['model_upload_bytes']+x['model_broadcast_bytes'] for x in rows),
            paper_adaptation_enabled=True,unknown_implementation_details='inputs/adaptive_policy.json',
            author_exact_implementation_claimed=False,checkpoint_resume=False)
        save(output/'summary.json',summary);save(output/'status.json',summary)
        if rows:plot(output,rows,events,method+' PAPER-ADAPTIVE',status+(' SMOKE' if smoke else ''))
        frozen();protected()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['MergeSFL','HSFL'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();run(args.method,args.output,args.smoke)
