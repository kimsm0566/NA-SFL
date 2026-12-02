import argparse
import copy
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from nasfl_align_20261130.config import METHODS,ETF,ALIGNMENT
from nasfl_align_20261130.modules import build_aux,etf_server_classifier
from nasfl_align_20261130.aux_fedavg import average_auxiliaries
from nasfl_align_20261130.alignment import Probe
from nasfl_v2_20261128.events import simulate,slack
from nasfl_v2_20261128.controller import Controller
from nasfl_v2_20261128.learning import Executor
from nasfl_v2_20261128.kd import Cache
from nasfl_v2_20261128.evaluation import evaluate
from phase1_difficulty.train import dump,config,build_owner,sha
from adaptive_sd.csv_io import append
from phase25_selective.admission import admit
from utils.sflv2 import sflv2_fp32
from utils.na_sfl_train import model_digest
from utils.sflv2 import _optimizer

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parents[1]

def frozen():
    for name,base in [('source_sha256.json',SOURCE),('input_sha256.json',ROOT)]:
        for rel,h in json.loads((ROOT/name).read_text()).items():assert sha(base/rel)==h,(name,rel)

def owner_for(cfg,out,coupled):
    owner=build_owner(cfg,out)
    if not coupled:
        from phase25_selective.client import SelectiveClient
        owner.clients=[SelectiveClient(n.client_id,n.model,owner.client_optimizer_config,'mix80') for n in owner.clients]
    return owner

def configure_owner(owner,method,etf):
    """Applied after native initial hashes. Fresh modules are drawn from forked RNG streams
    so data/augmentation RNG is identical to v2 A0."""
    from phase25_selective.runtime import seed
    device=owner.device;changed={}
    def forked(name,fn):
        cpu=torch.random.get_rng_state().clone();cuda=torch.cuda.get_rng_state(device).clone()
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(seed(name));torch.cuda.manual_seed(seed(name));value=fn()
        assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state(device))
        return value
    if method['aux']!='MLP128':
        shared=forked('aux_initialization:'+method['aux']+':'+method['head'],lambda:build_aux(method,etf,ETF).to(device))
        for n in owner.clients:
            n.observer=copy.deepcopy(shared)  # no global RNG draw
            n.observer_optimizer=_optimizer(n.observer,owner.client_optimizer_config)
        changed['auxiliary']=method['aux']+'/'+method['head']+' shared initialization'
    elif method['aux_fedavg']:
        # Shared start, as for the Backbone: client0's native MLP128 initialization.
        state=owner.clients[0].observer.state_dict()
        for n in owner.clients:
            n.observer.load_state_dict(state);n.observer_optimizer=_optimizer(n.observer,owner.client_optimizer_config)
        changed['auxiliary']='MLP128 client0 initialization shared'
    if method['server_etf']:
        owner.server.model.classifier=forked('server_etf_projection',lambda:etf_server_classifier(etf,ETF).to(device))
        owner.server.optimizer=_optimizer(owner.server.model,owner.server_optimizer_config)
        changed['server']='fc(512->10) -> proj Linear(512,512) + fixed ETF'
    return changed

def save_checkpoint(owner,out,partition,cfg,method,rid):
    def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    torch.save(dict(round=rid,method=method,config=cfg,test_partition=partition,
        global_client=state(owner.clients[0].model),server=state(owner.server.model),
        auxiliary={} if METHODS[method]['coupled'] else {n.client_id:state(n.observer) for n in owner.clients},
        purpose='Inference-only, optimizer/resume unsupported'),out/'final_inference_checkpoint.pt')

def train(args):
    frozen();admit();os.environ['HSFL_AUX_ARCH']='MLP128'
    from phase25_selective import runtime
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from data.data import partition_metadata
    from utils.na_sfl_async_resources import close_async_resources
    runtime.configure(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    method=METHODS[args.method];cfg=config(out,args.rounds,2 if args.smoke else None)
    cfg['nasfl_v2']=dict(method=args.method,**method,primary_metric='Full-Server',inference_auxiliary=False)
    cfg['alignment']=dict(etf=ETF,metric=ALIGNMENT)
    dump(out/'config.json',cfg)
    settings=json.loads((ROOT/'inputs/v2.json').read_text());system=json.loads((ROOT/'inputs'/f'system_{args.method}.json').read_text())
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,42)
    expected=json.loads((ROOT/'inputs/train_partition.json').read_text())
    partition=dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,42))
    assert partition==expected;dump(out/'partition.json',partition)
    test_partition=json.loads((ROOT/'inputs/test_partition.json').read_text());dump(out/'test_partition.json',test_partition)
    owner=owner_for(cfg,out,method['coupled']);caches=[Cache() for _ in range(10)]
    controller=Controller(10,256 if args.smoke else 3000,settings['controller'])
    initial=dict(base=owner.initial_hashes,auxiliary={} if method['coupled'] else {str(n.client_id):model_digest(n.observer) for n in owner.clients})
    dump(out/'initial_model_hashes.json',initial)
    assert initial['base']==json.loads((ROOT/'inputs/initial_model_hashes.json').read_text())['base']
    reference_aux=json.loads((ROOT/'inputs/initial_model_hashes.json').read_text())['observers']
    if not method['coupled']:assert initial['auxiliary']==reference_aux
    etf=torch.load(ROOT/'inputs/simplex_etf.pt')['etf']
    changes=configure_owner(owner,method,etf)
    dump(out/'alignment_initialization.json',dict(changes=changes,
        auxiliary={str(n.client_id):model_digest(n.observer) for n in owner.clients},server=model_digest(owner.server.model)))
    rng=torch.random.get_rng_state().clone();probe=Probe(data,ALIGNMENT,42);assert torch.equal(rng,torch.random.get_rng_state())
    sizes=[128,128] if args.smoke else [128]*23+[56]
    links=[dict(ul_mbps=10. if i<3 else 50. if i<7 else 100.,dl_mbps=10. if i<3 else 50. if i<7 else 100.) for i in range(10)]
    deadline=None
    if method.get('deadline'):
        from nasfl_align_20261130 import deadline as dt
        deadline=dt.Deadline(method['deadline']['floor'],sizes,links)
        if method['selection']=='etf_dist':
            import nasfl_v2_20261128.learning as learning_module
            dt.install(learning_module)
            for n in owner.clients:dt.hook_observer(n.observer)
    cumulative=0.;origin=time.perf_counter();rounds=[];estimates=[(0.,0.)]*10;all_jobs=[]
    try:
        for rid in range(1,args.rounds+1):
            frozen();round_started=time.perf_counter();minimum=list(controller.minimum) if method['controller'] else list(method['fixed_budget']) if method.get('fixed_budget') and rid>=3 else deadline.budgets() if deadline and rid>=3 else [1.]*10
            def predict(vector):return simulate(system,links,vector,sizes,method['mkd'],rid,method['coupled'],estimates=estimates)['round_time']
            if method['controller'] and rid>=3:
                final,planning=slack(minimum,predict)
            else:
                final=list(minimum);t=predict(final);planning=dict(target_round_time=t,predicted_round_time=t,search_evaluations=1,accepted_slack_steps=0)
            dump(out/f'plan_round{rid:03d}.json',dict(round=rid,minimum=minimum,final=final,prediction_links=links,
                observed_through_round=rid-1,**planning))
            # Current round trace is accessed only after the plan is fixed.
            actual_links=system['round_links'][str(rid)]
            batches={}
            for cid in range(10):
                for bid,(x,y,ids) in owner._client_batches(data[0],data[1],parts[cid],rid,cid):batches[cid,bid]=(x,y,ids)
                if method['mkd']:caches[cid].begin(rid)
            assert len(batches)==10*len(sizes)
            for n in owner.clients:
                n.model.train()
                if not method['coupled']:n.observer.train()
            owner.server.model.train();executor=Executor(owner,batches,rid,method,caches)
            if deadline and method['selection']=='etf_dist':executor.client=dt.LabelPeek(executor)
            with sflv2_fp32():result=simulate(system,actual_links,final,sizes,method['mkd'],rid,method['coupled'],executor=executor)
            assert not executor.batches and not executor.packets and not executor.responses
            assert result['server_order']==executor.server_sequence
            for row in result['jobs']:row.update(executor.records[row['client_id'],row['batch_id']])
            jobs=result['jobs'];assert sum(j['samples'] for j in jobs)==(2560 if args.smoke else 30000)
            if not method['coupled']:assert all(j['server_gradient_bytes']==j['gradient_download_bytes']==0 for j in jobs)
            raw=out/'rounds'/f'{rid:03d}';raw.mkdir(parents=True);dump(raw/'events.json',result)
            if executor.arrays:
                arrays={k:np.concatenate([r[k] for r in executor.arrays]) for k in executor.arrays[0]}
                np.savez_compressed(raw/'selection.npz',**arrays)
            weights=[sum(j['samples'] for j in jobs if j['client_id']==i) for i in range(10)]
            aligned_wall=time.perf_counter()
            pre,pre_clients=probe.pre_fedavg(owner,rid)
            before=[(model_digest(n.observer),id(n.observer_optimizer),n.observer_steps) for n in owner.clients]
            owner._aggregate(weights,rid)
            after=[(model_digest(n.observer),id(n.observer_optimizer),n.observer_steps) for n in owner.clients]
            assert before==after and all(not n.optimizer.state for n in owner.clients)
            record=dict(owner.aggregation_records[-1])
            if method['aux_fedavg']:
                record['auxiliary_fedavg_applied']=average_auxiliaries(owner.clients,weights,owner.client_optimizer_config)
                digests={model_digest(n.observer) for n in owner.clients};assert len(digests)==1
                assert all(not n.observer_optimizer.state for n in owner.clients)
            dump(raw/'aggregation.json',record)
            post=probe.post_fedavg(owner,rid)
            append(out/'alignment.csv',[dict(**pre,**{k:v for k,v in post.items() if k!='round'},actual_alignment_wall_s=time.perf_counter()-aligned_wall)])
            append(out/'alignment_client.csv',pre_clients)
            if method['mkd']:
                for cache in caches:cache.rotate()
            stats=executor.statistics();cumulative+=result['round_time'];training_wall=time.perf_counter()-round_started
            # This round's observed links are now legal inputs for future predictions.
            links=actual_links
            estimates=[]
            for cid in range(10):
                own=[j for j in jobs if j['client_id']==cid];sel=sum(j['selected_samples'] for j in own);vis=sum(j['samples'] for j in own)
                correct=sum(j.get('server_correct',0) for j in own)
                estimates.append((correct/vis,sum(j['client_ce_correct'] for j in own)/vis))
            def future_predict(vector):return simulate(system,links,vector,sizes,method['mkd'],rid+1,method['coupled'],estimates=estimates)['round_time']
            decisions=controller.update(rid,stats,result['round_time'],future_predict) if method['controller'] else None
            if deadline:
                plan=dict(deadline.last) if rid>=3 and deadline.last else dict(rho=None,deadline_s=None,budgets=[1.]*10)
                hist=[[0]*10 for _ in range(10)]
                for a in executor.arrays:
                    for cid,label,sel in zip(a['client_id'],a['label'],a['selected']):
                        if sel:hist[int(cid)][int(label)]+=1
                record=deadline.update(rid,actual_links,stats)
                append(out/'deadline.csv',[dict(record,planned_rho=plan['rho'],planned_deadline_s=plan['deadline_s'],
                    budgets=json.dumps(final),selected_class_histogram=json.dumps(hist),virtual_round_time=result['round_time'])])
            if decisions:append(out/'controller_decisions.csv',decisions)
            dump(raw/'monitoring.json',stats);dump(raw/'controller.json',controller.state())
            evaluated=time.perf_counter()
            with sflv2_fp32():evaluation,client_eval,class_eval=evaluate(owner,data,test_partition,method['coupled'],out,rid)
            evaluation_wall=time.perf_counter()-evaluated
            append(out/'test_client_accuracy.csv',client_eval);append(out/'test_class_accuracy.csv',class_eval)
            client_rows=[];horizon=result['training_time'];state_bytes=system['client_model_state_bytes']
            for cid in range(10):
                own=[j for j in jobs if j['client_id']==cid];n=sum(j['samples'] for j in own);selected=sum(j['selected_samples'] for j in own)
                def total(key):return sum(j[key] for j in own)
                ka=total('kd_a2s_count');ks=total('kd_s2a_count');mon=stats[cid];decision=decisions[cid] if decisions else {}
                client_rows.append(dict(round=rid,client_id=cid,network_group='slow' if cid<3 else 'medium' if cid<7 else 'fast',
                    uplink_bandwidth=actual_links[cid]['ul_mbps'],downlink_bandwidth=actual_links[cid]['dl_mbps'],minimum_budget=minimum[cid],
                    slack_budget=final[cid]-minimum[cid],final_budget=final[cid],actual_selected_ratio=selected/n,
                    budget_decision=decision.get('decision','full'),budget_decision_reason=decision.get('reason','fixed_full'),
                    total_local_samples=n,selected_samples=selected,monitoring_samples=total('monitoring_samples'),hard_samples=total('hard_samples'),random_easy_samples=total('random_easy_samples'),
                    mean_auxiliary_entropy=total('auxiliary_entropy_sum')/n if not method['coupled'] else None,
                    high_entropy_ratio=total('high_entropy_count')/n if not method['coupled'] else None,
                    auxiliary_ce=sum(j['client_ce']*j['samples'] for j in own)/n if not method['coupled'] else None,
                    server_ce=mon['server_ce'],knowledge_deficit=mon['gap'],ema_knowledge_deficit=controller.ema_gap[cid],ema_server_ce=controller.ema_ce[cid],
                    gap_change=decision.get('gap_change'),ce_change=decision.get('ce_change'),learning_efficiency=decision.get('learning_efficiency'),
                    kd_a2s_loss=sum(j['kd_a2s_loss']*j['kd_a2s_count'] for j in own)/ka if ka else 0.,
                    kd_s2a_loss=sum(j['kd_s2a_loss']*j['kd_s2a_count'] for j in own)/ks if ks else 0.,
                    kd_a2s_sample_count=ka,kd_s2a_sample_count=ks,cache_hits=total('cache_hits'),cache_hit_rate=total('cache_hits')/n,
                    kd_s2a_application_ratio=ks/n,
                    client_compute_time=sum(j['client_forward_end_s']-j['client_forward_start_s']+j['client_backward_s'] for j in own),
                    client_upload_time=sum(j['upload_tx_end_s']-j['upload_start_s'] for j in own),
                    client_download_time=sum(j['download_end_s']-j['download_start_s'] for j in own),
                    client_upload_queue_wait=total('client_upload_queue_wait_s'),server_queue_wait=total('server_queue_wait_s'),
                    client_completion_time=result['client_completion'][cid],client_idle_time=horizon-result['client_completion'][cid],
                    sd_upload_bytes=total('sd_upload_bytes'),aux_logit_upload_bytes=total('aux_logit_upload_bytes'),
                    auxiliary_ce_upload_bytes=total('auxiliary_ce_upload_bytes'),metadata_upload_bytes=total('metadata_upload_bytes'),
                    server_logit_download_bytes=total('server_logit_download_bytes'),gradient_download_bytes=total('gradient_download_bytes'),
                    metadata_download_bytes=total('metadata_download_bytes'),model_upload_bytes=state_bytes,model_download_bytes=state_bytes))
            append(out/'client_metrics.csv',client_rows)
            ka=sum(j['kd_a2s_count'] for j in jobs);ks=sum(j['kd_s2a_count'] for j in jobs);n=sum(weights);monitor=sum(s['count'] for s in stats)
            row=dict(round=rid,method=args.method,**evaluation,misalignment_ratio=pre['misalignment_ratio'],
                server_on_local_accuracy_mean=pre['server_on_local_accuracy_mean'],virtual_round_time=result['round_time'],virtual_cumulative_time=cumulative,
                actual_wall_clock_time=time.perf_counter()-origin,actual_training_wall_s=training_wall,actual_evaluation_wall_s=evaluation_wall,
                total_selected_sd=sum(j['selected_samples'] for j in jobs),total_monitoring_sd=monitor,total_hard_sd=sum(j['hard_samples'] for j in jobs),
                total_random_easy_sd=sum(j['random_easy_samples'] for j in jobs),total_local_samples=n,
                mean_server_ce=sum(j['server_ce']*j['server_samples'] for j in jobs)/max(1,sum(j['server_samples'] for j in jobs)),
                mean_auxiliary_ce=sum(j['client_ce']*j['samples'] for j in jobs)/n if not method['coupled'] else None,
                mean_knowledge_deficit=sum(s['gap_sum'] for s in stats)/monitor if monitor else None,
                mean_kd_a2s_loss=sum(j['kd_a2s_loss']*j['kd_a2s_count'] for j in jobs)/ka if ka else 0.,
                mean_kd_s2a_loss=sum(j['kd_s2a_loss']*j['kd_s2a_count'] for j in jobs)/ks if ks else 0.,
                kd_a2s_sample_count=ka,kd_s2a_sample_count=ks,cache_hit_rate=sum(j['cache_hits'] for j in jobs)/n,
                kd_s2a_application_ratio=ks/n,server_compute_time=result['server_busy_s'],server_queue_wait_time=result['total_server_queue_wait_s'],
                server_utilization=result['server_busy_s']/result['round_time'],target_round_time=planning['target_round_time'],
                predicted_round_time=planning['predicted_round_time'],actual_virtual_round_time=result['round_time'],
                round_time_prediction_error=result['round_time']-planning['target_round_time'],
                aggregation_time=result['aggregation']['total_s'],sd_upload_bytes=sum(j['sd_upload_bytes'] for j in jobs),
                gradient_download_bytes=sum(j['gradient_download_bytes'] for j in jobs),mean_idle_time=float(np.mean([c['client_idle_time'] for c in client_rows])))
            append(out/'round_metrics.csv',[row]);rounds.append(row);dump(out/'rounds.json',rounds)
            dump(out/'status.json',dict(status='running',completed_rounds=rid,target_rounds=args.rounds,latest=row))
            all_jobs.extend(jobs)
            print(json.dumps(dict(event='round_complete',**row)),flush=True)
        save_checkpoint(owner,out,test_partition,cfg,args.method,args.rounds)
        dump(out/'summary.json',dict(status='completed',method=args.method,rounds=args.rounds,final=rounds[-1],primary='Full-Server'))
        dump(out/'status.json',dict(status='completed',completed_rounds=args.rounds,target_rounds=args.rounds))
        pass  # v2 single() report is run separately; alignment plots by report.py
    finally:
        close_async_resources(owner)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=list(METHODS),required=True);p.add_argument('--output',required=True)
    p.add_argument('--rounds',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    assert a.rounds==(3 if a.smoke else 100)
    train(a)
