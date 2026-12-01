"""Phase1: reuse native ResNet18 SplitFedV2/data/FedAvg; local observers only."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parents[1]
UUID='GPU-7d535c37-129f-638e-71e0-06eeae4751f5'

def dump(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def frozen():
    for rel,h in json.loads((ROOT/'source_sha256.json').read_text()).items():assert sha(SOURCE/rel)==h,rel
    for rel,h in json.loads((ROOT/'input_sha256.json').read_text()).items():assert sha(ROOT/rel)==h,rel

def admit():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:raise RuntimeError('expose only physical GPU0 A5000 UUID')
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    gpu=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=uuid,utilization.gpu,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    uuid,util,free,total=[x.strip() for x in gpu.split(',')]
    if uuid!=UUID or float(util)!=0 or float(free)<.8*float(total) or any(l.split(',')[0].strip()==UUID for l in apps.splitlines()):raise RuntimeError('GPU0 busy; no wait or fallback')
    return dict(gpu=gpu,compute_apps_before=apps)

def config(out,rounds=20,cap=None):
    from utils.na_sfl_config import load_config
    return load_config(overrides=dict(model='resnet18_cifar',dataset='cifar10',n_clients=10,samples_per_client=3000,
        partition='dirichlet',dirichlet_alpha=.1,batch_size=128,cut=2,seed=42,rounds=rounds,
        method='splitfedv2',aux_client_count=0,network=None,compute_model=None,client_compute_seconds={},
        random_sd={},pipeline={},prototype={},slow_client_ids=[],max_batches_per_client=cap,
        data_path='/workspace/HSFL/src/datasets',result_path=str(out),device=0,
        server_policy='individual',augmentation=True))

def build_owner(cfg,out):
    import logging
    from utils.na_sfl_train import NASFLTrainer
    logger=logging.getLogger('phase1:'+str(out));logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(Path(out)/'native.log'))
    return NASFLTrainer(cfg,out,{},logger)

def csv_rows(path,rows):
    import csv
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def train(args):
    admission=admit()
    import torch
    import numpy as np
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from data.data import partition_metadata
    from utils.na_sfl_train import model_digest
    from utils.deit_async import run_async_round
    from utils.sflv2 import sflv2_fp32
    from utils.na_sfl_async_resources import close_async_resources
    from phase1_difficulty.probe import AuxiliaryBank,ProbeServer
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    dump(out/'admission.json',admission)
    cfg=config(out,args.rounds,2 if args.smoke else None);dump(out/'config.json',cfg)
    data=load_local_cifar10(cfg['data_path'])
    parts=balanced_partitions(data[1],10,3000,.1,42)
    dump(out/'partition.json',dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,42)))
    owner=build_owner(cfg,out);bank=AuxiliaryBank(cfg,owner.device,out)
    original_initial=dict(owner.initial_hashes)
    owner.server=ProbeServer(owner.server.model,owner.server_optimizer_config,bank)
    assert owner.initial_hashes==original_initial
    assert cfg['network'] is cfg['compute_model'] is None and not any(cfg['client_compute_seconds'].values())
    assert cfg['auxiliary_fedavg'] is False and all(n.auxiliary_head is None for n in owner.clients)
    dump(out/'initial_model_hashes.json',original_initial)
    dump(out/'probe_policy.json',dict(detached_auxiliary=True,full_sd=True,gradient_source='Server CE only',
        aux_fedavg=False,aux_optimizer='persistent, independent per client/type',
        gradient_rounds=[1,5,10,15,20],gradient_local_batch_indices=[0],selection_used_in_training=False,
        fifo_unchanged=True,exact_fcfs_order_across_separate_wall_runs_not_claimed=True,
        diagnostic_placement='local observers executed serially in shared GPU Server callback; no physical distributed timing claim',
        all_logits_pre_update=True,parameters=bank.parameter_counts))
    accuracy=[];round_metrics=[];all_jobs=[];origin=time.perf_counter();cumulative=0.;status='running';reason=None
    dump(out/'status.json',dict(status='running',phase='initial_test',pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        initial=owner._evaluate(data[2],data[3]);dump(out/'initial_evaluation.json',dict(test_accuracy=initial[0],test_ce_loss=initial[1],samples=initial[2]))
        for rid in range(1,args.rounds+1):
            frozen();bank.begin_round(rid)
            for node in owner.clients:node.model.train()
            owner.server.model.train();server_before=owner.server.version
            started=time.perf_counter()
            with sflv2_fp32():jobs=run_async_round(owner,data[0],data[1],parts,rid)
            training_wall=time.perf_counter()-started
            expected=10*(2 if args.smoke else 24)
            assert len(jobs)==owner.server.version-server_before==expected
            assert sum(j['samples'] for j in jobs)==(2560 if args.smoke else 30000)
            assert all(j['gradient_mode']=='server' and j['gradient_bytes']==j['activation_bytes'] for j in jobs)
            assert all(not j['auxiliary_updated'] and all(v['target_s']==0 for v in j['client_phase_padding'].values()) for j in jobs)
            assert len(bank.blocks)==len(jobs) and all(not n.pending for n in owner.clients)
            for cid in range(10):assert bank.update_counts[cid,'A']==bank.update_counts[cid,'B']==rid*(2 if args.smoke else 24)
            weights=[sum(j['samples'] for j in jobs if j['client_id']==cid) for cid in range(10)]
            started=time.perf_counter();owner._aggregate(weights,rid);aggregation_wall=time.perf_counter()-started
            assert owner.server.version==server_before+expected
            # Separate actual Test/log/diagnostic output from training+FedAvg.
            cumulative+=training_wall+aggregation_wall
            started=time.perf_counter();test=owner._evaluate(data[2],data[3]);eval_wall=time.perf_counter()-started
            raw=out/'rounds'/f'{rid:02d}';raw.mkdir(parents=True)
            dump(raw/'jobs.json',jobs);dump(raw/'server_batches.json',owner.last_async_batches)
            bank.write_round(jobs)
            row=dict(seed=42,round=rid,server_test_accuracy=test[0],server_test_ce=test[1],
                server_online_accuracy=sum(j['correct'] for j in jobs)/sum(j['samples'] for j in jobs)*100,
                server_online_ce=sum(j['loss']*j['samples'] for j in jobs)/sum(j['samples'] for j in jobs),
                samples=sum(j['samples'] for j in jobs),server_steps=expected,client_steps=expected,
                actual_training_wall_s=training_wall,actual_fedavg_wall_s=aggregation_wall,
                actual_test_wall_s=eval_wall,cumulative_training_fedavg_s=cumulative,
                raw_actual_elapsed_s=time.perf_counter()-origin,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(owner.device))
            accuracy.append(row);csv_rows(out/'training_accuracy.csv',accuracy)
            round_metrics.append(dict(round=rid,test_accuracy=test[0],training_wall_s_debug_only=training_wall,
                elapsed_wall_s=cumulative,actual_evaluation_wall_s=eval_wall,phase1_tta_not_evaluated=True))
            all_jobs.extend(dict(j,sd_receive_complete_s=j.get('sd_receive_complete_s',j['enqueue_s'])) for j in jobs)
            dump(out/'rounds.json',round_metrics);dump(raw/'metrics.json',row)
            dump(out/'status.json',dict(status='running',phase='training',pid=os.getpid(),completed_rounds=rid,target_rounds=args.rounds,latest=row))
            print(json.dumps(dict(event='round_complete',**row)),flush=True)
        status='completed'
    except BaseException:
        status='failed';reason=traceback.format_exc();(out/'exception.log').write_text(reason)
    finally:
        close_async_resources(owner)
        if bank.current is not None:bank.current=None
        for node in owner.clients:node.pending=None
        summary=dict(status=status,reason=reason,completed_rounds=len(accuracy),target_rounds=args.rounds,
            final=accuracy[-1] if accuracy else None,parameters=bank.parameter_counts,
            total_samples=sum(r['samples'] for r in accuracy),jobs=len(all_jobs),
            initial=original_initial,checkpoint_saved=False,simulation_called=False,
            tta_evaluated=False,raw_elapsed_before_reporting_s=time.perf_counter()-origin)
        dump(out/'summary.json',summary)
        from utils.na_sfl_standard_plots import render_standard_four
        manifest=render_standard_four(out,round_metrics,all_jobs,method_label='SplitFedV2 + detached Aux A/B | Phase1 diagnostic only')
        manifest.update(run_status=status,phase1_tta_evaluated=False,
            time_basis='actual training+FedAvg; Test/output excluded; diagnostic overhead included',
            server_wrapper_interval_includes_auxiliary_observers=True,
            server_cuda_forward_backward_spans_exclude_aux_observers=True)
        dump(out/'standard_plots/four_plot_manifest.json',manifest)
        if status=='completed':
            from phase1_difficulty.analyze import analyze
            summary['analysis']=analyze(out)
        summary['raw_elapsed_including_reporting_s']=time.perf_counter()-origin
        dump(out/'summary.json',summary);dump(out/'status.json',summary)
        print(json.dumps(dict(event='finished',status=summary['status'],completed_rounds=len(accuracy))),flush=True)
    if status!='completed':raise RuntimeError(reason)
    return summary
