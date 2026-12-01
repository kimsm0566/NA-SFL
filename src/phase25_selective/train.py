"""Fresh20R native FCFS training, all original Client batches retained."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parents[1]
from phase1_difficulty.train import admit,config as base_config,build_owner,dump,sha,csv_rows
from phase25_selective.selection import MODES
from phase25_selective import runtime
from phase25_selective.admission import admit

def frozen():
    for rel,h in json.loads((ROOT/'source_sha256.json').read_text()).items():assert sha(SOURCE/rel)==h,rel
    for rel,h in json.loads((ROOT/'input_sha256.json').read_text()).items():assert sha(ROOT/rel)==h,rel

def config(out,mode,rounds=20,cap=None):
    if mode not in MODES:raise ValueError('unknown Phase2.5 selection mode')
    cfg=base_config(out,rounds,cap)
    cfg['seed']=runtime.SEED
    cfg['phase2']=dict(selection_mode=mode,sd_ratio=.2,warmup_rounds=1,aux_type='phase1_residual_B',
        aux_detach=True,enable_local_backbone_loss=False,server_gradient_scaling=1.)
    return cfg

def attach(owner,mode):
    from phase25_selective.client import SelectiveClient,SelectedServer
    owner.clients=[SelectiveClient(c.client_id,c.model,owner.client_optimizer_config,mode) for c in owner.clients]
    owner.server=SelectedServer(owner.server.model,owner.server_optimizer_config)
    return owner

def train(args):
    admission=admit(Path(args.output).parent/(Path(args.output).name+'_admission.json'))
    import numpy as np
    import torch
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from data.data import partition_metadata
    from utils.na_sfl_train import model_digest
    from utils.deit_async import run_async_round
    from utils.sflv2 import sflv2_fp32
    from utils.na_sfl_async_resources import close_async_resources
    from phase25_selective.metrics import record_round,append
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cfg=config(out,args.mode,args.rounds,2 if args.smoke else None);dump(out/'config.json',cfg);dump(out/'admission.json',admission)
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,runtime.SEED)
    partition=dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,runtime.SEED));dump(out/'partition.json',partition)
    owner=attach(build_owner(cfg,out),args.mode)
    initial=dict(base=owner.initial_hashes,observers={str(n.client_id):model_digest(n.observer) for n in owner.clients})
    dump(out/'initial_model_hashes.json',initial)
    dump(out/'policy.json',dict(phase='Phase2.5',full_auxiliary_batch=True,auxiliary_detached=True,
        aux_models_adam_persistent=True,aux_fedavg=False,gradient_scaling=1.,server_mean_ce='selected m samples',
        missing_cut_gradient='no direct gradient; original full-forward Client BN coupling retained',
        server_oracle=False,network_simulation=False,compute_simulation=False,tta_evaluated=False,
        scheduler='unchanged native live_async individual FCFS; wall interleaving not deterministic',
        ranking_ties='original batch position ascending',model_bytes='logical full Client state upload+broadcast; Aux excluded'))
    assert cfg['network'] is cfg['compute_model'] is None and not any(cfg['client_compute_seconds'].values())
    accuracy=[];round_metrics=[];all_jobs=[];cumulative=0.;origin=time.perf_counter();status='running';reason=None
    dump(out/'status.json',dict(status='running',mode=args.mode,phase='initial_test',pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        test=owner._evaluate(data[2],data[3]);dump(out/'initial_evaluation.json',dict(accuracy=test[0],loss=test[1],samples=test[2]))
        for rid in range(1,args.rounds+1):
            frozen()
            for node in owner.clients:node.model.train();node.observer.train()
            owner.server.model.train();before=owner.server.version;owner.server.inputs=[]
            started=time.perf_counter()
            with sflv2_fp32():jobs=run_async_round(owner,data[0],data[1],parts,rid)
            training_s=time.perf_counter()-started;expected_jobs=20 if args.smoke else 240
            expected_original=2560 if args.smoke else 30000
            expected_selected=expected_original if args.mode=='full' or rid==1 else (520 if args.smoke else 6100)
            assert len(jobs)==owner.server.version-before==expected_jobs
            assert sum(j['samples'] for j in jobs)==expected_original and sum(j['server_samples'] for j in jobs)==expected_selected
            assert all(j['gradient_mode']=='server' and j['gradient_scale_to_local_mean']==1. and j['gradient_bytes']==j['activation_bytes'] for j in jobs)
            assert all(j['auxiliary_updated'] and all(v['target_s']==0 for v in j['client_phase_padding'].values()) for j in jobs)
            assert len(owner.server.inputs)==expected_jobs and sum(v['samples'] for v in owner.server.inputs)==expected_selected
            assert all(n.pending is None and n._observer_loss is None and n.observer_steps==rid*(2 if args.smoke else 24) for n in owner.clients)
            observer_before=[(id(n.observer_optimizer),model_digest(n.observer),[float(v['step']) for v in n.observer_optimizer.state.values()]) for n in owner.clients]
            model_upload=sum(sum(t.numel()*t.element_size() for t in n.model.state_dict().values()) for n in owner.clients)
            weights=[sum(j['samples'] for j in jobs if j['client_id']==cid) for cid in range(10)]
            started=time.perf_counter();owner._aggregate(weights,rid);fedavg_s=time.perf_counter()-started
            observer_after=[(id(n.observer_optimizer),model_digest(n.observer),[float(v['step']) for v in n.observer_optimizer.state.values()]) for n in owner.clients]
            assert observer_before==observer_after and all(not n.optimizer.state for n in owner.clients)
            assert owner.server.version==before+expected_jobs
            cumulative+=training_s+fedavg_s
            started=time.perf_counter();test=owner._evaluate(data[2],data[3]);test_s=time.perf_counter()-started
            raw=out/'rounds'/f'{rid:02d}';raw.mkdir(parents=True)
            dump(raw/'jobs.json',jobs);dump(raw/'server_inputs.json',owner.server.inputs);dump(raw/'server_batches.json',owner.last_async_batches)
            measured=record_round(out,args.mode,rid,owner.clients,jobs,partition)
            assert measured['selected_samples']==expected_selected and measured['original_samples']==expected_original
            transmission=dict(seed=runtime.SEED,mode=args.mode,round=rid,**{k:measured[k] for k in ('original_samples','selected_samples','sd_upload_bytes','gradient_download_bytes')},
                actual_sd_ratio=expected_selected/expected_original,sd_reduction_vs_full=1-expected_selected/expected_original,
                model_upload_bytes=model_upload,model_broadcast_bytes=model_upload,server_jobs=expected_jobs,client_steps=expected_jobs)
            append(out/'sd_transmission_per_round.csv',[transmission])
            row=dict(seed=runtime.SEED,mode=args.mode,round=rid,server_test_accuracy=test[0],test_loss=test[1],
                train_server_selected_ce=sum(j['loss']*j['server_samples'] for j in jobs)/expected_selected,
                train_server_selected_accuracy=sum(j['correct'] for j in jobs)/expected_selected*100,
                auxiliary_accuracy=measured['auxiliary_accuracy'],auxiliary_ce=measured['auxiliary_ce'],auxiliary_entropy=measured['auxiliary_entropy'],
                original_samples=expected_original,server_samples=expected_selected,server_steps=expected_jobs,client_steps=expected_jobs,
                actual_training_wall_s=training_s,actual_fedavg_wall_s=fedavg_s,actual_test_wall_s=test_s,
                cumulative_training_fedavg_s=cumulative,raw_actual_elapsed_s=time.perf_counter()-origin,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(owner.device))
            accuracy.append(row);csv_rows(out/'training_accuracy.csv',accuracy)
            round_metrics.append(dict(round=rid,test_accuracy=test[0],training_wall_s_debug_only=training_s,
                elapsed_wall_s=cumulative,actual_evaluation_wall_s=test_s,phase2_tta_not_evaluated=True))
            all_jobs.extend(dict(j,sd_receive_complete_s=j.get('sd_receive_complete_s',j['enqueue_s'])) for j in jobs)
            dump(out/'rounds.json',round_metrics);dump(raw/'metrics.json',row)
            dump(out/'status.json',dict(status='running',mode=args.mode,phase='training',pid=os.getpid(),completed_rounds=rid,target_rounds=args.rounds,latest=row))
            print(json.dumps(dict(event='round_complete',**row)),flush=True)
        status='completed'
    except BaseException:
        status='failed';reason=traceback.format_exc();(out/'exception.log').write_text(reason)
    finally:
        close_async_resources(owner)
        for n in owner.clients:n.pending=None;n._observer_loss=None
        summary=dict(status=status,reason=reason,mode=args.mode,completed_rounds=len(accuracy),target_rounds=args.rounds,
            final=accuracy[-1] if accuracy else None,total_original_samples=sum(r['original_samples'] for r in accuracy),
            total_server_samples=sum(r['server_samples'] for r in accuracy),jobs=len(all_jobs),initial=initial,
            checkpoint_saved=False,simulation_called=False,tta_evaluated=False,raw_elapsed_before_reporting_s=time.perf_counter()-origin)
        dump(out/'summary.json',summary)
        from utils.na_sfl_standard_plots import render_standard_four
        manifest=render_standard_four(out,round_metrics,all_jobs,method_label='Phase2.5 '+args.mode+' | detached Residual Aux')
        manifest.update(run_status=status,phase2_tta_evaluated=False,time_basis='actual training+FedAvg; diagnostics included, Test/output excluded',
            network='OFF: server-visible SD enqueue',auxiliary_placement='Client worker, full detached batch')
        dump(out/'standard_plots/four_plot_manifest.json',manifest)
        if accuracy:
            import pandas as pd
            transmissions=pd.read_csv(out/'sd_transmission_client_round.csv')
            total=transmissions.groupby(['seed','mode','client_id'],as_index=False)[['original_samples','selected_samples','sd_upload_bytes','gradient_download_bytes','server_jobs','client_steps']].sum()
            total['actual_sd_ratio']=total.selected_samples/total.original_samples;total.to_csv(out/'sd_transmission_per_client.csv',index=False)
        summary['raw_elapsed_including_reporting_s']=time.perf_counter()-origin
        dump(out/'summary.json',summary);dump(out/'status.json',summary)
        print(json.dumps(dict(event='finished',status=status,mode=args.mode,completed_rounds=len(accuracy))),flush=True)
    if status!='completed':raise RuntimeError(reason)
    return summary
