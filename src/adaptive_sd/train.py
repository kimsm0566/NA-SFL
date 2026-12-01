"""Existing native SFL loop with round-boundary plans; no optimizer changes."""
from dataclasses import asdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[2];SOURCE=Path(__file__).resolve().parents[1]
from phase25_selective.train import config as base_config,build_owner,dump,sha,csv_rows
from phase25_selective.admission import admit
from phase25_selective import runtime
from adaptive_sd.controller import Controller,Settings
from adaptive_sd.selection import counts

def frozen():
    for name,base in [('source_sha256.json',SOURCE),('input_sha256.json',ROOT)]:
        for rel,h in json.loads((ROOT/name).read_text()).items():assert sha(base/rel)==h,(name,rel)

def attach(owner,settings):
    from adaptive_sd.client import AdaptiveClient,SelectedServer
    owner.clients=[AdaptiveClient(n.client_id,n.model,owner.client_optimizer_config,settings) for n in owner.clients]
    owner.server=SelectedServer(owner.server.model,owner.server_optimizer_config)
    return owner

def train(args):
    admission=admit(Path(args.output).parent/(Path(args.output).name+'_admission.json'))
    import numpy as np
    import torch
    assert torch.cuda.is_available(),'CUDA required; no CPU fallback'
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from data.data import partition_metadata
    from utils.na_sfl_train import model_digest
    from utils.deit_async import run_async_round
    from utils.sflv2 import sflv2_fp32
    from utils.na_sfl_async_resources import close_async_resources
    from phase25_selective.metrics import record_round
    from adaptive_sd.csv_io import append
    from adaptive_sd.telemetry import measure
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    settings=Settings(**(json.loads(Path(args.settings).read_text()) if args.settings else {})).variant(args.variant)
    system=json.loads(Path(args.system_json).read_text()) if args.system_json else None
    if system:
        from adaptive_sd.virtual import validate_system,validate_profile
        system=validate_system(system,10)
        validate_profile(system)
    clock='virtual' if system else 'wall';controller=Controller(10,settings,clock)
    cfg=base_config(out,'mix80',args.rounds,2 if args.smoke else None)
    cfg['adaptive_sd']=dict(settings=asdict(settings),variant=args.variant,clock=clock,system=system)
    dump(out/'config.json',cfg);dump(out/'admission.json',admission)
    dump(out/'time_definition.json',dict(clock=clock,simulated_time_measured=bool(system),network_simulation=bool(system),
        feedback='round-origin to last Client job completion; no FedAvg/broadcast/Test',
        primary_accuracy_time='training+FedAvg+logical model transfers; no Test/report' if system else 'actual training+FedAvg, no Test/report; model transfer unmeasured',
        queue_free='completion minus sum of receipt-to-service waits; diagnostic only',
        wall_virtual_mixed=False,tta_scope='modeled time thresholds only; smoke is not convergence evidence' if system else 'simulated TTA unavailable; actual time diagnostic only'))
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,runtime.SEED)
    partition=dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,runtime.SEED));dump(out/'partition.json',partition)
    owner=attach(build_owner(cfg,out),settings)
    assert all(p.is_cuda for node in [*owner.clients,owner.server] for p in node.model.parameters())
    assert all(p.is_cuda for node in owner.clients for p in node.observer.parameters())
    initial=dict(base=owner.initial_hashes,observers={str(n.client_id):model_digest(n.observer) for n in owner.clients});dump(out/'initial_model_hashes.json',initial)
    accuracy=[];round_metrics=[];all_jobs=[];cumulative=0.;origin=time.perf_counter();status='running';reason=None
    dump(out/'status.json',dict(status='running',phase='initial_test',pid=os.getpid(),variant=args.variant))
    try:
        test=owner._evaluate(data[2],data[3]);dump(out/'initial_evaluation.json',dict(accuracy=test[0],loss=test[1],samples=test[2]))
        for rid in range(1,args.rounds+1):
            frozen();plan=controller.start_round(rid)
            dump(out/f'plan_round{rid:02d}.json',asdict(plan))
            for node in owner.clients:node.set_plan(plan);node.model.train();node.observer.train()
            owner.server.model.train();before=owner.server.version;owner.server.inputs=[]
            started=time.perf_counter()
            if system:
                from adaptive_sd.virtual import run_virtual_round
                with sflv2_fp32():jobs,virtual_round=run_virtual_round(owner,data,parts,rid,plan,settings,system)
            else:
                with sflv2_fp32():jobs=run_async_round(owner,data[0],data[1],parts,rid)
                virtual_round=None
            training_s=time.perf_counter()-started;expected_jobs=20 if args.smoke else 240
            expected_original=2560 if args.smoke else 30000
            expected_selected=sum(counts(128,rate,plan.policy,settings.entropy_fraction)[0]*(2 if args.smoke else 23)+(0 if args.smoke else counts(56,rate,plan.policy,settings.entropy_fraction)[0]) for rate in plan.rates)
            assert len(jobs)==owner.server.version-before==expected_jobs
            assert sum(j['samples'] for j in jobs)==expected_original and sum(j['server_samples'] for j in jobs)==expected_selected
            assert all(j['gradient_mode']=='server' and j['gradient_scale_to_local_mean']==1. and j['activation_bytes']==j['gradient_bytes'] for j in jobs)
            assert all(n.pending is None and n._observer_loss is None and n.observer_steps==rid*(2 if args.smoke else 24) for n in owner.clients)
            for j in jobs:
                assert j['auxiliary_updated'] and j['server_samples']==counts(j['samples'],plan.rates[j['client_id']],plan.policy,settings.entropy_fraction)[0]
                j['planned_ratio']=plan.rates[j['client_id']];j['plan_observed_through_round']=plan.observed_through_round
            aux_before=[(id(n.observer_optimizer),model_digest(n.observer),[float(v['step']) for v in n.observer_optimizer.state.values()]) for n in owner.clients]
            model_upload=sum(sum(t.numel()*t.element_size() for t in n.model.state_dict().values()) for n in owner.clients)
            weights=[sum(j['samples'] for j in jobs if j['client_id']==cid) for cid in range(10)]
            started=time.perf_counter();owner._aggregate(weights,rid);fedavg_s=time.perf_counter()-started
            aux_after=[(id(n.observer_optimizer),model_digest(n.observer),[float(v['step']) for v in n.observer_optimizer.state.values()]) for n in owner.clients]
            assert aux_before==aux_after and all(not n.optimizer.state for n in owner.clients) and owner.server.version==before+expected_jobs
            raw=out/'rounds'/f'{rid:02d}';raw.mkdir(parents=True)
            dump(raw/'jobs.json',jobs);dump(raw/'server_inputs.json',owner.server.inputs)
            dump(raw/'aggregation.json',owner.aggregation_records[-1])
            if virtual_round:dump(raw/'virtual_round.json',virtual_round)
            else:dump(raw/'server_batches.json',owner.last_async_batches)
            measured=record_round(out,args.variant,rid,owner.clients,jobs,partition)
            assert measured['selected_samples']==expected_selected
            observations,client_rows,system_row=measure(out,jobs,plan,settings,clock)
            decisions=controller.finish_round(rid,observations)
            append(out/'controller_rounds.csv',client_rows);append(out/'controller_decisions.csv',decisions)
            if system:
                from adaptive_sd.virtual import aggregation
                aggregate=aggregation(owner,system);primary_training=system_row['round_completion_time'];primary_aggregation=aggregate['total_s']
            else:
                aggregate=dict(fedavg_s=fedavg_s,model_upload_s=None,model_broadcast_s=None,total_s=fedavg_s)
                primary_training=training_s;primary_aggregation=fedavg_s
            system_row.update(fedavg_time=aggregate['fedavg_s'],model_upload_time=aggregate['model_upload_s'],model_broadcast_time=aggregate['model_broadcast_s'])
            append(out/'system_rounds.csv',[system_row]);dump(raw/'system.json',system_row)
            cumulative+=primary_training+primary_aggregation
            started=time.perf_counter();test=owner._evaluate(data[2],data[3]);test_s=time.perf_counter()-started
            transmission=dict(seed=runtime.SEED,mode=args.variant,round=rid,**{k:measured[k] for k in ('original_samples','selected_samples','sd_upload_bytes','gradient_download_bytes')},
                actual_sd_ratio=expected_selected/expected_original,model_upload_bytes=model_upload,model_broadcast_bytes=model_upload,server_jobs=expected_jobs,client_steps=expected_jobs)
            append(out/'sd_transmission_per_round.csv',[transmission])
            row=dict(seed=runtime.SEED,mode=args.variant,round=rid,clock=clock,server_test_accuracy=test[0],test_loss=test[1],
                auxiliary_accuracy=measured['auxiliary_accuracy'],auxiliary_ce=measured['auxiliary_ce'],auxiliary_entropy=measured['auxiliary_entropy'],
                original_samples=expected_original,server_samples=expected_selected,server_steps=expected_jobs,client_steps=expected_jobs,
                actual_training_wall_s=training_s,actual_fedavg_wall_s=fedavg_s,actual_test_wall_s=test_s,
                cumulative_training_fedavg_s=cumulative,cumulative_simulated_training_fedavg_s=cumulative if system else None,
                raw_actual_elapsed_s=time.perf_counter()-origin,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(owner.device))
            accuracy.append(row);csv_rows(out/'training_accuracy.csv',accuracy);dump(raw/'metrics.json',row)
            round_metrics.append(dict(round=rid,test_accuracy=test[0],training_wall_s_debug_only=primary_training,elapsed_wall_s=cumulative,actual_evaluation_wall_s=test_s))
            all_jobs.extend(dict(j,sd_receive_complete_s=j.get('sd_receive_complete_s',j['enqueue_s'])) for j in jobs)
            dump(out/'rounds.json',round_metrics);dump(out/'controller_state.json',dict(completed=controller.completed,decisions=decisions))
            dump(out/'status.json',dict(status='running',variant=args.variant,completed_rounds=rid,target_rounds=args.rounds,latest=row))
            print(json.dumps(dict(event='round_complete',**row)),flush=True)
        status='completed'
    except BaseException:
        status='failed';reason=traceback.format_exc();(out/'exception.log').write_text(reason)
    finally:
        close_async_resources(owner)
        for n in owner.clients:n.pending=None;n._observer_loss=None
        summary=dict(status=status,reason=reason,variant=args.variant,clock=clock,completed_rounds=len(accuracy),target_rounds=args.rounds,
            final=accuracy[-1] if accuracy else None,total_original_samples=sum(r['original_samples'] for r in accuracy),total_server_samples=sum(r['server_samples'] for r in accuracy),
            jobs=len(all_jobs),checkpoint_saved=False,simulation_called=bool(system),smoke=args.smoke,convergence_verified=False)
        dump(out/'summary.json',summary)
        from utils.na_sfl_standard_plots import render_standard_four
        manifest=render_standard_four(out,round_metrics,all_jobs,method_label='Adaptive SD '+args.variant+' | '+clock)
        manifest.update(run_status=status,clock=clock,time_scope='training+FedAvg; actual wall diagnostic' if not system else 'virtual training+FedAvg+model transfers; CUDA wall separate')
        dump(out/'standard_plots/four_plot_manifest.json',manifest)
        dump(out/'summary.json',summary);dump(out/'status.json',summary)
    if status!='completed':raise RuntimeError(reason)
    return summary
