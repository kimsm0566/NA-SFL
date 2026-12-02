"""FedOptima under the SplitFed-v2 / DT-Rand virtual-time model.

python -u fedoptima_vt_20261202/train.py --output DIR --rounds 100 [--smoke]
Run inside container na-sfl-aaaaa (cwd /workspace/HSFL/src), like v2/DT-Rand.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from fedoptima_vt_20261202.config import SETTINGS,V2_INPUTS
from fedoptima_vt_20261202.cost import Costs,profile_auxiliary
from fedoptima_vt_20261202.events import Simulator
from fedoptima_vt_20261202.learning import Executor
from fedoptima_vt_20261202.modules import initial_auxiliary
from nasfl_v2_20261128.evaluation import evaluate
from phase1_difficulty.train import dump,config,build_owner,sha
from adaptive_sd.csv_io import append
from utils.sflv2 import sflv2_fp32
from utils.na_sfl_train import model_digest

SOURCE=Path(__file__).resolve().parent


def train(args):
    os.environ.setdefault('HSFL_AUX_ARCH','MLP128')
    from phase25_selective import runtime
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from data.data import partition_metadata
    from utils.na_sfl_async_resources import close_async_resources
    runtime.configure(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    inputs=Path(args.inputs)
    (out/'inputs').mkdir()
    for name in ['system.json','train_partition.json','test_partition.json','initial_model_hashes.json']:shutil.copy2(inputs/name,out/'inputs'/name)
    dump(out/'input_sha256.json',{n:sha(inputs/n) for n in ['system.json','train_partition.json','test_partition.json','initial_model_hashes.json']})
    dump(out/'source_sha256.json',{p.name:sha(p) for p in sorted(SOURCE.glob('*.py'))})
    cfg=config(out,args.rounds,None)
    system=json.loads((inputs/'system.json').read_text())
    aux=profile_auxiliary();costs=Costs(system,aux)
    cfg['fedoptima_vt']=dict(SETTINGS,auxiliary_profile=aux,cost_summary=costs.describe(),
        primary_metric='Full-Server (global Client from FedAsync + current Server, 10,000 official Test)',
        v2_inputs=str(inputs),smoke=args.smoke)
    dump(out/'config.json',cfg)
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,42)
    expected=json.loads((inputs/'train_partition.json').read_text())
    partition=dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,42))
    assert partition==expected;dump(out/'partition.json',partition)
    test_partition=json.loads((inputs/'test_partition.json').read_text())
    owner=build_owner(cfg,out)
    assert owner.initial_hashes==json.loads((inputs/'initial_model_hashes.json').read_text())['base'],owner.initial_hashes
    assert all(model_digest(n.model)==owner.initial_hashes['client'] for n in owner.clients)
    optimizer_config=dict(optimizer=SETTINGS['optimizer'],lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay'])
    executor=Executor(owner,data,parts,SETTINGS['sizes'],optimizer_config)
    dump(out/'initial_model_hashes.json',dict(base=owner.initial_hashes,auxiliary=model_digest(initial_auxiliary(42))))
    sim=Simulator(costs,executor,n_clients=10,sizes=SETTINGS['sizes'],batch_size=SETTINGS['batch_size'],
        aggregation_frequency=SETTINGS['aggregation_frequency'],act_buffer=SETTINGS['act_buffer'],rounds=args.rounds,
        round_visits=SETTINGS['round_visits'],propagation_s=system['propagation_s'],fedasync=SETTINGS['fedasync'],
        max_round_link=len(system['round_links']),stop_time=args.stop_virtual_time)
    sim.trace=None
    origin=time.perf_counter();last=[origin];rows=[];stop_state=dict(last_acc=None,evals={})
    if args.resume:
        ck=torch.load(args.resume,map_location=owner.device,weights_only=False);executor.load_state(ck['executor'])
        for k,v in ck['simulator'].items():
            if k not in ('rounds','stop_time'):setattr(sim,k,v)
        rows=ck['rows'];stop_state=ck['stop_state'];origin-=ck['wall_s']
        # new output dir: copy the CSV logs of the interrupted run up to the checkpoint round
        for name in ('round_metrics.csv','client_metrics.csv','test_client_accuracy.csv','test_class_accuracy.csv'):
            src=Path(args.resume).resolve().parent.parent/name
            if src.exists():
                with src.open(newline='') as fh:old=[r for r in csv.DictReader(fh) if int(r['round'])<=sim.completed]
                append(out/name,old)
        del ck

    def checkpoint(sim):
        if not args.checkpoint_every or sim.completed%args.checkpoint_every:return
        d=out/'checkpoints';d.mkdir(exist_ok=True);tmp=d/'tmp.part'
        torch.save(dict(round=sim.completed,virtual_time=sim.t,simulator=sim.state(),executor=executor.state(),rows=rows,
            stop_state=stop_state,wall_s=time.perf_counter()-origin),tmp)
        tmp.replace(d/f'round{sim.completed:05d}.pt')
        for old in sorted(d.glob('round*.pt'))[:-2]:old.unlink()   # keep the latest two
        last[0]=time.perf_counter()

    def on_round(rid,t,st):
        wall=time.perf_counter();training_wall=wall-last[0]
        dense=args.dense_eval_above is not None and bool(stop_state['evals']) and max(stop_state['evals'].values())>=args.dense_eval_above
        wall_hit=(args.max_wall_s is not None and (wall-origin)>=args.max_wall_s) or (args.wall_deadline_unix is not None and time.time()>=args.wall_deadline_unix)
        evaluated=rid<=args.eval_all_until or rid%args.eval_every==0 or st['final'] or dense or wall_hit
        evaluation=dict(server_only_accuracy=None,local_only_accuracy=None,early_exit_accuracy=None,early_exit_offload_ratio=None)
        if evaluated:
            gm=executor.global_model()
            shim=SimpleNamespace(clients=[SimpleNamespace(model=gm)]*10,server=SimpleNamespace(model=executor.server),
                device=owner.device,_seed=owner._seed)
            evaluation,client_eval,class_eval=evaluate(shim,data,test_partition,True,out,rid)
            del gm
            append(out/'test_client_accuracy.csv',client_eval);append(out/'test_class_accuracy.csv',class_eval)
            stop_state['last_acc']=evaluation['server_only_accuracy']
            if args.stop_accuracy is not None and evaluation['server_only_accuracy']>=args.stop_accuracy:
                executor.stop_requested=True
                stop_state.update(reason=f'server_only_accuracy>={args.stop_accuracy}',round=rid,virtual_time=t,accuracy=evaluation['server_only_accuracy'])
            stop_state['evals'][rid]=evaluation['server_only_accuracy']
            window=[stop_state['evals'].get(r) for r in range(rid-4,rid+1)]
            if args.stop_ma5 is not None and 'reason' not in stop_state and all(v is not None for v in window) and sum(window)/5>=args.stop_ma5:
                executor.stop_requested=True
                stop_state.update(reason=f'MA5(consecutive per-round evals)>={args.stop_ma5}',round=rid,virtual_time=t,accuracy=evaluation['server_only_accuracy'],ma5=sum(window)/5)
        if wall_hit and 'reason' not in stop_state:
            executor.stop_requested=True
            stop_state.update(reason=(f'wall-clock deadline unix {args.wall_deadline_unix} reached' if args.wall_deadline_unix is not None and time.time()>=args.wall_deadline_unix else f'wall_clock>={args.max_wall_s}s'),round=rid,virtual_time=t,
                accuracy=evaluation['server_only_accuracy'],wall_clock_s=wall-origin)
        sm=st['server_metrics'];rt=st['virtual_round_time']
        cm=executor.client_metrics
        client_rows=[]
        for c in range(10):
            n_agg=st['aggregations_client'][c]
            client_rows.append(dict(round=rid,client_id=c,network_group='slow' if c<3 else 'medium' if c<7 else 'fast',
                uplink_bandwidth=system['round_links'][str((rid-1)%len(system['round_links'])+1)][c]['ul_mbps'],
                visits=st['visits'][c],iterations=st['iterations'][c],epochs_completed=st['epochs_done'][c],
                sd_uploaded_samples=st['sd_uploaded'][c],sd_dropped_samples=st['sd_dropped'][c],sd_consumed_samples=st['sd_consumed'][c],
                aggregations=n_agg,mean_fedasync_alpha=st['alpha_sum'][c]/n_agg if n_agg else None,
                mean_staleness_difference=st['difference_sum'][c]/n_agg if n_agg else None,
                aggregation_wait_s=st['agg_wait_s'][c],idle_fraction=st['agg_wait_s'][c]/rt if rt else None,
                ul_busy_s=st['ul_busy_s'][c],dl_busy_s=st['dl_busy_s'][c],ul_queue_wait_s=st['ul_queue_wait_s'][c],
                ul_bytes=st['ul_bytes'][c],dl_bytes=st['dl_bytes'][c],credits_sent=st['credits_sent'][c],
                credits_ignored_inflight=st['credits_ignored'][c],credits_redundant=st['credits_redundant'][c],
                aux_ce=cm[c]['loss_sum']/cm[c]['samples'] if cm[c]['samples'] else None,
                aux_train_accuracy=100*cm[c]['correct']/cm[c]['samples'] if cm[c]['samples'] else None))
        append(out/'client_metrics.csv',client_rows)
        for m in cm:m.update(loss_sum=0.,correct=0,samples=0)
        row=dict(round=rid,method='FedOptima',**evaluation,virtual_round_time=rt,virtual_cumulative_time=t,
            cumulative_visits=st['cumulative_visits'],round_visits=sum(st['visits']),
            server_steps=st['server_steps'],server_samples=st['server_samples'],
            sd_consumed_per_client=json.dumps(st['sd_consumed']),sd_uploaded_per_client=json.dumps(st['sd_uploaded']),
            sd_dropped_per_client=json.dumps(st['sd_dropped']),visits_per_client=json.dumps(st['visits']),
            aggregations=st['aggregations'],aggregations_per_client=json.dumps(st['aggregations_client']),
            global_version=st['global_version'],
            mean_fedasync_alpha=sum(st['alpha_sum'])/max(1,st['aggregations']),
            mean_server_ce=float(np.mean([m['loss'] for m in sm])) if sm else None,
            server_train_accuracy=100*sum(m['correct'] for m in sm)/max(1,st['server_samples']) if sm else None,
            mean_auxiliary_ce=float(np.mean([r['aux_ce'] for r in client_rows if r['aux_ce'] is not None])),
            server_compute_time=st['server_busy_s'],server_aggregation_time=st['aggregation_busy_s'],
            server_utilization=(st['server_busy_s']+st['aggregation_busy_s'])/rt if rt else None,
            server_step_utilization=st['server_busy_s']/rt if rt else None,
            client_wait_per_client=json.dumps([round(x,6) for x in st['agg_wait_s']]),
            mean_idle_time=float(np.mean(st['agg_wait_s'])),
            sd_upload_bytes=sum(st['sd_ul_bytes']),model_upload_bytes=sum(st['model_ul_bytes']),
            total_ul_bytes=sum(st['ul_bytes']),total_dl_bytes=sum(st['dl_bytes']),
            credits_sent=sum(st['credits_sent']),credits_ignored_inflight=sum(st['credits_ignored']),
            actual_wall_clock_time=wall-origin,actual_training_wall_s=training_wall)
        evaluation_wall=time.perf_counter()-wall;row['actual_evaluation_wall_s']=evaluation_wall
        append(out/'round_metrics.csv',[row]);rows.append(row)
        if evaluated:dump(out/'rounds.json',rows)
        dump(out/'status.json',dict(status='running',completed_rounds=rid,target_rounds=args.rounds,latest=row))
        print(json.dumps(dict(event='round_complete',round=rid,acc=evaluation['server_only_accuracy'],t=t,rt=rt,
            steps=st['server_steps'],aggs=st['aggregations'],wall=round(wall-origin,1))),flush=True)
        last[0]=time.perf_counter()

    executor.round_end_hook=on_round;executor.after_round_hook=checkpoint
    try:
        with sflv2_fp32():history=sim.run(resume=bool(args.resume))
        assert len(history)==args.rounds or getattr(executor,'stop_requested',False) or (args.stop_virtual_time and history[-1]['virtual_cumulative_time']>=args.stop_virtual_time)
        dump(out/'simulation_history.json',history)
        dump(out/'aggregation_log.json',executor.aggregation_log)
        torch.save(dict(rounds=args.rounds,global_client=executor.global_client,global_aux=executor.global_aux,
            server={k:v.detach().cpu() for k,v in executor.server.state_dict().items()},
            purpose='Inference-only'),out/'final_inference_checkpoint.pt')
        if 'reason' not in stop_state:
            h=history[-1];budget=args.stop_virtual_time is not None and h['virtual_cumulative_time']>=args.stop_virtual_time
            stop_state.update(reason=f'virtual_time>={args.stop_virtual_time}' if budget else f'rounds={args.rounds}',
                round=h['round'],virtual_time=h['virtual_cumulative_time'],accuracy=rows[-1]['server_only_accuracy'])
        stop={k:v for k,v in stop_state.items() if k not in ('last_acc','evals')}
        dump(out/'summary.json',dict(status='completed',method='FedOptima',rounds=len(history),stop=stop,final=rows[-1]))
        dump(out/'rounds.json',rows)
        dump(out/'status.json',dict(status='completed',completed_rounds=len(history),target_rounds=args.rounds,stop=stop))
    except BaseException as e:
        import traceback
        dump(out/'status.json',dict(status='failed',error=traceback.format_exc()));raise
    finally:
        close_async_resources(owner)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--rounds',type=int,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--checkpoint-every',type=int,default=0);p.add_argument('--resume',default=None)
    p.add_argument('--eval-every',type=int,default=1);p.add_argument('--eval-all-until',type=int,default=0)
    p.add_argument('--stop-virtual-time',type=float,default=None)
    p.add_argument('--stop-accuracy',type=float,default=None);p.add_argument('--stop-ma5',type=float,default=None);p.add_argument('--max-wall-s',type=float,default=None);p.add_argument('--wall-deadline-unix',type=float,default=None);p.add_argument('--dense-eval-above',type=float,default=None);p.add_argument('--inputs',default=str(V2_INPUTS));a=p.parse_args()
    train(a)
