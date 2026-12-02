"""HASFL (arXiv 2506.08426) under the SplitFed-v2 / DT-Rand virtual-time model.

python -u hasfl_vt_20261202/train.py --output DIR [--stop-virtual-time 7523.538623849436] [--max-rounds N] [--device cpu|cuda]
Run inside container na-sfl-aaaaa (cwd /workspace/HSFL/src), like v2/DT-Rand/FedOptima.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hasfl_vt_20261202.config import SETTINGS,V2_INPUTS,CUTS,UNITS
from hasfl_vt_20261202.cost import Costs,profile_cuts
from hasfl_vt_20261202.algo import Problem
from hasfl_vt_20261202.learning import Executor
from phase1_difficulty.train import dump,sha
from adaptive_sd.csv_io import append

SOURCE=Path(__file__).resolve().parent
DT_RAND_BUDGET=7523.538623849436


def train(args):
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    from utils.sflv2 import sflv2_fp32
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);inputs=Path(args.inputs);(out/'inputs').mkdir()
    for n in ['system.json','train_partition.json','test_partition.json','initial_model_hashes.json']:shutil.copy2(inputs/n,out/'inputs'/n)
    dump(out/'input_sha256.json',{n:sha(inputs/n) for n in ['system.json','train_partition.json','test_partition.json','initial_model_hashes.json']})
    dump(out/'source_sha256.json',{p.name:sha(p) for p in sorted(SOURCE.glob('*.py'))})
    system=json.loads((inputs/'system.json').read_text());costs=Costs(system,profile_cuts())
    device=torch.device('cuda' if args.device=='cuda' else 'cpu')
    if args.device=='cuda':assert torch.cuda.is_available()
    torch.manual_seed(SETTINGS['seed'])
    cfg=dict(method='HASFL',settings=SETTINGS,cuts=CUTS,units=UNITS,cost=costs.describe(),stop_virtual_time=args.stop_virtual_time,
        tta_threshold=args.tta,max_rounds=args.max_rounds,device=str(device),
        cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),v2_inputs=str(inputs),
        primary_metric='Full-Server accuracy of the forged global model [h_c; h_s] on 10,000 official Test samples')
    dump(out/'config.json',cfg)
    data=load_local_cifar10('/workspace/HSFL/src/datasets');parts=balanced_partitions(data[1],10,3000,.1,42)
    from data.data import partition_metadata
    partition=dict(ids=[p.tolist() for p in parts],metadata=partition_metadata(data[1],parts,'dirichlet',.1,42))
    assert partition==json.loads((inputs/'train_partition.json').read_text())
    N=SETTINGS['clients'];I=SETTINGS['aggregation_interval'];links=system['round_links'];n_links=len(links)
    link_of=lambda visits:links[str(int(visits//SETTINGS['round_visits'])%n_links+1)]
    trace_id=lambda visits:int(visits//SETTINGS['round_visits'])%n_links+1
    rows=[];state=dict(t=0.,visits=0,aggs=0,tta=None,last_eval_t=0.)
    origin=time.perf_counter()
    with sflv2_fp32():
        ex=Executor(data,parts,device,Lc=2)
        from models.model import ClientModel,ServerModel
        from utils.na_sfl_train import model_digest
        base=json.loads((inputs/'initial_model_hashes.json').read_text())['base']
        c2=ClientModel('resnet18_cifar',2);c2.load_state_dict({k:v for k,v in ex.global_state.items() if k in c2.state_dict()})
        s2=ServerModel('resnet18_cifar',2);s2.load_state_dict({k:v for k,v in ex.global_state.items() if k in s2.state_dict()})
        assert model_digest(c2)==base['client'] and model_digest(s2)==base['server'],'initial model differs from v2'

        def decide(tau,local_states=None,current=None):
            est=ex.estimate(tau,local_states);P=Problem(costs,link_of(state['visits']),est,N)
            t0=time.perf_counter();b,mu,info=P.algorithm2(current);wall=time.perf_counter()-t0
            th,parts_=P.theta(b,mu)
            rec=dict(round=tau,virtual_time=state['t'],trace_round=trace_id(state['visits']),estimates=est,b=b.tolist(),cuts=mu.tolist(),
                theta=th,T=parts_,eps=P.eps,B=P.B,kdrift=P.kdrift,Gt=P.Gt.tolist(),bcd_log=info['bcd_log'],multistart=info['multistart'],solver_wall_s=wall)
            with (out/'decisions.jsonl').open('a') as f:f.write(json.dumps(rec,default=lambda o:o.item() if hasattr(o,'item') else o.tolist())+'\n')
            print(json.dumps(dict(event='algorithm2',round=tau,b=b.tolist(),cuts=mu.tolist(),theta=th,eps=P.eps,beta=est['beta'],
                sigma2=est['sigma2'],G2=est['G2'],TS=parts_['TS'],TA=parts_['TA'])),flush=True)
            return b,mu,est,P.eps

        def record(tau,acc,extra):
            if acc is not None and acc>=args.tta and state['tta'] is None:
                state['tta']=dict(virtual_time=state['t'],round=tau,accuracy=acc)
            row=dict(round=tau,method='HASFL',server_only_accuracy=acc,virtual_round_time=state['t']-state['last_eval_t'],
                virtual_cumulative_time=state['t'],cumulative_visits=state['visits'],aggregations=state['aggs'],
                b_per_client=json.dumps([int(v) for v in b]),cut_per_client=json.dumps([int(v) for v in mu]),Lc=int(max(mu)),
                mean_train_ce=ex.metrics['loss_sum']/max(1,ex.metrics['samples']),
                train_accuracy=100*ex.metrics['correct']/max(1,ex.metrics['samples']),
                actual_wall_clock_time=time.perf_counter()-origin,**extra)
            ex.metrics.update(loss_sum=0.,correct=0,samples=0);state['last_eval_t']=state['t']
            append(out/'round_metrics.csv',[row]);rows.append(row);dump(out/'rounds.json',rows)
            dump(out/'status.json',dict(status='running',latest=row,tta=state['tta']))
            print(json.dumps(dict(event='eval',round=tau,acc=acc,t=round(state['t'],3),aggs=state['aggs'],Lc=row['Lc'],
                wall=round(row['actual_wall_clock_time'],1))),flush=True)

        try:
            # Algorithm 1 line 24 at tau = 0: initial (b, mu) from Algorithm 2 on the initial model
            b,mu,est,eps=decide(0)
            if int(max(mu))!=ex.Lc:ex.resplit(int(max(mu)))
            acc0=ex.evaluate(ex.full_state());record(0,acc0,dict(event='initial'))
            tau=0
            while True:
                tau+=1;ln=link_of(state['visits']);tr=trace_id(state['visits'])
                tp=costs.T_parts(mu,b,ln);ex.train_round(tau,b)
                rt=tp['TS'];state['visits']+=int(np.sum(b))
                agg=tau%I==0;extra=dict(event='aggregation' if agg else 'round')
                if agg:
                    local=[{k:v.detach().clone() for k,v in m.state_dict().items()} for m in ex.P]
                    ex.aggregate();state['aggs']+=1
                    b_old,mu_old=b,mu
                    b,mu,est,eps=decide(tau,local,current=(b,mu))       # Alg.1 line 24 (estimates on forged model)
                    del local
                    up=np.max(costs.model_up(np.asarray(mu_old),np.array([l['ul_mbps'] for l in ln])))
                    dn=np.max(costs.model_dn(np.asarray(mu),np.array([l['dl_mbps'] for l in ln])))
                    rt+=up+dn                                           # T_A (Eq.39; upload old cut, download new cut)
                    if int(max(mu))!=ex.Lc:ex.resplit(int(max(mu)))
                else:
                    # Alg.1 line 29: BS only (Prop.1) for the next round with its link rates
                    P=Problem(costs,link_of(state['visits']+0),est,N,eps=eps);b,_=P.solve_bs(b,mu)
                state['t']+=rt
                append(out/'hasfl_rounds.csv',[dict(round=tau,trace_round=tr,virtual_round_time=rt,virtual_cumulative_time=state['t'],
                    T3=tp['T3'],Tserver=tp['Tserver'],T4=tp['T4'],TA=rt-tp['TS'],aggregation=agg,visits=state['visits'],
                    next_b=json.dumps([int(v) for v in b]),next_cuts=json.dumps([int(v) for v in mu]))])
                done=state['t']>=args.stop_virtual_time or (args.max_rounds and tau>=args.max_rounds)
                if agg:record(tau,ex.evaluate(ex.full_state()),extra)
                elif done:record(tau,ex.evaluate(ex.full_state()),dict(event='final_eval_only_forge'))  # forged, not applied
                if done:break
            summ=dict(status='completed',method='HASFL',rounds=tau,virtual_time=state['t'],aggregations=state['aggs'],
                final_accuracy=rows[-1]['server_only_accuracy'],best_accuracy=max(r['server_only_accuracy'] for r in rows),
                tta=state['tta'],tta_threshold=args.tta,stop_virtual_time=args.stop_virtual_time,wall_s=time.perf_counter()-origin)
            dump(out/'summary.json',summ);dump(out/'status.json',summ)
            torch.save(dict(state=ex.full_state(),purpose='inference-only forged global'),out/'final_inference_checkpoint.pt')
        except BaseException:
            import traceback;dump(out/'status.json',dict(status='failed',error=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--stop-virtual-time',type=float,default=DT_RAND_BUDGET);p.add_argument('--max-rounds',type=int,default=0)
    p.add_argument('--tta',type=float,default=65.);p.add_argument('--device',default='cuda');p.add_argument('--inputs',default=str(V2_INPUTS))
    train(p.parse_args())
