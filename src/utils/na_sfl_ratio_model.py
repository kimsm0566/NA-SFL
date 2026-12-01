"""R1-calibrated timing model and finite-grid SD count optimization."""
import itertools
import json
import math
import statistics
import time
import random
from dataclasses import asdict
import numpy as np
from simulation.engine import JobSpec,simulate_round
from utils.na_sfl_ratio_policy import ceil_count


def fit_link(byte_counts,send_durations,receipt_durations):
    x=np.asarray(byte_counts,dtype=float)/1e6; y=np.asarray(send_durations,dtype=float)
    if len(x)<2 or len(y)!=len(x) or any(v<=0 for v in y) or not np.isfinite(y).all():
        raise ValueError('invalid active transfer observations')
    # Two-parameter NNLS, including each boundary. Model sender occupancy;
    # post-send receipt latency releases sender rather than delaying next UL.
    candidates=[]
    fit=np.linalg.lstsq(np.stack([x,np.ones(len(x))],axis=1),y,rcond=None)[0]
    if min(fit)>=0: candidates.append(fit)
    candidates.extend([np.array([float(x@y/(x@x)),0.]),np.array([0.,float(y.mean())])])
    slope,intercept=min(candidates,key=lambda v:float(np.square(x*v[0]+v[1]-y).sum()))
    degenerate=slope<=1e-12 or np.ptp(x)<1e-6
    if degenerate:
        # A single size cannot identify intercept and rate: conservative
        # observed goodput with no separately-added intercept, never infinity.
        slope=float(y.sum()/x.sum()); intercept=0.
    tails=np.maximum(0.,np.asarray(receipt_durations)-y)
    return {'seconds_per_byte':float(slope/1e6),'fixed_s':float(intercept),
            'tail_s':float(np.median(tails)),'effective_mbps':float(8/slope),
            'observed_frame_mbps':float(8*x.sum()/sum(receipt_durations)),
            'fit_rmse_s':float(np.sqrt(np.square(x*slope+intercept-y).mean())),
            'support_wire_bytes':[int(min(byte_counts)),int(max(byte_counts))],
            'sample_count':len(x),'degenerate':bool(degenerate),
            'definition':'send_start-to-send_return occupancy; receipt tail separate; no extra RTT'}


def wire_sizes(row,selected,shape,slow,seed):
    """Exact checked-frame size from tensor descriptors, without tensor payloads.

    SHA256 descriptor has fixed64 length; content has no effect on header size.
    """
    b=row['samples']; c=len(row['proto_class_ids']); cid=row['client_id']
    bid=row.get('local_batch_index',row.get('batch_index',0)); r=row['round']; run=row['run_id']
    meta=dict(kind='HYBRID_JOB' if slow else 'SD_JOB',run_id=run,round=r,client_id=cid,
              batch_id=bid,job_id=f'{run}:{r}:{cid}:{bid}',actual_batch_size=b,feature_shape=list(shape))
    if slow: meta.update(sample_ratio=selected/b,sample_seed=seed)
    def frame(parts,kind):
        descriptors=[]; total=0
        for name,dtype,dimensions in parts:
            nbytes=math.prod(dimensions)*{'float32':4,'int64':8,'int32':4}[dtype]
            descriptors.append(dict(name=name,dtype=dtype,shape=dimensions,nbytes=nbytes,sha256='0'*64)); total+=nbytes
        body=dict(version=1,metadata={**meta,'kind':kind},tensors=descriptors,payload_bytes=total)
        return 8+len(json.dumps(body,allow_nan=False,ensure_ascii=True,separators=(',',':')).encode())+total
    if slow:
        ul=[('prototypes','float32',[c,*shape]),('classes','int64',[c]),('counts','int64',[c]),
            ('selected_sd','float32',[selected,*shape]),('selected_labels','int64',[selected]),('selected_indices','int32',[selected])]
        dl=[('grad_selected_sd','float32',[selected,*shape]),('grad_prototypes','float32',[c,*shape]),
            ('selected_indices','int32',[selected]),('classes','int64',[c])]
    else:
        ul=[('sd','float32',[b,*shape]),('labels','int64',[b])]; dl=[('gradient','float32',[b,*shape])]
    return frame(ul,meta['kind']),frame(dl,'HYBRID_GRADIENT' if slow else 'SD_GRADIENT')


def search_ratios(client_ids,slow_ids,candidates,batches,predict,tolerance,max_evaluations=5000,beam_width=20):
    started=time.perf_counter(); base={cid:(min(candidates) if cid in slow_ids else 1.) for cid in client_ids}
    reference=predict(base); fast=[cid for cid in client_ids if cid not in slow_ids]
    if not fast or not slow_ids: raise ValueError('optimization requires nonempty Fast and Slow sets')
    tref=max(reference['completion'][cid] for cid in fast); budget=tref*(1+tolerance)
    rows=[]; best=None
    def evaluate(vector):
        nonlocal best
        q={**base,**dict(zip(slow_ids,vector))}; pred=predict(q)
        objective=sum(ceil_count(b,q[cid]) for cid in slow_ids for b in batches[cid])
        feasible=max(pred['completion'].values())<=budget+1e-9
        row={'q':q,'objective':objective,'feasible':feasible,'round_time':pred['round_time'],
             'max_wait':pred['max_wait'],'completion':pred['completion']}
        rows.append(row)
        key=(-objective,pred['round_time'],pred['max_wait'],tuple(vector))
        if feasible and (best is None or key<best[0]): best=(key,row)
        return row
    exhaustive=len(candidates)**len(slow_ids)<=max_evaluations
    if exhaustive:
        for vector in itertools.product(candidates,repeat=len(slow_ids)): evaluate(vector)
    else:
        # Bounded beam explores infeasible states too; no monotonicity pruning.
        beam=[tuple([0]*len(slow_ids))]; seen=set()
        while beam and len(rows)<max_evaluations:
            expanded=[]
            for indices in beam:
                if indices in seen: continue
                seen.add(indices); row=evaluate(tuple(candidates[i] for i in indices))
                expanded.append((indices,row))
                if len(rows)>=max_evaluations: break
            neighbors={tuple(v+int(k==j) for k,v in enumerate(idx)) for idx,_ in expanded
                       for j in range(len(slow_ids)) if idx[j]+1<len(candidates)}-seen
            # Deterministic breadth/round-robin beam; evaluates joint coupled q.
            beam=sorted(neighbors,key=lambda idx:(-sum(idx),idx))[:beam_width]
    selected=best[1] if best else next((r for r in rows if r['q']==base),None)
    if selected is None:
        selected={'q':base,'objective':sum(ceil_count(b,base[cid]) for cid in slow_ids for b in batches[cid]),**reference}
    return {**selected,'status':'feasible' if best else ('infeasible_on_grid' if exhaustive else 'no_feasible_candidate_found'),
            'constraint_satisfied':bool(best),'search':'exhaustive_grid' if exhaustive else 'bounded_beam',
            'optimality':'configured_grid_only' if exhaustive else 'heuristic_no_global_guarantee',
            'T_ref':tref,'time_budget_s':budget,'baseline':reference,'evaluations':len(rows),
            'solver_wall_s':time.perf_counter()-started,'candidates':rows}


def calibrate_round(jobs,shape,slow_ids,server_lookup):
    clients={}; templates=[]
    for cid in sorted({j['client_id'] for j in jobs}):
        own=sorted([j for j in jobs if j['client_id']==cid],key=lambda j:j['local_batch_index'])
        links={}
        for prefix in ('sd','gradient'):
            links[prefix]=fit_link([j[prefix+'_wire_bytes'] for j in own],
                [max(1e-8,j[prefix+'_send_return_s']-j[prefix+'_send_start_s']) for j in own],
                [max(1e-8,j[prefix+'_receive_complete_s']-j[prefix+'_send_start_s']) for j in own])
        clients[cid]={'links':links,'actual_completion_s':max(j['client_compute_done_s'] for j in own)}
        for job in own:
            # Forward includes host staging/preparation; backward includes pacing
            # and Adam on the step-owning job. No virtual FLOPS cost is added.
            templates.append({'row':job,'forward_s':max(0.,job.get('sd_host_stage_end_s',job['activation_ready_s'])-job['client_forward_start_s']),
                'backward_s':job['client_backward_update_s'],'optimizer_s':0.,
                'server_s':job['server_end_s']-job['server_start_s']})
    return {'clients':clients,'templates':templates,'shape':list(shape),'slow_ids':list(slow_ids),
            'server_lookup':server_lookup,'scope':'R1 measured wall; server-copy active-R2 calibration; no TFLOPS replay'}


def predict_round(calibration,q,round_id=2,scenario=None):
    specs=[]
    for t in calibration['templates']:
        row={**t['row'],'round':round_id}; cid=row['client_id']; b=row['samples']; slow=cid in calibration['slow_ids']
        m=ceil_count(b,q[cid]); c=len(row['proto_class_ids']); ul,dl=wire_sizes(row,m,calibration['shape'],slow,row.get('sample_seed',42))
        links=calibration['clients'][cid]['links']; up=links['sd']; down=links['gradient']
        ul_factor=dl_factor=1.
        if scenario is not None:
            if 'rate_multipliers' in scenario:
                # Planning scenarios centered on the R1 fitted model: apply
                # relative change once, rather than degrading by goodput twice.
                ul_factor=1./scenario['rate_multipliers'][cid]['uplink']
                dl_factor=1./scenario['rate_multipliers'][cid]['downlink']
            else:
                reference=calibration['r1_rates'][cid]
                target=scenario['rates'][cid]
                ul_factor=reference['uplink_mbps']/target['uplink_mbps']
                dl_factor=reference['downlink_mbps']/target['downlink_mbps']
        service=t['server_s']
        if slow:
            points=calibration['server_lookup'][str(c)]
            measured=float(np.interp(m,[p['selected'] for p in points],[p['service_s'] for p in points]))
            full=float(np.interp(b,[p['selected'] for p in points],[p['service_s'] for p in points]))
            # Shape dependence from isolated copy, actual full-SD R1 service
            # anchors concurrent GPU/host cost. No second FLOPS pacing term.
            service=t['server_s']*measured/full
        specs.append(JobSpec(cid,row['local_batch_index'],b,c,'slow' if slow else 'fast',
            t['forward_s'],t['backward_s'],0.,service,ul,dl,8/(up['seconds_per_byte']*1e6*ul_factor),
            8/(down['seconds_per_byte']*1e6*dl_factor),0.,up['fixed_s'],down['fixed_s'],up['tail_s'],down['tail_s']))
    result=simulate_round(specs,'v6',round_id)
    return {'completion':{r['client_id']:r['completion_time'] for r in result['clients']},
            'round_time':result['metrics']['round_train_time'],
            'max_wait':max((j['server_queue_wait'] for j in result['jobs']),default=0.),
            'mean_wait':result['metrics']['mean_queue_wait_per_job'],
            'metrics':result['metrics'],'clients':result['clients']}


def network_scenarios(config,random_count=2,measured=None):
    """Finite exogenous Ω, shared by baseline/candidates, no future trace access."""
    network=config['network'];variation=network['round_rate_variation'];slow=set(config['slow_client_ids'])
    rng=random.Random(network['rate_seed']);scenarios=[]
    patterns=[('nominal',0,0),('ul_low',-1,0),('ul_high',1,0),('dl_low',0,-1),('dl_high',0,1),
              ('all_low',-1,-1),('all_high',1,1),('fast_high_slow_low',2,2),('fast_low_slow_high',-2,-2)]
    for name,ul,dl in patterns:
        rates={}
        for cid in range(config['n_clients']):
            a=(-1 if cid in slow else 1)*(1 if ul>0 else -1) if abs(ul)==2 else ul
            b=(-1 if cid in slow else 1)*(1 if dl>0 else -1) if abs(dl)==2 else dl
            rates[cid]={'uplink_mbps':network['slow_uplink_mbps' if cid in slow else 'fast_uplink_mbps']*(1+variation*a),
                        'downlink_mbps':network['slow_downlink_mbps' if cid in slow else 'fast_downlink_mbps']*(1+variation*b)}
        scenarios.append({'name':name,'rates':rates})
    for index in range(random_count):
        rates={cid:{'uplink_mbps':network['slow_uplink_mbps' if cid in slow else 'fast_uplink_mbps']*(1+rng.uniform(-variation,variation)),
                    'downlink_mbps':network['slow_downlink_mbps' if cid in slow else 'fast_downlink_mbps']*(1+rng.uniform(-variation,variation))}
               for cid in range(config['n_clients'])}
        scenarios.append({'name':f'independent_seeded_{index}','rates':rates})
    if measured is not None:
        for scenario in scenarios:
            multipliers={}
            for cid,rates in scenario['rates'].items():
                ul_base=network['slow_uplink_mbps' if cid in slow else 'fast_uplink_mbps']
                dl_base=network['slow_downlink_mbps' if cid in slow else 'fast_downlink_mbps']
                up=rates['uplink_mbps']/ul_base;down=rates['downlink_mbps']/dl_base
                multipliers[cid]={'uplink':up,'downlink':down}
                scenario['rates'][cid]={'uplink_mbps':measured[cid]['ul_mbps']*up,'downlink_mbps':measured[cid]['dl_mbps']*down}
            scenario['rate_multipliers']=multipliers
            scenario['center']='R1_measured_frame_goodput; relative fitted-slope scaling'
    return scenarios


def validate_prediction(prediction,client_ids):
    def finite(value,positive=False):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and (value>0 if positive else value>=0)
    if (not isinstance(prediction,dict) or not finite(prediction.get('round_time'),True)
            or not isinstance(prediction.get('completion'),dict) or set(prediction['completion'])!=set(client_ids)
            or any(not finite(v) for v in prediction['completion'].values())
            or not finite(prediction.get('max_wait')) or not finite(prediction.get('mean_wait',0.))):
        raise ValueError('nonfinite/invalid round prediction')
    if abs(max(prediction['completion'].values())-prediction['round_time'])>max(1e-6,prediction['round_time']*1e-9):
        raise ValueError('round time differs from maximum Client completion')
    return prediction


def search_round_budget(client_ids,slow_ids,candidates,batches,predict,scenarios,tolerance,max_evaluations=5000,beam_width=20):
    """Max integer SD count, with paired per-scenario FULL ROUND constraints."""
    started=time.perf_counter();base={cid:(min(candidates) if cid in slow_ids else 1.) for cid in client_ids}
    fast=[cid for cid in client_ids if cid not in slow_ids]
    if not fast or not slow_ids or not scenarios:raise ValueError('Fast/Slow and Ω must be nonempty')
    references=[validate_prediction(predict(base,s),client_ids) for s in scenarios]
    baselines=[{'scenario':s['name'],'round_time':p['round_time'],'time_budget_s':(1+tolerance)*p['round_time']}
               for s,p in zip(scenarios,references)]
    rows=[];best=None
    def evaluate(vector):
        nonlocal best
        q={**base,**dict(zip(slow_ids,vector))};predictions=[validate_prediction(predict(q,s),client_ids) for s in scenarios]
        details=[{'scenario':s['name'],'round_time':p['round_time'],'baseline_round_time':ref['round_time'],
                  'time_budget_s':ref['time_budget_s'],'feasible':p['round_time']<=ref['time_budget_s']+1e-9,
                  'completion':p['completion'],'balance_gap_s':abs(max(p['completion'][cid] for cid in slow_ids)-max(p['completion'][cid] for cid in fast)),
                  'max_wait':p['max_wait'],'mean_wait':p.get('mean_wait',p['max_wait']),
                  'relative_time_increase':p['round_time']/ref['round_time']-1.} for s,p,ref in zip(scenarios,predictions,baselines)]
        objective=sum(ceil_count(b,q[cid]) for cid in slow_ids for b in batches[cid])
        feasible=all(d['feasible'] for d in details);gap=max(d['balance_gap_s'] for d in details)
        worst=max(d['round_time'] for d in details);wait=max(d['mean_wait'] for d in details)
        row={'q':q,'objective':objective,'feasible':feasible,'round_time':predictions[0]['round_time'],
             'completion':predictions[0]['completion'],'max_wait':max(d['max_wait'] for d in details),'mean_wait':wait,'balance_gap_s':gap,
             'worst_scenario_round_time':worst,'scenario_constraints':details}
        rows.append(row);key=(-objective,gap,worst,wait,tuple(vector))
        if feasible and (best is None or key<best[0]):best=(key,row)
        return row
    exhaustive=len(candidates)**len(slow_ids)<=max_evaluations
    if exhaustive:
        for vector in itertools.product(candidates,repeat=len(slow_ids)):evaluate(vector)
    else:
        beam=[tuple(0 for _ in slow_ids)];seen=set()
        while beam and len(rows)<max_evaluations:
            expanded=[]
            for indices in beam:
                if indices in seen:continue
                seen.add(indices);evaluate(tuple(candidates[i] for i in indices));expanded.append(indices)
                if len(rows)>=max_evaluations:break
            neighbors={tuple(v+int(k==j) for k,v in enumerate(idx)) for idx in expanded for j in range(len(slow_ids)) if idx[j]+1<len(candidates)}-seen
            beam=sorted(neighbors,key=lambda idx:(-sum(idx),idx))[:beam_width]
    if best is None:raise RuntimeError('baseline must be feasible under paired deterministic round constraints')
    return {**best[1],'status':'feasible','constraint_satisfied':True,'reference_policy':'same_scenario_full_round_q_min',
            'search':'exhaustive_grid' if exhaustive else 'bounded_beam','optimality':'configured_grid_only' if exhaustive else 'heuristic_no_global_guarantee',
            'T_base':baselines[0]['round_time'],'time_budget_s':baselines[0]['time_budget_s'],
            'baseline':references[0],'scenario_baselines':baselines,'scenarios':scenarios,
            'evaluations':len(rows),'simulation_evaluations':len(rows)*len(scenarios)+len(scenarios),
            'solver_wall_s':time.perf_counter()-started,'candidates':rows,
            'tie_break':['worst_absolute_fast_slow_gap','worst_round_time','worst_mean_queue_wait','q_vector']}


def control_plan(client_ids,slow_ids,batches,predict,scenarios,tolerance,q_min=.1):
    plan=search_round_budget(client_ids,slow_ids,[q_min],batches,predict,scenarios,tolerance)
    return {**plan,'status':'calibration_control','search':'fixed_baseline_control','optimality':'not_optimized'}
