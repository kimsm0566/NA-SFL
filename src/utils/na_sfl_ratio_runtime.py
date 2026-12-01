"""Opt-in measured-ratio policy; original v6 graph, wire protocol and loss stay native."""
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from utils.na_sfl_ratio_policy import ceil_count,StratifiedSampler,uniform_indices


DEFAULTS={'enabled':False,'q_min':.1,'ratio_candidates':[round(i/100,2) for i in range(10,101,5)],
          'tolerance_fraction':.03,'max_evaluations':5000,'beam_width':20,'reuse_plan_path':None,
          'scenario_mode':'finite_robust','scenario_random_count':2,'strategy':'optimize'}


class CalibrationIntegrityError(RuntimeError):
    """A live model/RNG or imported plan contract changed: never continue."""


@contextmanager
def checked_state(fingerprint):
    before=fingerprint()
    try:yield
    finally:
        if fingerprint()!=before:raise CalibrationIntegrityError('server-copy calibration altered live state or RNG')


def fallback_plan(config,error):
    sizes=[config['batch_size']]*(config['samples_per_client']//config['batch_size'])
    if config['samples_per_client']%config['batch_size']:sizes.append(config['samples_per_client']%config['batch_size'])
    q={cid:(config['sd_ratio_optimization']['q_min'] if cid in config['slow_client_ids'] else 1.) for cid in range(config['n_clients'])}
    return {'q':q,'status':'fallback','constraint_satisfied':None,'fallback_reason':type(error).__name__+': '+str(error),
            'objective':sum(ceil_count(b,q[cid]) for cid in config['slow_client_ids'] for b in sizes)*config['local_epochs'],
            'time_budget_s':None,'reference_policy':'same_scenario_full_round_q_min','evaluations':0,'solver_wall_s':0.,
            'scenario_constraints':[],'scenario_baselines':[],'scenarios':[],'candidates':[],'search':'fallback_not_optimized'}


def validate_options(config):
    raw=config.get('sd_ratio_optimization',{})
    sampling=config.get('class_aware_sampling',{})
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS) or not isinstance(sampling,dict) or set(sampling)-{'enabled','loss_normalization'}:
        raise ValueError('unknown ratio/sampling options')
    opts={**DEFAULTS,**raw}; aware={'enabled':False,**sampling}
    aware.setdefault('loss_normalization','class_weighted' if aware['enabled'] else 'mean')
    if aware['loss_normalization'] not in ('mean','class_weighted') or (not aware['enabled'] and aware['loss_normalization']!='mean'):
        raise ValueError('invalid sampling loss_normalization')
    if opts['strategy'] not in ('optimize','calibration_control'):raise ValueError('invalid ratio strategy')
    if type(opts['enabled']) is not bool or type(aware['enabled']) is not bool:
        raise ValueError('ratio/sampling enabled must be boolean')
    for key in ('q_min','tolerance_fraction'):
        value=opts[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or value>1:
            raise ValueError('invalid '+key)
    if opts['q_min']<=0: raise ValueError('q_min must be positive')
    grid=opts['ratio_candidates']
    if not isinstance(grid,list) or not grid or any(isinstance(q,bool) or not isinstance(q,(int,float)) or not math.isfinite(q) or not opts['q_min']<=q<=1 for q in grid) or sorted(set(grid))!=grid or grid[0]!=opts['q_min']:
        raise ValueError('ratio grid must be strictly sorted and start at q_min')
    for key in ('max_evaluations','beam_width'):
        if type(opts[key]) is not int or opts[key]<1: raise ValueError('invalid '+key)
    if opts['scenario_mode'] not in ('finite_robust','nominal_only') or type(opts['scenario_random_count']) is not int or opts['scenario_random_count']<0:
        raise ValueError('invalid scenario options')
    if opts['reuse_plan_path'] is not None and (not isinstance(opts['reuse_plan_path'],str) or not opts['reuse_plan_path'].strip()):
        raise ValueError('invalid reuse_plan_path')
    if aware['enabled'] and not opts['enabled']: raise ValueError('stratified mode requires ratio mode')
    if opts['enabled']:
        if config.get('method')!='na_sfl_trainer_sender_pipeline' or config.get('v4',{}).get('enabled'):
            raise ValueError('ratio mode requires original v6, no Pseudo or Local Contrastive')
        if not config.get('network'): raise ValueError('measured ratio mode requires actual network configuration')
        if not config.get('slow_client_ids') or len(config['slow_client_ids'])>=config['n_clients']:
            raise ValueError('ratio mode requires Fast and Slow clients')
    config['sd_ratio_optimization']=opts; config['class_aware_sampling']=aware
    return config


def _json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def _state_digest(server):
    """Exact tensor/state fingerprint, excluding volatile timings."""
    import torch
    # torch serialization storage IDs are unstable; recursive hash uses values.
    digest=hashlib.sha256()
    def add(value):
        if isinstance(value,torch.Tensor):
            digest.update(str(value.dtype).encode()); digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value,dict):
            for k in sorted(value,key=str): digest.update(str(k).encode()); add(value[k])
        elif isinstance(value,(list,tuple)):
            for v in value:add(v)
        else:digest.update(repr(value).encode())
    add(server.model.state_dict()); add(server.optimizer.state_dict()); add(server.extra_state_dict())
    add(server.version); add(sorted(server.seen_jobs))
    return digest.hexdigest()


def calibrate_server_copy(owner,jobs):
    """Measure active R2 server-only work on a deep copy; retain live state/RNG."""
    import torch
    from utils.sflv2 import sflv2_fp32
    started=time.perf_counter(); server=owner.server; before=_state_digest(server)
    classes=sorted({len(j['proto_class_ids']) for j in jobs if j['client_id'] in owner.args['slow_client_ids']})
    shape=server.feature_shape; b=owner.args['batch_size']; cid=owner.args['slow_client_ids'][0]
    sizes=sorted({1,6,13,26,39,56,64,96,b})
    sizes=[x for x in sizes if x<=b]; lookup={}; seed_state=torch.random.get_rng_state().clone()
    cuda_state=torch.cuda.get_rng_state(owner.device).clone()
    def fingerprint():
        return (_state_digest(server),torch.random.get_rng_state().numpy().tobytes(),
                torch.cuda.get_rng_state(owner.device).cpu().numpy().tobytes(),server.model.training)
    with checked_state(fingerprint):
        with torch.random.fork_rng(devices=[owner.device.index]),sflv2_fp32():
            clone=deepcopy(server); clone.model.train(); clone.start_round(2)
            clone.active_ratios={i:1. for i in range(owner.args['n_clients'])}
            for count in classes:
                points=[]
                full_labels=torch.arange(b,device=owner.device)%count
                counts=torch.bincount(full_labels,minlength=count).to(torch.int64)
                cls=torch.arange(count,device=owner.device,dtype=torch.int64)
                for m in sizes:
                    selected=torch.randn(m,*shape,device=owner.device,dtype=torch.float32)
                    protos=torch.randn(count,*shape,device=owner.device,dtype=torch.float32)
                    clone.active_ratios[cid]=m/b
                    samples=[]
                    for repeat in range(3):
                        job=(2,cid,100000+count*1000+m*3+repeat)
                        packet=dict(job_id=job,job_kind='HYBRID_JOB',activation=protos,labels=cls,counts=counts,
                                    selected_sd=selected,selected_labels=full_labels[:m],
                                    selected_indices=torch.arange(m,device=owner.device,dtype=torch.int32),
                                    sample_ratio=m/b,sample_seed=owner.args['random_sd']['sample_seed'],actual_batch_size=b,
                                    return_cut_gradient=True)
                        torch.cuda.synchronize(owner.device); phase=time.perf_counter()
                        result=clone.process_batch([packet]); torch.cuda.synchronize(owner.device)
                        if repeat: samples.append(time.perf_counter()-phase)
                        del result
                    points.append({'selected':m,'prototype_count':count,'service_s':statistics.median(samples),
                                   'repeats_s':samples})
                lookup[str(count)]=points
            del clone
    if before!=_state_digest(server) or not torch.equal(seed_state,torch.random.get_rng_state()) or not torch.equal(cuda_state,torch.cuda.get_rng_state(owner.device)):
        raise CalibrationIntegrityError('server-copy calibration altered live state or RNG')
    return lookup,{'wall_s':time.perf_counter()-started,'live_state_sha256_before':before,
                   'live_state_sha256_after':before,'state_and_rng_preserved':True,
                   'boundary':'after R1 finish_round; copy start_round2, MSE targets valid',
                   'snapshot_valid_classes':server.memory.valid.detach().cpu().tolist(),
                   'measured_work':'server F/B/Adam on isolated copy; no Client GPU contention'}


class RatioController:
    def __init__(self,config,run_dir):
        self.config=config; self.options=config['sd_ratio_optimization']
        self.run_dir=Path(run_dir) if run_dir is not None else None
        self.samplers={cid:StratifiedSampler(config['random_sd']['sample_seed']) for cid in range(config['n_clients'])}
        self.replay_samplers={cid:StratifiedSampler(config['random_sd']['sample_seed']) for cid in range(config['n_clients'])}
        self.plan=None; self.calibration=None; self.ratios={}; self.client_metrics=[]; self.system_metrics=[]
        self.selection_audit={}; self.last_prediction=None; self.last_base_prediction=None
        self.current_round_rates=None
        self._plan_identity=None

    def set_round(self,round_id,network_rates=None):
        self.current_round_rates=network_rates
        if round_id==1:self.ratios={cid:1. for cid in range(self.config['n_clients'])}
        elif self.plan is None:raise RuntimeError('R1 calibration/plan required before R2')
        else:self.ratios={int(cid):q for cid,q in self.plan['q'].items()}
        self._update_predictions(round_id,network_rates)

    def _update_predictions(self,round_id,network_rates):
        if self.calibration is None:
            self.last_prediction=self.last_base_prediction=None
            return
        from utils.na_sfl_ratio_model import predict_round,validate_prediction
        try:
            scenario=self._realized_scenario(network_rates)
            self.last_prediction=predict_round(self.calibration,self.ratios,round_id,scenario)
            self.last_base_prediction=predict_round(self.calibration,self._base_ratios(),round_id,scenario)
            for prediction in (self.last_prediction,self.last_base_prediction):validate_prediction(prediction,list(self.ratios))
        except CalibrationIntegrityError:raise
        except Exception as error:
            if round_id>1:
                raise CalibrationIntegrityError('fixed-plan prediction invalid; q unchanged and run stopped') from error
            self.plan=fallback_plan(self.config,error);self.calibration=None
            # R1 has already trained full SD; its actual q stays1. The failure
            # changes only future selections, and predictions remain unmeasured.
            if round_id>1:self.ratios=dict(self.plan['q'])
            self.last_prediction=self.last_base_prediction=None
            if self.run_dir is not None:
                with (self.run_dir/'ratio_fallback_events.jsonl').open('a') as stream:
                    stream.write(json.dumps({'round':round_id,'phase':'realized_prediction','fallback_reason':self.plan['fallback_reason']})+'\n')

    def _base_ratios(self):
        return {cid:(self.options['q_min'] if cid in self.config['slow_client_ids'] else 1.) for cid in range(self.config['n_clients'])}

    def _realized_scenario(self,network_rates):
        if network_rates is None:return None
        return {'name':'realized_round','rates':{r['client_id']:r for r in network_rates['clients']}}

    def select(self,labels,job_id,replay=False):
        cid=job_id[1]; q=self.ratios[cid]; m=ceil_count(len(labels),q)
        if self.config['class_aware_sampling']['enabled'] and job_id[0]>1:
            samplers=self.replay_samplers if replay else self.samplers
            return samplers[cid].select(labels,m,job_id)
        return uniform_indices(len(labels),q,self.config['random_sd']['sample_seed'],job_id)

    def validate_jobs(self,jobs):
        for job in sorted(jobs,key=lambda j:(j['client_id'],j['local_batch_index'])):
            cid=job['client_id']; b=job['samples']; slow=cid in self.config['slow_client_ids']
            indices=self.select(job['labels'],tuple(job['job_id']),replay=True) if slow else list(range(b))
            if slow and (job.get('selected_indices')!=indices or job['selected_sd_count']!=ceil_count(b,self.ratios[cid])
                         or sum(job['proto_counts'])!=b or job['bn_forward_calls']!={'sd':1,'proto':1}):
                raise RuntimeError('optimized ratio/sampling/full Prototype contract failed')
            selected=[job['labels'][i] for i in indices]; present=set(job['labels']); transmitted=set(selected)
            self.selection_audit[tuple(job['job_id'])]={'optimized_q':self.ratios[cid],
                'selected_sd_count':len(indices),'actual_q':len(indices)/b,
                'transmitted_classes':sorted(transmitted),'present_classes':sorted(present),
                'class_coverage_ratio':len(transmitted)/len(present),
                'missing_class_count':len(present-transmitted),
                'observed_class_mass':sum(job['labels'].count(c) for c in transmitted)/b,
                'class_counts_full':dict(Counter(job['labels'])),'class_counts_selected':dict(Counter(selected))}
            job.update(optimized_q=self.ratios[cid],actual_q=len(indices)/b,
                       selected_labels=selected,class_counts_full=dict(Counter(job['labels'])),class_counts_selected=dict(Counter(selected)),sampling_scheme=('stratified' if self.config['class_aware_sampling']['enabled'] and job['round']>1 and slow else 'uniform'))

    def _identity(self,owner,jobs):
        config={k:self.config[k] for k in ('model','cut','n_clients','samples_per_client','batch_size','seed',
                'prototype','bn_policy','pipeline','compute_model','network','slow_client_ids')}
        return {'initial_hashes':owner.initial_hashes,'data_sha256':owner.data_sha256,
                'gpu_name':__import__('torch').cuda.get_device_name(owner.device),
                'config':config,'ratio_contract':{k:v for k,v in self.options.items() if k!='reuse_plan_path'},'r1_batch_labels_sha256':hashlib.sha256(json.dumps(
                    [(j['client_id'],j['local_batch_index'],j['labels'],j['sample_ids']) for j in sorted(jobs,key=lambda j:(j['client_id'],j['local_batch_index']))],separators=(',',':')).encode()).hexdigest()}

    def _calibrate_and_plan(self,owner,row,jobs):
        from utils.na_sfl_ratio_model import calibrate_round,predict_round,search_round_budget,network_scenarios,control_plan
        started=time.perf_counter();identity=self._identity(owner,jobs);reuse=self.options['reuse_plan_path']
        self._plan_identity=identity
        if reuse:
            raw=Path(reuse).read_bytes()
            try:imported=json.loads(raw)
            except (ValueError,TypeError) as error:raise CalibrationIntegrityError('malformed shared ratio plan') from error
            if not isinstance(imported,dict) or not {'identity','plan','calibration','server_probe'}<=set(imported):
                raise CalibrationIntegrityError('missing shared ratio plan provenance')
            if imported['identity']!=identity:
                raise CalibrationIntegrityError('ratio plan hardware/data/initial/config provenance mismatch')
            if not isinstance(imported['server_probe'],dict) or 'wall_s' not in imported['server_probe']:
                raise CalibrationIntegrityError('invalid shared probe provenance')
            try:json.dumps(imported,allow_nan=False)
            except (ValueError,TypeError) as error:raise CalibrationIntegrityError('nonfinite shared ratio plan') from error
            self.plan=deepcopy(imported['plan'])
            try:
                ratios={int(cid):q for cid,q in self.plan['q'].items()}
                if set(ratios)!=set(range(self.config['n_clients'])) or any(isinstance(q,bool) or not isinstance(q,(int,float)) or not math.isfinite(q) or not self.options['q_min']<=q<=1 or (cid not in self.config['slow_client_ids'] and q!=1) for cid,q in ratios.items()):
                    raise ValueError('invalid q')
            except (ValueError,TypeError,KeyError,AttributeError) as error:raise CalibrationIntegrityError('invalid shared plan ratio contract') from error
            self.plan['q']=ratios
            probe={'wall_s':0.,'reused_plan_sha256':hashlib.sha256(raw).hexdigest(),
                   'imported_probe_wall_s':imported['server_probe']['wall_s'],'current_model_probe_executed':False}
            if self.plan.get('status')=='fallback':
                if ratios!=self._base_ratios() or not self.plan.get('fallback_reason'):raise CalibrationIntegrityError('invalid shared fallback plan')
                self.calibration=None
                return {'identity':identity,'plan':self.plan,'calibration':None,'server_probe':probe,
                        'calibration_wall_s':time.perf_counter()-started,'round_one_training_wall_s':row['training_wall_s_debug_only'],
                        'plan_provenance':'imported_fallback_exact_q_plan'}
            if not isinstance(imported['calibration'],dict) or 'server_lookup' not in imported['calibration']:
                raise CalibrationIntegrityError('missing shared calibration contract')
            lookup=imported['calibration']['server_lookup']
        else:lookup,probe=calibrate_server_copy(owner,jobs)
        self.calibration=calibrate_round(jobs,owner.server.feature_shape,self.config['slow_client_ids'],lookup)
        self.calibration['r1_rates']={rates['client_id']:rates for rates in row['network_rates']['clients']}
        predictor=lambda q,scenario:predict_round(self.calibration,q,scenario=scenario)
        if not reuse:
            batches={cid:[j['samples'] for j in jobs if j['client_id']==cid] for cid in range(self.config['n_clients'])}
            measured={cid:{'ul_mbps':v['links']['sd']['observed_frame_mbps'],'dl_mbps':v['links']['gradient']['observed_frame_mbps']}
                      for cid,v in self.calibration['clients'].items()}
            scenarios=network_scenarios(self.config,self.options['scenario_random_count'],measured=measured)
            if self.options['scenario_mode']=='nominal_only':scenarios=scenarios[:1]
            if self.options['strategy']=='calibration_control':
                self.plan=control_plan(list(batches),self.config['slow_client_ids'],batches,predictor,scenarios,
                                       self.options['tolerance_fraction'],self.options['q_min'])
            else:
                self.plan=search_round_budget(list(batches),self.config['slow_client_ids'],self.options['ratio_candidates'],batches,
                    predictor,scenarios,self.options['tolerance_fraction'],self.options['max_evaluations'],self.options['beam_width'])
        self.plan.setdefault('fallback_reason',None)
        return {'identity':identity,'plan':self.plan,'calibration':self.calibration,'server_probe':probe,
                'calibration_wall_s':time.perf_counter()-started,'round_one_training_wall_s':row['training_wall_s_debug_only'],
                'plan_provenance':'imported_exact_q_plan' if reuse else self.options['strategy']+'_from_this_R1'}

    def initialize_plan(self,owner,row,jobs):
        started=time.perf_counter()
        try:
            payload=self._calibrate_and_plan(owner,row,jobs)
            if self.calibration is not None:
                self._update_predictions(1,row['network_rates'])
                if self.plan['status']=='fallback':
                    payload.update(plan=self.plan,calibration=None,plan_provenance='fallback during R1 prediction')
            json.dumps(payload,allow_nan=False)
            return payload
        except CalibrationIntegrityError:raise
        except Exception as error:
            self.plan=fallback_plan(self.config,error);self.calibration=None
            return {'identity':self._plan_identity,'plan':self.plan,'calibration':None,'server_probe':{'wall_s':None},
                    'calibration_wall_s':time.perf_counter()-started,'round_one_training_wall_s':row.get('training_wall_s_debug_only'),
                    'plan_provenance':'fallback; no valid prediction claimed'}

    def after_round(self,owner,row,jobs):
        from utils.na_sfl_ratio_model import predict_round
        from utils.deit_artifacts import csv_file
        r=row['round'];overhead=time.perf_counter()
        if r==1:
            payload=self.initialize_plan(owner,row,jobs);reuse=self.options['reuse_plan_path']
            _json(self.run_dir/'ratio_plan.json',payload)
            if not reuse:
                external=Path(self.config['result_path'])/'ratio_plan.json'
                if external.exists():raise FileExistsError('shared ratio plan already exists')
                _json(external,payload)
            row['ratio_calibration_wall_s']=payload['calibration_wall_s']
            row['ratio_solver_wall_s']=0. if reuse else self.plan['solver_wall_s']
            _json(self.run_dir/'ratio_search.json',self.plan)
        prediction=self.last_prediction
        actual_scenario_budget=((1+self.options['tolerance_fraction'])*self.last_base_prediction['round_time'] if self.last_base_prediction is not None else None)
        fast=[]; slow=[]
        for cid in range(self.config['n_clients']):
            own=[j for j in jobs if j['client_id']==cid]; selected=[self.selection_audit[tuple(j['job_id'])] for j in own]
            actual=max(j['client_compute_done_s'] for j in own); pred=prediction['completion'][cid] if prediction is not None else None
            (slow if cid in self.config['slow_client_ids'] else fast).append(actual)
            links=self.calibration['clients'][cid]['links'] if self.calibration is not None else None
            self.client_metrics.append({'round':r,'client_id':cid,'client_type':'slow' if cid in self.config['slow_client_ids'] else 'fast',
                'measured_ul_mbps':links['sd']['observed_frame_mbps'] if links else None,'measured_dl_mbps':links['gradient']['observed_frame_mbps'] if links else None,
                'optimized_q':self.ratios[cid],'actual_q':sum(v['selected_sd_count'] for v in selected)/sum(j['samples'] for j in own),
                'selected_sd_count':sum(v['selected_sd_count'] for v in selected),'full_batch_count':sum(j['samples'] for j in own),
                'prototype_count':sum(len(j['proto_class_ids']) for j in own),
                'class_coverage_ratio':statistics.mean(v['class_coverage_ratio'] for v in selected),
                'missing_classes':sum(v['missing_class_count'] for v in selected),
                'predicted_completion_time':pred,'actual_completion_time':actual,
                'prediction_absolute_error':abs(pred-actual) if pred is not None else None,'prediction_relative_error':abs(pred-actual)/actual if pred is not None else None,
                'sd_ce_observed_mass_mean':statistics.mean(v['observed_class_mass'] for v in selected),
                'uplink_bytes':sum(j['sd_wire_bytes'] for j in own),'downlink_bytes':sum(j['gradient_wire_bytes'] for j in own)})
        # Use actual service occupancy; queue depth excludes processing/in-flight.
        horizon=max(fast+slow); busy=sum(j['server_end_s']-j['server_start_s'] for j in jobs)
        events=Counter()
        for j in jobs:
            events[j['sd_receive_complete_s']]+=1
            events[j['server_start_s']]-=1
        depth=0; previous=0.; area=0.; peak=0
        for stamp,change in sorted(events.items()):
            area+=max(0,depth)*(stamp-previous); depth+=change; peak=max(peak,depth); previous=stamp
        self.system_metrics.append({'round':r,'round_train_time':row['training_wall_s_debug_only'],
            'server_busy_time':busy,'server_idle_time':horizon-busy,'server_idle_ratio':(horizon-busy)/horizon,
            'queue_max_depth':peak,'queue_mean_depth':area/horizon,'queue_mean_wait':statistics.mean(j['server_start_s']-j['sd_receive_complete_s'] for j in jobs),
            'fast_completion_time':max(fast),'slow_completion_time':max(slow),'completion_time_gap':max(slow)-max(fast),
            'predicted_round_time':prediction['round_time'] if prediction is not None else None,'predicted_budget_s':actual_scenario_budget,'plan_nominal_budget_s':self.plan['time_budget_s'],
            'predicted_base_round_same_scenario':self.last_base_prediction['round_time'] if self.last_base_prediction is not None else None,
            'actual_budget_violation':r>1 and horizon>actual_scenario_budget if actual_scenario_budget is not None else None,
            'total_ul_bytes':sum(j['sd_wire_bytes'] for j in jobs),'total_dl_bytes':sum(j['gradient_wire_bytes'] for j in jobs),
            'test_accuracy':row['test_accuracy'],'train_loss':row['train_server_ce_loss']})
        csv_file(self.run_dir/'ratio_client_metrics.csv',self.client_metrics)
        csv_file(self.run_dir/'ratio_system_metrics.csv',self.system_metrics)
        _json(self.run_dir/'ratio_job_sampling.json',[{'job_id':list(k),**v} for k,v in self.selection_audit.items()])
        row.update(ratio_plan_status=self.plan['status'],ratio_predictions=prediction['completion'] if prediction is not None else None,
                   optimized_ratios=dict(self.ratios),ratio_reporting_wall_s=time.perf_counter()-overhead)
