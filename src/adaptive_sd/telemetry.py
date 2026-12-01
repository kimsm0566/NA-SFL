"""One clock per run, original-visit entropy, receipt-to-service waits."""
import math
from pathlib import Path
import numpy as np
from adaptive_sd.controller import Observation
from utils.na_sfl_standard_plots import queue_profile

def measure(out,jobs,plan,settings,clock):
    with np.load(Path(out)/'auxiliary_samples'/f'round{plan.round:02d}.npz') as raw:
        entropy=raw['entropy'].astype(float);normalized=np.clip(entropy/math.log(10),0.,1.)
        cids=raw['client_id'].copy();selected=raw['selected'].copy()
    horizon=max(j['client_complete_s'] for j in jobs)
    waits=[(j.get('sd_receive_complete_s',j['enqueue_s']),j['server_start_s']) for j in jobs]
    queue=queue_profile(waits,horizon)
    busy=sum(j['server_end_s']-j['server_start_s'] for j in jobs)
    observations={};rows=[]
    for cid in range(len(plan.rates)):
        own=[j for j in jobs if j['client_id']==cid];mask=cids==cid;visits=int(mask.sum());m=int(selected[mask].sum())
        completed=max(j['client_complete_s'] for j in own)
        q=sum(j['server_start_s']-j.get('sd_receive_complete_s',j['enqueue_s']) for j in own)
        upload=sum(j.get('sd_receive_complete_s',j['enqueue_s'])-j.get('sd_send_start_s',j.get('sd_receive_complete_s',j['enqueue_s'])) for j in own) if clock=='virtual' else 0.
        download=sum(j.get('gradient_received_s',j['server_end_s'])-j['server_end_s'] for j in own) if clock=='virtual' else 0.
        compute=sum(j.get('modeled_client_compute_s',
            j['activation_ready_s']-j['client_forward_start_s']+max(0.,j['enqueue_s']-j['activation_ready_s'])+
            j.get('auxiliary_end_s',0)-j.get('auxiliary_start_s',0)+j['client_compute_done_s']-j['client_backward_start_s']) for j in own)
        high=int((normalized[mask]>settings.entropy_threshold).sum())
        observations[cid]=Observation(visits,float(entropy[mask].sum()),high,completed,q,clock)
        rows.append(dict(round=plan.round,client_id=cid,observed_through_round=plan.observed_through_round,
            clock=clock,a_i=plan.a[cid],b_global=plan.b,r_i=plan.rates[cid],effective_ratio=m/visits,
            selected_sd_count=m,total_sd_count=visits,entropy_threshold=settings.entropy_threshold,high_entropy_count=high,
            high_entropy_ratio=high/visits,mean_entropy=float(entropy[mask].mean()),mean_normalized_entropy=float(normalized[mask].mean()),
            round_start_s=0.,client_round_completion_s=completed,client_completion_time=completed,queue_free_time=completed-q,
            upload_time=upload,download_time=download,server_processing_time=sum(j['server_end_s']-j['server_start_s'] for j in own),
            queue_waiting_time=q,client_compute_time=compute,round_end_sync_wait=horizon-completed,
            sd_upload_bytes=sum(j['activation_bytes'] for j in own),gradient_download_bytes=sum(j['gradient_bytes'] for j in own)))
    system=dict(round=plan.round,clock=clock,round_completion_time=horizon,completion_gap=max(r['client_completion_time'] for r in rows)-min(r['client_completion_time'] for r in rows),
        server_busy_s=busy,server_idle_s=max(0.,horizon-busy),server_idle_fraction=max(0.,1-busy/horizon),
        mean_waiting_jobs=queue['mean_depth'],max_waiting_jobs=queue['peak'],queue_nonempty_fraction=sum(s['end']-s['start'] for s in queue['segments'] if s['depth']>0)/horizon,
        time_scope='round start to last client job completion; FedAvg and model broadcast separate',
        idle_scope='single Server service idle in this clock; not physical GPU idle',
        client_compute_scope='wall Client forward/prepare/Aux/backward spans; may overlap Server' if clock=='wall' else 'explicit modeled Client FLOPs/FLOPS only')
    return observations,rows,system
