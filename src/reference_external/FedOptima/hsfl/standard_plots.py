"""Truthful standard plots for counter-scheduled, non-barrier FedOptima.

A displayed round is an observation window ending at each30k-visit official
Test completion. Local workers keep running during Test. Server chunks can mix
multiple received frames and slice partial frames; no frame-to-chunk FIFO
identity is inferred. Queue depth is the real scheduler buffer in SD samples.
"""
import json
from pathlib import Path


def normalize_async(rounds, events):
    starts=[e['monotonic_s'] for e in events if e['event']=='training_start']
    if len(starts)!=1:
        raise ValueError('one training_start trace is required')
    origin=starts[0]
    ends={int(e['round']):float(e['monotonic_s']) for e in events if e['event']=='evaluation_end'}
    changes=sorted((e for e in events if e['event'] in ('scheduler_admit','scheduler_select')),
                   key=lambda e:float(e['monotonic_s']))
    beginnings={int(e['service_id']):e for e in events if e['event']=='service_start'}
    endings={int(e['service_id']):e for e in events if e['event']=='service_end'}
    full_arrivals=[e for e in events if e['event']=='wire_arrival']
    normalized_rounds=[];jobs=[];arrivals=[];windows=[]
    previous=origin
    window_rows=[dict(row, is_partial=False) for row in rounds]
    stopped=[e for e in events if e['event']=='stop_requested']
    if not stopped:
        stopped=[e for e in events if e['event']=='training_stopped']  # Historical Smoke trace.
    if stopped:
        tail_end=float(stopped[-1]['monotonic_s'])
        last_end=ends[int(rounds[-1]['round'])] if rounds else origin
        if tail_end>last_end:
            window_rows.append(dict(round=len(rounds)+1,is_partial=True,tail_end=tail_end))
    for row in window_rows:
        r=int(row['round']);end=float(row['tail_end']) if row['is_partial'] else ends[r]
        if end<=previous:
            raise ValueError('nonmonotonic observation window')
        horizon=end-previous
        if not row['is_partial']:
            normalized_rounds.append(dict(round=r,test_accuracy=100*int(row['correct'])/int(row['total']),
            elapsed_wall_s=float(row['elapsed_s']),training_wall_s_debug_only=horizon,
            observation_window_start_s=previous-origin,observation_window_end_s=end-origin,
            observation_window_is_drained_round=False))
        for sid,start in beginnings.items():
            # An unfinished service at final stop cannot be represented as a
            # completed service; trace still preserves its actual start.
            if sid not in endings:continue
            a=float(start['monotonic_s']);b=float(endings[sid]['monotonic_s'])
            if b<=previous or a>=end:continue
            jobs.append(dict(round=r,service_id=sid,service_batch_id=sid,
                server_start_s=max(a,previous)-previous,server_end_s=min(b,end)-previous,
                origins=start['origins'],samples=int(start['samples']),
                crosses_window_start=a<previous,crosses_window_end=b>end))
        for index,event in enumerate(full_arrivals):
            t=float(event['monotonic_s'])
            if previous<=t<end:
                arrivals.append(dict(round=r,client_id=int(event['client_id']),
                    sd_receive_complete_s=t-previous,arrival_id=index+1,samples=int(event['samples'])))
        # Carry observed depth across edges; applying simultaneous events in
        # trace order gives the actual final state at that timestamp.
        depth=0;by_client={str(i):0 for i in range(10)}
        for change in changes:
            if float(change['monotonic_s'])>previous:break
            depth=int(change['buffered_samples'])
            by_client={str(i):int(n) for i,n in enumerate(change['buffered_samples_by_client'])}
        cursor=previous;segments=[]
        for change in changes:
            t=float(change['monotonic_s'])
            if t<=previous:continue
            if t>=end:break
            if t>cursor:
                segments.append(dict(start=cursor-previous,end=t-previous,depth=depth,by_client=by_client))
            depth=int(change['buffered_samples'])
            by_client={str(i):int(n) for i,n in enumerate(change['buffered_samples_by_client'])}
            cursor=t
        if cursor<end:
            segments.append(dict(start=cursor-previous,end=horizon,depth=depth,by_client=by_client))
        assert abs(sum(s['end']-s['start'] for s in segments)-horizon)<1e-6
        windows.append(dict(round=r,segments=segments,right_censored=True,is_partial=row['is_partial']))
        previous=end
    return normalized_rounds,jobs,arrivals,dict(unit='SD samples',discipline='counter_scheduler',windows=windows)


def render_async_standard_four(run_dir, rounds=None, events=None):
    """Reusable runtime hook; no model operations, synthetic arrival or drain."""
    from utils.na_sfl_standard_plots import render_standard_four
    run_dir=Path(run_dir)
    if rounds is None:rounds=json.loads((run_dir/'round_metrics.json').read_text())
    if events is None:events=json.loads((run_dir/'async_events.json').read_text())
    normalized,jobs,arrivals,queue_trace=normalize_async(rounds,events)
    provenance=dict(event_scope='asynchronous_observation_windows',window_definition='previous official Test completion to current Test completion; first starts at initial model distribution',
        round_definition='30000 completed local sample visits; workers continue without a global barrier',
        queue_definition='actual scheduler buffered SD samples, excluding wire-receive staging and in-service samples',
        scheduler='original counter scheduler; split/mixed128sample service chunks; not FIFO',
        service_boundary_clipping='cross-window service segments clipped to the shown observation window',
        frame_to_service_identity='unmeasured; no sample-level frame membership inferred',
        final_partial_window='included for global queue maximum through stop request, excluded from accuracy and representative median selection',
        queue_trace=queue_trace)
    (run_dir/'standard_plot_observation_windows.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return render_standard_four(run_dir,normalized,jobs,slow_client_ids=(0,5),
        method_label='FedOptima IID',event_scope='asynchronous_observation_windows',
        arrival_jobs=arrivals,queue_trace=queue_trace)
