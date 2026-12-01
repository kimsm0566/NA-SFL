"""Four scientific plots from recorded events; imports no learning runtime.

Job times must use the origin of their round (or normalized observation window).
Queues exclude in-flight payloads and active service.  Missing enqueue/dequeue
timestamps never become inferred measurements of the internal FIFO.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics


BLUE = '#0072B2'
ORANGE = '#D55E00'
GRAY = '#9A9A9A'
PLOT_NAMES = ('accuracy_vs_round', 'accuracy_vs_time',
              'representative_round_timeline', 'maximum_queue_snapshot')


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('event times and durations must be finite and nonnegative')
    return float(value)


def queue_profile(intervals, horizon=None):
    """Integrate half-open waits, coalescing every event at the same timestamp."""
    intervals = [(_seconds(a), _seconds(b)) for a, b in intervals]
    if any(b < a for a, b in intervals):
        raise ValueError('queue interval ends before it starts')
    last = max((b for _, b in intervals), default=0.)
    horizon = last if horizon is None else _seconds(horizon)
    if horizon < last:
        raise ValueError('queue interval exceeds observation horizon')
    deltas = {0.: 0, horizon: 0}
    for start, end in intervals:
        if start == end:
            continue
        deltas[start] = deltas.get(start, 0) + 1
        deltas[end] = deltas.get(end, 0) - 1
    times = sorted(deltas)
    segments, depth = [], 0
    for index, stamp in enumerate(times):
        depth += deltas[stamp]
        if depth < 0:
            raise ValueError('negative queue depth')
        if index + 1 == len(times):
            break
        end = times[index + 1]
        if segments and segments[-1]['depth'] == depth:
            segments[-1]['end'] = end
        elif end > stamp:
            segments.append({'start': stamp, 'end': end, 'depth': depth})
    if depth:
        raise ValueError('queue intervals did not drain')
    area = math.fsum(s['depth'] * (s['end'] - s['start']) for s in segments)
    return {'horizon_s': horizon, 'peak': max((s['depth'] for s in segments), default=0),
            'area_job_seconds': area, 'mean_depth': area / horizon if horizon else 0.,
            'segments': segments}


def select_representative_round(rounds):
    """Select closest to the training-duration median; lower round wins ties."""
    if not rounds:
        return None
    median = statistics.median(_seconds(r['training_wall_s_debug_only']) for r in rounds)
    return min(rounds, key=lambda r: (abs(_seconds(r['training_wall_s_debug_only']) - median), r['round']))


def _key(job):
    return (job['client_id'], job.get('local_batch_index', 0), str(job.get('job_id', '')))


def _label(job):
    batch = job.get('local_batch_index')
    return f"C{job['client_id']} / B{batch + 1}" if batch is not None else f"C{job['client_id']} / {job.get('job_id', '?')}"


def _job_summary(job):
    return {k: job[k] for k in ('round', 'client_id', 'local_batch_index', 'job_id',
        'sd_receive_complete_s', 'server_start_s', 'server_end_s', 'enqueue_s', 'dequeue_s',
        'service_id', 'service_batch_id', 'samples', 'origins', 'crosses_window_start', 'crosses_window_end') if k in job}


def _has_fifo(job):
    return job.get('enqueue_s') is not None and job.get('dequeue_s') is not None


def _round_profiles(rounds, jobs):
    by_round = {r['round']: [] for r in rounds}
    for job in jobs:
        if job['round'] not in by_round:
            raise ValueError('job round is absent from round metrics')
        receipt, start, end = (_seconds(job[k]) for k in
                              ('sd_receive_complete_s', 'server_start_s', 'server_end_s'))
        if not receipt <= start <= end:
            raise ValueError('expected full receipt <= service start <= service end')
        if _has_fifo(job):
            enqueue, dequeue = _seconds(job['enqueue_s']), _seconds(job['dequeue_s'])
            if not receipt <= enqueue <= dequeue <= start:
                raise ValueError('expected receipt <= enqueue <= dequeue <= service start')
        by_round[job['round']].append(job)
    profiles = []
    for row in sorted(rounds, key=lambda r: r['round']):
        own = by_round[row['round']]
        horizon = max([_seconds(row['training_wall_s_debug_only']),
                       _seconds(row.get('worker_drain_elapsed_s', 0.) or 0.)]
                      + [job['server_end_s'] for job in own])
        received = queue_profile([(j['sd_receive_complete_s'], j['server_start_s']) for j in own], horizon)
        received['status'] = 'measured' if own else 'no_jobs'
        measured = [j for j in own if _has_fifo(j)]
        if measured and len(measured) == len(own):
            fifo = {**queue_profile([(j['enqueue_s'], j['dequeue_s']) for j in measured], horizon),
                    'status': 'measured', 'measured_job_count': len(measured)}
        else:
            fifo = {'status': 'partially_measured' if measured else 'unmeasured',
                    'measured_job_count': len(measured), 'peak': None,
                    'area_job_seconds': None, 'mean_depth': None, 'segments': []}
        profiles.append({'round': row['round'], 'job_count': len(own),
                         'receipt_to_service': received, 'actual_fifo': fifo})
    return by_round, profiles


def _maximum_snapshot(by_round, profiles):
    observed = [r for r in profiles if r['job_count']]
    if not observed:
        return None
    # Keep one definition across all windows; incomplete deque records cannot
    # establish an experiment-wide maximum of the internal FIFO.
    definition = 'actual_fifo' if all(r['actual_fifo']['status'] == 'measured' for r in observed) else 'receipt_to_service'
    chosen, interval, stamp = _peak_location(observed, by_round, definition)
    profile, own = chosen[definition], by_round[chosen['round']]
    if not profile['peak']:
        service = min(own, key=lambda j: (j['server_start_s'], _key(j)))
        stamp = (service['server_start_s'] + service['server_end_s']) / 2
        interval = None
    start_key, end_key = ('enqueue_s', 'dequeue_s') if definition == 'actual_fifo' else ('sd_receive_complete_s', 'server_start_s')
    waiting = sorted((j for j in own if j[start_key] <= stamp < j[end_key]),
                     key=lambda j: (j[start_key], j[end_key], j['server_start_s'], _key(j)))
    processing = sorted((j for j in own if j['server_start_s'] <= stamp < j['server_end_s']), key=_key)
    return {'round': chosen['round'], 'time_s': stamp, 'queue_definition': definition,
            'peak_waiting_jobs': profile['peak'], 'peak_interval': interval,
            'processing_jobs': [_job_summary(j) for j in processing],
            'waiting_jobs': [_job_summary(j) for j in waiting],
            'fifo_order_basis': 'enqueue timestamp, observed dequeue order for timestamp ties' if definition == 'actual_fifo' else None}


def _peak_location(profiles, by_round, key):
    """Prefer a true peak/service overlap, then earliest round and interval."""
    maximum = max(p[key]['peak'] for p in profiles)
    candidates = sorted((p for p in profiles if p[key]['peak'] == maximum), key=lambda p: p['round'])
    if maximum:
        for candidate in candidates:
            overlaps = []
            for segment in candidate[key]['segments']:
                if segment['depth'] != maximum:
                    continue
                for job in by_round[candidate['round']]:
                    start = max(segment['start'], job['server_start_s'])
                    end = min(segment['end'], job['server_end_s'])
                    if end > start:
                        overlaps.append((start, end, segment))
            if overlaps:
                start, end, segment = min(overlaps, key=lambda x: (x[0], x[1]))
                return candidate, segment, (start + end) / 2
    chosen = candidates[0]
    segment = next((s for s in chosen[key]['segments'] if s['depth'] == maximum), None)
    return chosen, segment, (segment['start'] + segment['end']) / 2 if segment else 0.


def _step(axis, profile, label, color, **kwargs):
    segments = profile['segments']
    if not segments:
        return
    x = [s['start'] for s in segments] + [segments[-1]['end']]
    y = [s['depth'] for s in segments] + [profile.get('final_depth', 0)]
    axis.step(x, y, where='post', label=label, color=color, **kwargs)


def _sample_trace_profiles(jobs, arrivals, trace):
    """Use recorded sample-buffer states, without inventing job FIFO waits."""
    if trace.get('unit') != 'SD samples' or not trace.get('discipline'):
        raise ValueError('sample queue trace requires unit=SD samples and a discipline')
    windows = trace['windows']
    if len({w['round'] for w in windows}) != len(windows):
        raise ValueError('duplicate queue observation windows')
    by_round = {w['round']: [] for w in windows}
    arrival_by_round = {w['round']: [] for w in windows}
    for job in jobs:
        if job['round'] not in by_round:
            raise ValueError('service chunk window is absent from queue trace')
        if _seconds(job['server_end_s']) < _seconds(job['server_start_s']):
            raise ValueError('service ends before it starts')
        by_round[job['round']].append(job)
    for arrival in arrivals:
        if arrival['round'] not in by_round:
            raise ValueError('wire arrival window is absent from queue trace')
        _seconds(arrival['sd_receive_complete_s'])
        arrival_by_round[arrival['round']].append(arrival)
    profiles = []
    for window in sorted(windows, key=lambda w: w['round']):
        segments, end = [], 0.
        for raw in window['segments']:
            start, stop = _seconds(raw['start']), _seconds(raw['end'])
            depth = raw['depth']
            if isinstance(depth, bool) or not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth < 0 or int(depth) != depth:
                raise ValueError('sample buffer depth must be a nonnegative integer')
            if stop < start or start != end:
                raise ValueError('sample trace segments must cover contiguous observed time from zero')
            counts = {str(cid): count for cid, count in raw.get('by_client', {}).items() if count}
            if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts.values()) or (counts and sum(counts.values()) != depth):
                raise ValueError('sample buffer client counts do not match depth')
            end = stop
            if stop == start:
                continue
            segment = {'start': start, 'end': stop, 'depth': int(depth), 'by_client': counts}
            if segments and segments[-1]['depth'] == depth and segments[-1]['by_client'] == counts:
                segments[-1]['end'] = stop
            else:
                segments.append(segment)
        own, wire = by_round[window['round']], arrival_by_round[window['round']]
        if any(j['server_end_s'] > end for j in own) or any(j['sd_receive_complete_s'] > end for j in wire):
            raise ValueError('event exceeds its sample queue observation window')
        area = math.fsum(s['depth'] * (s['end'] - s['start']) for s in segments)
        profiles.append({'round': window['round'], 'job_count': len(own),
            'is_partial': bool(window.get('is_partial', False)), 'sample_buffer': {
                'status': 'measured', 'horizon_s': end, 'segments': segments,
                'peak': max((s['depth'] for s in segments), default=0),
                'area_sample_seconds': area, 'mean_depth': area / end if end else 0.,
                'final_depth': segments[-1]['depth'] if segments else 0,
                'right_censored': bool(window.get('right_censored', True))}})
    return by_round, arrival_by_round, profiles


def _sample_snapshot(by_round, profiles, trace):
    measured = [p for p in profiles if p['sample_buffer']['segments']]
    if not measured:
        return None
    chosen, interval, stamp = _peak_location(measured, by_round, 'sample_buffer')
    buffer = chosen['sample_buffer']
    processing = [j for j in by_round[chosen['round']] if j['server_start_s'] <= stamp < j['server_end_s']]
    return {'round': chosen['round'], 'time_s': stamp, 'queue_definition': trace['discipline'],
            'queue_unit': trace['unit'], 'peak_depth': buffer['peak'], 'peak_interval': interval,
            'buffered_samples_by_client': interval['by_client'],
            'buffer_composition_measured': bool(interval['by_client']) or buffer['peak'] == 0,
            'processing_jobs': [_job_summary(j) for j in processing],
            'is_partial_window': chosen['is_partial']}


def _empty(axis, text):
    axis.text(.5, .5, text, ha='center', va='center', transform=axis.transAxes, color='#555555')


def _style(axis):
    axis.grid(axis='y', alpha=.18, linewidth=.6)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.set_axisbelow(True)


def _accuracy_plot(plt, rounds, label, time_axis, scope):
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout='constrained')
    points = [r for r in sorted(rounds, key=lambda r: r['round']) if r.get('test_accuracy') is not None]
    if points:
        x = [r['elapsed_wall_s'] if time_axis else r['round'] for r in points]
        ax.plot(x, [r['test_accuracy'] for r in points], color=BLUE, linewidth=1.8,
                marker='o' if len(points) <= 25 else None, markersize=3.8)
    else:
        _empty(ax, 'No recorded accuracy observations')
    ax.set(xlabel='Elapsed wall time through evaluation (s)' if time_axis else
           ('Observation window' if scope != 'drained_rounds' else 'Round'),
           ylabel='Test accuracy (%)', title=label)
    if not time_axis:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style(ax)
    return fig


def _timeline(plt, representative, own, profile, slow, label, scope):
    client_count = len({j['client_id'] for j in own})
    height = 7.8 + .25 * max(0, client_count-10)
    fig, axes = plt.subplots(3, 1, figsize=(12, height), sharex=True,
                             gridspec_kw={'height_ratios': [2.4, 1, 1.3]}, layout='constrained')
    if representative is None or not own:
        for ax in axes:
            _empty(ax, 'No recorded job events')
        fig.suptitle(label + ' | Representative timeline unavailable')
        return fig
    cid_rows = sorted({j['client_id'] for j in own})
    for cid in cid_rows:
        group = [j for j in own if j['client_id'] == cid]
        axes[0].scatter([j['sd_receive_complete_s'] for j in group], [cid] * len(group),
                        marker='^', s=23, color=ORANGE if cid in slow else BLUE, edgecolors='none')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='^', linestyle='none', color=BLUE, label='Fast: full payload received'),
               Line2D([], [], marker='^', linestyle='none', color=ORANGE, label='Slow: full payload received')]
    axes[0].legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 1.2), ncol=2, fontsize=9, frameon=False)
    axes[0].set(yticks=cid_rows, yticklabels=[f'C{cid}' for cid in cid_rows], ylabel='Client')
    for group_name, cids, color, ypos in [('Fast', set(cid_rows) - slow, BLUE, .96), ('Slow', slow, ORANGE, .84)]:
        arrivals = [j['sd_receive_complete_s'] for j in own if j['client_id'] in cids]
        if arrivals:
            stamp = max(arrivals)
            axes[0].axvline(stamp, color=color, alpha=.55, linestyle='--', linewidth=.9)
            axes[0].text(.99, ypos, f'Last {group_name} receipt: {stamp:.3f} s', color=color,
                         ha='right', va='top', transform=axes[0].transAxes, fontsize=9,
                         bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 2})
    for job in own:
        axes[1].broken_barh([(job['server_start_s'], job['server_end_s'] - job['server_start_s'])],
                            (.2, .6), facecolors=ORANGE if job['client_id'] in slow else BLUE, linewidth=0)
    axes[1].set(ylim=(0, 1), yticks=[.5], yticklabels=['Shared server'], ylabel='Service')
    _step(axes[2], profile['receipt_to_service'], 'Full receipt → service start', BLUE, linewidth=1.3)
    if profile['actual_fifo']['status'] == 'measured':
        _step(axes[2], profile['actual_fifo'], 'Actual enqueue → dequeue', '#444444', linewidth=1, linestyle='--')
    else:
        axes[2].text(.01, .95, 'Internal FIFO: ' + profile['actual_fifo']['status'].replace('_', ' '),
                     va='top', transform=axes[2].transAxes, fontsize=8, color='#555555')
    axes[2].set(ylabel='Waiting jobs', xlabel='Time from observation-window origin (s)' if scope != 'drained_rounds' else 'Time from round start (s)',
                ylim=(0, max(1, profile['receipt_to_service']['peak']) * 1.25))
    axes[2].legend(loc='upper right', fontsize=8, frameon=False)
    axes[2].set_xlim(0, profile['receipt_to_service']['horizon_s'] or 1)
    from matplotlib.ticker import MaxNLocator
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        _style(ax)
    unit = 'Observation window' if scope != 'drained_rounds' else 'Round'
    fig.suptitle(f"{label} | {unit} {representative['round']}: nearest median training duration\n"
                 f"Recorded training duration {representative['training_wall_s_debug_only']:.3f} s; service bars show actual server occupancy", fontsize=12)
    return fig


def _snapshot_plot(plt, snapshot, profile, slow, label, scope):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9),
                             gridspec_kw={'height_ratios': [1.4, 3, 1.5]}, layout='constrained')
    if snapshot is None:
        for ax in axes:
            _empty(ax, 'No recorded job events')
        fig.suptitle(label + ' | Maximum queue snapshot unavailable')
        return fig
    from matplotlib.patches import Rectangle
    top, bars, queue = axes
    top.set_axis_off()
    processing, waiting = snapshot['processing_jobs'], snapshot['waiting_jobs']
    primary = snapshot['queue_definition']
    top.text(.01, .98, f"At {snapshot['time_s']:.6f} s: {len(processing)} processing; {len(waiting)} waiting",
             transform=top.transAxes, va='top', weight='bold', fontsize=11)
    top.text(.01, .72, 'Actual service', transform=top.transAxes, fontsize=9)
    if processing:
        top.text(.01, .32, '\n'.join(_label(j) for j in processing), transform=top.transAxes,
                 va='center', fontsize=10, bbox={'boxstyle': 'round,pad=.5', 'facecolor': '#E9F2F7', 'edgecolor': BLUE})
    else:
        top.text(.01, .35, 'No job in service', transform=top.transAxes, fontsize=9)
    title = 'Actual FIFO order (head → tail)' if primary == 'actual_fifo' else 'Received, awaiting service (internal FIFO unmeasured)'
    top.text(.27, .72, title, transform=top.transAxes, fontsize=9)
    if waiting:
        ncols = min(8, len(waiting))
        nrows = math.ceil(len(waiting) / ncols)
        height = min(.4, .53 / nrows)
        for index, job in enumerate(waiting):
            x = .27 + (index % ncols) * (.72 / ncols)
            y = .56 - (index // ncols + 1) * height
            color = ORANGE if job['client_id'] in slow else BLUE
            top.add_patch(Rectangle((x, y), .67 / ncols, height * .9, transform=top.transAxes,
                                    facecolor='white', edgecolor=color, linewidth=1.2))
            top.text(x + .335 / ncols, y + height * .45, f'{index + 1}\n{_label(job)}',
                     ha='center', va='center', fontsize=8 if nrows <= 3 else 6, transform=top.transAxes)
    else:
        top.text(.27, .35, 'No waiting jobs; zero-length waits do not form a peak', transform=top.transAxes, fontsize=9)
    selected = processing + waiting
    if not selected:
        for ax in (bars, queue):
            _empty(ax, 'No positive-length service or wait interval at this timestamp')
        return fig
    for index, job in enumerate(selected):
        receipt, start, end = (job[k] for k in ('sd_receive_complete_s', 'server_start_s', 'server_end_s'))
        bars.broken_barh([(receipt, start - receipt)], (index - .32, .64), facecolors=GRAY, alpha=.6)
        bars.broken_barh([(start, end - start)], (index - .32, .64),
                        facecolors=ORANGE if job['client_id'] in slow else BLUE)
    bars.set(yticks=range(len(selected)),
             yticklabels=[('Processing: ' if i < len(processing) else f'Waiting {i - len(processing) + 1}: ') + _label(j)
                          for i, j in enumerate(selected)], ylabel='Observed jobs')
    bars.invert_yaxis()
    from matplotlib.patches import Patch
    bars.legend(handles=[Patch(facecolor=GRAY, alpha=.6, label='Full receipt → service start'),
                         Patch(facecolor=BLUE, label='Fast service'), Patch(facecolor=ORANGE, label='Slow service')],
                loc='upper right', ncol=3, fontsize=8, frameon=False)
    _step(queue, profile['receipt_to_service'], 'Full receipt → service start', BLUE, linewidth=1.4)
    if profile['actual_fifo']['status'] == 'measured':
        _step(queue, profile['actual_fifo'], 'Actual enqueue → dequeue', '#444444', linewidth=1.1, linestyle='--')
    else:
        queue.text(.01, .93, 'Internal FIFO: ' + profile['actual_fifo']['status'].replace('_', ' '),
                   transform=queue.transAxes, va='top', fontsize=9)
    low = min(j['sd_receive_complete_s'] for j in selected)
    high = max(j['server_end_s'] for j in selected)
    pad = max((high - low) * .05, .001)
    for ax in (bars, queue):
        ax.set_xlim(max(0, low - pad), high + pad)
        ax.axvline(snapshot['time_s'], color='#CC3333', linestyle='--', linewidth=1.1)
        _style(ax)
    queue.set(ylabel='Waiting jobs', xlabel='Time from observation-window origin (s)' if scope != 'drained_rounds' else 'Time from round start (s)',
              ylim=(0, max(1, profile['receipt_to_service']['peak']) * 1.3))
    from matplotlib.ticker import MaxNLocator
    queue.yaxis.set_major_locator(MaxNLocator(integer=True))
    queue.legend(loc='upper right', fontsize=8, frameon=False)
    unit = 'Observation window' if scope != 'drained_rounds' else 'Round'
    fig.suptitle(f"{label} | Global maximum waiting queue: {snapshot['peak_waiting_jobs']} jobs\n"
                 f"{unit} {snapshot['round']}; snapshot uses {primary.replace('_', ' ')} intervals", fontsize=12)
    return fig


def _service_label(job):
    return str(job.get('service_batch_id', job.get('service_id', job.get('job_id', '?'))))


def _service_color(job, slow):
    clients = {o['client_id'] for o in job.get('origins', [])}
    if not clients or (clients & slow and clients - slow):
        return '#8064A2'
    return ORANGE if clients <= slow else BLUE


def _sample_timeline(plt, representative, own, arrivals, profile, slow, label, trace):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.8), sharex=True,
        gridspec_kw={'height_ratios': [2.4, 1, 1.3]}, layout='constrained')
    if representative is None or profile is None:
        for ax in axes:
            _empty(ax, 'No completed observation-window measurements')
        return fig
    clients = sorted({j['client_id'] for j in arrivals})
    for cid in clients:
        stamps = [j['sd_receive_complete_s'] for j in arrivals if j['client_id'] == cid]
        axes[0].scatter(stamps, [cid] * len(stamps), marker='^', s=23,
                        color=ORANGE if cid in slow else BLUE, edgecolors='none')
    axes[0].set(yticks=clients, yticklabels=[f'C{cid}' for cid in clients], ylabel='Client: wire receipt')
    for name, condition, color, ypos in [('Fast', lambda c: c not in slow, BLUE, .96),
                                        ('Slow', lambda c: c in slow, ORANGE, .84)]:
        stamps = [j['sd_receive_complete_s'] for j in arrivals if condition(j['client_id'])]
        if stamps:
            stamp = max(stamps)
            axes[0].axvline(stamp, color=color, linestyle='--', alpha=.5)
            axes[0].text(.99, ypos, f'Last {name} wire receipt: {stamp:.3f} s',
                         color=color, ha='right', va='top', transform=axes[0].transAxes,
                         bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85}, fontsize=9)
    for job in own:
        axes[1].broken_barh([(job['server_start_s'], job['server_end_s'] - job['server_start_s'])],
                            (.2, .6), facecolors=_service_color(job, slow), linewidth=0)
    axes[1].set(ylim=(0, 1), yticks=[.5], yticklabels=['Service chunks'])
    _step(axes[2], profile['sample_buffer'], 'Measured sample buffer (excludes service)', BLUE, linewidth=1.3)
    axes[2].set(ylabel=trace['unit'], xlabel='Time from observation-window origin (s)',
                xlim=(0, profile['sample_buffer']['horizon_s'] or 1))
    axes[2].legend(loc='upper right', fontsize=8, frameon=False)
    for ax in axes:
        _style(ax)
    fig.suptitle(f"{label} | Observation window {representative['round']}: nearest median training duration\n"
                 f"{trace['discipline'].replace('_', ' ')}; full wire arrivals and actual service chunks are separate; no drained barrier", fontsize=11)
    return fig


def _sample_snapshot_plot(plt, snapshot, own, profile, slow, label):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5),
        gridspec_kw={'height_ratios': [1.4, 2.8, 1.5]}, layout='constrained')
    if snapshot is None:
        for ax in axes:
            _empty(ax, 'No recorded sample-buffer intervals')
        return fig
    top, services, queue = axes
    top.set_axis_off()
    counts = snapshot['buffered_samples_by_client']
    top.text(.01, .95, f"At {snapshot['time_s']:.6f} s: {snapshot['peak_depth']} buffered SD samples; "
             f"{len(snapshot['processing_jobs'])} chunk(s) in service", va='top', weight='bold', transform=top.transAxes)
    top.text(.01, .65, 'Buffer composition by client; counter scheduler, no FIFO job order', transform=top.transAxes, fontsize=9)
    from matplotlib.patches import Rectangle
    n = max(1, len(counts))
    for index, (cid, count) in enumerate(sorted(counts.items(), key=lambda item: int(item[0]))):
        x, width = .01 + index * .98 / n, .93 / n
        color = ORANGE if int(cid) in slow else BLUE
        top.add_patch(Rectangle((x, .06), width, .4, transform=top.transAxes,
                                facecolor='white', edgecolor=color, linewidth=1.3))
        top.text(x + width / 2, .26, f'C{cid}\n{count} samples', ha='center', va='center',
                 transform=top.transAxes, fontsize=9)
    if not counts:
        top.text(.01, .25, 'Buffer empty' if snapshot['peak_depth'] == 0 else 'Per-client buffer composition unmeasured',
                 transform=top.transAxes, fontsize=10)
    # Counter scheduling slices/combines frames: per-job gray waits would be
    # fabricated. Show nearby measured chunks and their true origin counts.
    nearby = sorted(sorted(own, key=lambda j: (abs(j['server_start_s'] - snapshot['time_s']),
                                              j['server_start_s']))[:8], key=lambda j: j['server_start_s'])
    for index, job in enumerate(nearby):
        services.broken_barh([(job['server_start_s'], job['server_end_s'] - job['server_start_s'])],
                            (index - .3, .6), facecolors=_service_color(job, slow))
    services.set(yticks=range(len(nearby)),
        yticklabels=[_service_label(j) + ': ' + ', '.join(f"C{o['client_id']}={o['samples']}" for o in j.get('origins', []))
                     for j in nearby], ylabel='Actual service chunks')
    services.invert_yaxis()
    services.set_title('Nearest 8 observed chunks; frame-to-chunk wait pairing is unmeasured', fontsize=9)
    if not nearby:
        _empty(services, 'No service chunks observed in this window')
    _step(queue, profile['sample_buffer'], 'Measured buffered samples (service excluded)', BLUE, linewidth=1.4)
    interval = snapshot['peak_interval']
    low = min([interval['start']] + [j['server_start_s'] for j in nearby])
    high = max([interval['end']] + [j['server_end_s'] for j in nearby])
    pad = max((high - low) * .05, .001)
    for ax in (services, queue):
        ax.set_xlim(max(0, low - pad), high + pad)
        ax.axvline(snapshot['time_s'], color='#CC3333', linestyle='--', linewidth=1.1)
        _style(ax)
    queue.set(ylabel=snapshot['queue_unit'], xlabel='Time from observation-window origin (s)')
    queue.legend(fontsize=8, frameon=False, loc='upper right')
    fig.suptitle(f"{label} | Global maximum sample buffer: {snapshot['peak_depth']} {snapshot['queue_unit']}\n"
                 f"Observation window {snapshot['round']}; {snapshot['queue_definition'].replace('_', ' ')}; observed boundary can retain pending samples", fontsize=11)
    return fig


def render_standard_four(run_dir, rounds, jobs, *, slow_client_ids=(), method_label=None,
                         event_scope='drained_rounds', arrival_jobs=None, queue_trace=None):
    """Save four PNG/PDF pairs and a JSON manifest; never mutate input events.

    ``asynchronous_observation_windows`` labels an adapter's windows explicitly;
    it does not imply that clients or server drained at their boundaries.
    The manifest records interval statistics and the actual snapshot members.
    """
    if event_scope not in ('drained_rounds', 'asynchronous_observation_windows'):
        raise ValueError('unsupported event_scope')
    rounds, jobs = list(rounds), list(jobs)
    if len({r['round'] for r in rounds}) != len(rounds):
        raise ValueError('duplicate round metrics')
    sample_mode = queue_trace is not None
    if sample_mode:
        if arrival_jobs is None:
            raise ValueError('sample buffer plots need separate full wire arrival_jobs')
        arrivals = list(arrival_jobs)
        by_round, arrival_by_round, profiles = _sample_trace_profiles(jobs, arrivals, queue_trace)
        if any(r['round'] not in by_round for r in rounds):
            raise ValueError('completed observation window absent from sample queue trace')
    else:
        if arrival_jobs is not None:
            raise ValueError('separate arrival_jobs requires a measured sample queue trace')
        by_round, profiles = _round_profiles(rounds, jobs)
        arrival_by_round = by_round
    representative = select_representative_round(rounds)
    snapshot = _sample_snapshot(by_round, profiles, queue_trace) if sample_mode else _maximum_snapshot(by_round, profiles)
    profile_map = {p['round']: p for p in profiles}
    slow = set(slow_client_ids)
    label = str(method_label or Path(run_dir).name)
    representative_summary = None
    if representative is not None:
        own = arrival_by_round[representative['round']]
        fast_receipts = [j['sd_receive_complete_s'] for j in own if j['client_id'] not in slow]
        slow_receipts = [j['sd_receive_complete_s'] for j in own if j['client_id'] in slow]
        representative_summary = {'round': representative['round'],
            'training_duration_s': representative['training_wall_s_debug_only'],
            'median_training_duration_s': statistics.median(r['training_wall_s_debug_only'] for r in rounds),
            'selection': 'closest_to_median_training_duration_then_round_ascending',
            'last_fast_receipt_s': max(fast_receipts, default=None),
            'last_slow_receipt_s': max(slow_receipts, default=None)}
    output = Path(run_dir) / 'standard_plots'
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    artifacts = {}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.titlesize': 12, 'axes.labelsize': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 180}):
        figures = [lambda: _accuracy_plot(plt, rounds, label, False, event_scope),
                   lambda: _accuracy_plot(plt, rounds, label, True, event_scope),
                   lambda: _timeline(plt, representative,
                       by_round[representative['round']] if representative else [],
                       profile_map[representative['round']] if representative else None, slow, label, event_scope),
                   lambda: _snapshot_plot(plt, snapshot, profile_map[snapshot['round']] if snapshot else None,
                                          slow, label, event_scope)]
        if sample_mode:
            figures[2] = lambda: _sample_timeline(plt, representative,
                by_round[representative['round']] if representative else [],
                arrival_by_round[representative['round']] if representative else [],
                profile_map[representative['round']] if representative else None, slow, label, queue_trace)
            figures[3] = lambda: _sample_snapshot_plot(plt, snapshot,
                by_round[snapshot['round']] if snapshot else [],
                profile_map[snapshot['round']] if snapshot else None, slow, label)
        for name, build in zip(PLOT_NAMES, figures):
            fig = build()
            try:
                artifacts[name] = {}
                for extension in ('png', 'pdf'):
                    path = output / f'{name}.{extension}'
                    fig.savefig(path)
                    artifacts[name][extension] = {'path': str(path.relative_to(Path(run_dir))),
                        'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            finally:
                plt.close(fig)
    manifest = {'schema': 'na_sfl_standard_four_v1', 'method_label': label, 'event_scope': event_scope,
                'time_origin': 'per_round' if event_scope == 'drained_rounds' else 'per_observation_window',
                'queue_interval_convention': 'half-open; simultaneous events coalesced; excludes in-flight and processing',
                'round_count': len(rounds), 'job_count': len(jobs),
                'representative_round': representative_summary, 'maximum_queue_snapshot': snapshot,
                'queue_by_round': profiles, 'artifacts': artifacts}
    if sample_mode:
        manifest.update(queue_unit=queue_trace['unit'], queue_discipline=queue_trace['discipline'],
                        wire_arrival_count=len(arrivals), observation_window_count=len(profiles))
    (output / 'four_plot_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest
