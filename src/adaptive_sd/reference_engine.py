"""Deterministic, timing-only FCFS simulation; standard library only.

Times are seconds and link rates are decimal Mbit/s. ``upload_end`` and
``download_end`` include one-way propagation; ``*_serialization_end`` release
the corresponding per-client link resource earlier. No actual clock, tensor,
model, learning, packet transport or device is involved.
"""
from dataclasses import asdict, dataclass
import heapq
import math
from numbers import Integral, Real


@dataclass(frozen=True)
class JobSpec:
    client_id: int
    batch_id: int
    samples: int
    proto_count: int
    client_type: str
    forward_s: float
    backward_s: float
    optimizer_s: float
    server_s: float
    upload_bytes: int
    download_bytes: int
    uplink_mbps: float
    downlink_mbps: float
    propagation_s: float = .005
    upload_fixed_s: float = 0.
    download_fixed_s: float = 0.
    uplink_tail_s: float = 0.
    downlink_tail_s: float = 0.


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(name + ' must be an integer >= ' + str(minimum))


def _number(value, name, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(name + ' must be finite and ' + ('positive' if positive else 'nonnegative'))


def _validate(specs, algorithm, round_id):
    if algorithm not in ('v5', 'v6'):
        raise ValueError('algorithm must be v5 or v6')
    _integer(round_id, 'round_id', 1)
    clients = {}
    for spec in specs:
        if not isinstance(spec, JobSpec):
            raise ValueError('job_specs must contain JobSpec instances')
        for name in ('client_id', 'batch_id', 'proto_count', 'upload_bytes', 'download_bytes'):
            _integer(getattr(spec, name), name)
        _integer(spec.samples, 'samples', 1)
        if spec.proto_count > spec.samples:
            raise ValueError('proto_count must not exceed samples')
        if spec.client_type not in ('fast', 'slow'):
            raise ValueError('client_type must be fast or slow')
        for name in ('forward_s', 'backward_s', 'optimizer_s', 'server_s', 'propagation_s',
                     'upload_fixed_s','download_fixed_s','uplink_tail_s','downlink_tail_s'):
            _number(getattr(spec, name), name)
        for name in ('uplink_mbps', 'downlink_mbps'):
            _number(getattr(spec, name), name, positive=True)
        clients.setdefault(spec.client_id, []).append(spec)
    for rows in clients.values():
        rows.sort(key=lambda spec: spec.batch_id)
        if [spec.batch_id for spec in rows] != list(range(len(rows))):
            raise ValueError('each client requires unique contiguous batch IDs starting at zero')
        if len({spec.client_type for spec in rows}) != 1:
            raise ValueError('client_type must remain constant within a client')
    return dict(sorted(clients.items()))


def _union(intervals):
    result = []
    for start, end in sorted((a, b) for a, b in intervals if b > a):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def _difference(intervals, removed):
    """Union of intervals minus a union, retaining half-open intervals."""
    result = []
    removed = _union(removed)
    for start, end in _union(intervals):
        cursor = start
        for left, right in removed:
            if right <= cursor:
                continue
            if left >= end:
                break
            if left > cursor:
                result.append((cursor, min(left, end)))
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def _length(intervals):
    return math.fsum(end - start for start, end in intervals)


def _overlap(first, second):
    return _length(_union(first)) - _length(_difference(first, second))


def _queue_segments(jobs, horizon):
    """Right-continuous queue after all same-time dispatches have settled.

    Integrating [full receipt, service start) excludes active transmission and
    active service. Aggregating ties prevents a phantom extra waiting job when
    an idle server immediately starts service. Zero-time service adds no queue.
    """
    deltas = {0.: 0, horizon: 0}
    for row in jobs:
        arrival, start = row['server_queue_arrival'], row['server_processing_start']
        deltas[arrival] = deltas.get(arrival, 0) + 1
        deltas[start] = deltas.get(start, 0) - 1
    times, depth, segments = sorted(deltas), 0, []
    for index, start in enumerate(times):
        depth += deltas[start]
        if depth < 0:
            raise RuntimeError('negative settled queue depth')
        if index + 1 == len(times):
            break
        end = times[index + 1]
        if end <= start:
            continue
        if segments and segments[-1]['depth'] == depth:
            segments[-1]['end'] = end
        else:
            segments.append(dict(start=start, end=end, depth=depth))
    if depth:
        raise RuntimeError('undrained server queue')
    return segments


def simulate_round(job_specs, algorithm, round_id=1, *, executor=None):
    """Simulate one drained round with one shared nonblocking FCFS server.

    v5 reserves one graph; v6 reserves up to two sequential forwards at a fixed
    client version, consumes available gradients after *all* group forwards,
    scales each by 1/group_size and performs one optimizer step. Its optimizer
    duration is the canonical final batch's ``optimizer_s``; real model costs
    normally give the same optimizer duration for every batch of a client.

    Heap order is (time, priority, client, batch, sequence). Priorities are
    server completion=0, full UL receipt=10, full DL receipt=20, forward end=30,
    backward end=40, optimizer end=50, server dispatch=100. Thus every same-time
    arrival settles before dispatch, including zero-duration generated events.
    FCFS ties break by (client_id, batch_id). Links serialize independently for
    each client/direction and are released at last-bit send, before propagation.

    Client wait metrics are disjoint idle intervals: compute has first claim,
    then the union of forward-end to UL-full-receipt intervals, then the union
    of UL-full-receipt to DL-full-receipt intervals, then round-end waiting.
    Raw interval unions are also reported; overlapping v6 waits are not added.
    """
    specs = list(job_specs)
    clients = _validate(specs, algorithm, round_id)
    width = 1 if algorithm == 'v5' else 2
    events, waiting, jobs, state = [], [], {}, {}
    serial, server_version, server_busy = 0, 0, False
    priorities = dict(server_done=0, arrival=10, gradient=20, forward_done=30,
                      backward_done=40, optimizer_done=50, dispatch=100)

    def push(when, kind, cid=-1, bid=-1):
        nonlocal serial
        if not math.isfinite(when):
            raise ValueError('derived event time is not finite')
        serial += 1
        heapq.heappush(events, (when, priorities[kind], cid, bid, serial, kind))

    def forward(cid, bid, now):
        current, row = state[cid], jobs[cid, bid]
        current['busy'] = True
        current['inflight'] += 1
        current['max_inflight'] = max(current['max_inflight'], current['inflight'])
        row['client_forward_start'] = now
        row['client_forward_end'] = now + row['forward_s']
        if executor is not None:
            executor.forward(row)
        push(row['client_forward_end'], 'forward_done', cid, bid)

    def begin_group(cid, now):
        current = state[cid]
        start = current['offset']
        current['group'] = list(range(start, min(start + width, len(clients[cid]))))
        current['forwards_done'], current['backwards_done'] = 0, set()
        current['ready'] = {}
        if executor is not None:
            executor.begin_group([jobs[cid, bid] for bid in current['group']], now)
        forward(cid, start, now)

    def backward_if_ready(cid, now):
        current = state[cid]
        if (current['busy'] or current['forwards_done'] != len(current['group'])
                or not current['ready']):
            return
        bid = min(current['ready'], key=lambda b: (current['ready'][b], b))
        del current['ready'][bid]
        row = jobs[cid, bid]
        current['busy'] = True
        row['client_backward_start'] = now
        row['client_backward_end'] = now + row['backward_s']
        if executor is not None:
            executor.backward(row)
        push(row['client_backward_end'], 'backward_done', cid, bid)

    for cid, rows in clients.items():
        state[cid] = dict(offset=0, group=[], busy=False, ready={}, ul_free=0.,
                          dl_free=0., completion=None, inflight=0, max_inflight=0,
                          optimizer_intervals=[])
        for spec in rows:
            group_start = spec.batch_id // width * width
            group_size = min(width, len(rows) - group_start)
            version = spec.batch_id // width
            jobs[cid, spec.batch_id] = dict(asdict(spec), round_id=round_id,
                job_id=f'r{round_id}:c{cid}:b{spec.batch_id}', group_id=version,
                group_size=group_size, gradient_scale=1. / group_size,
                client_model_version=version, client_version_before=version,
                client_version_after=version + 1, client_optimizer_executed=False)
        begin_group(cid, 0.)

    while events:
        now, _, cid, bid, _, kind = heapq.heappop(events)
        if kind == 'dispatch':
            if server_busy or not waiting:
                continue
            _, cid, bid = heapq.heappop(waiting)
            row = jobs[cid, bid]
            server_busy = True
            row['server_processing_start'] = now
            row['server_processing_end'] = now + row['server_s']
            row['server_queue_wait'] = now - row['server_queue_arrival']
            row['server_version_before'] = server_version
            row['server_version_after'] = server_version + 1
            if executor is not None:
                executor.server(row)
            server_version += 1
            push(row['server_processing_end'], 'server_done', cid, bid)
            continue
        current, row = state[cid], jobs[cid, bid]
        if kind == 'forward_done':
            current['busy'] = False
            # Reserve only serialization; propagation never holds the Sender.
            start = max(now, current['ul_free'])
            end = start + row['upload_bytes'] * 8. / (row['uplink_mbps'] * 1e6) + row['upload_fixed_s']
            current['ul_free'] = end
            row.update(upload_start=start, upload_serialization_end=end,
                       upload_end=end + row['propagation_s'] + row['uplink_tail_s'],
                       upload_receipt=end + row['propagation_s'] + row['uplink_tail_s'],
                       server_queue_arrival=end + row['propagation_s'] + row['uplink_tail_s'])
            push(row['server_queue_arrival'], 'arrival', cid, bid)
            current['forwards_done'] += 1
            if current['forwards_done'] < len(current['group']):
                forward(cid, current['group'][current['forwards_done']], now)
            else:
                backward_if_ready(cid, now)
        elif kind == 'arrival':
            heapq.heappush(waiting, (now, cid, bid))
            push(now, 'dispatch')
        elif kind == 'server_done':
            server_busy = False
            start = max(now, current['dl_free'])
            end = start + row['download_bytes'] * 8. / (row['downlink_mbps'] * 1e6) + row['download_fixed_s']
            current['dl_free'] = end
            row.update(download_start=start, download_serialization_end=end,
                       download_end=end + row['propagation_s'] + row['downlink_tail_s'],
                       download_receipt=end + row['propagation_s'] + row['downlink_tail_s'])
            push(row['download_end'], 'gradient', cid, bid)
            push(now, 'dispatch')
        elif kind == 'gradient':
            current['ready'][bid] = now
            backward_if_ready(cid, now)
        elif kind == 'backward_done':
            current['busy'] = False
            current['inflight'] -= 1
            current['backwards_done'].add(bid)
            if len(current['backwards_done']) == len(current['group']):
                optimizer_end = now + jobs[cid, current['group'][-1]]['optimizer_s']
                current['busy'] = True
                current['optimizer_intervals'].append((now, optimizer_end))
                row['client_optimizer_executed'] = True
                for member in current['group']:
                    jobs[cid, member].update(client_optimizer_start=now,
                        client_optimizer_end=optimizer_end, step_owner_batch_id=bid)
                if executor is not None:
                    executor.optimizer([jobs[cid, member] for member in current['group']], now)
                push(optimizer_end, 'optimizer_done', cid, bid)
            else:
                backward_if_ready(cid, now)
        elif kind == 'optimizer_done':
            current['busy'] = False
            current['offset'] += len(current['group'])
            if current['offset'] < len(clients[cid]):
                begin_group(cid, now)
            else:
                current['completion'] = now

    rows = [jobs[key] for key in sorted(jobs)]
    if server_busy or waiting or any(s['completion'] is None or s['inflight'] or s['ready']
                                    for s in state.values()):
        raise RuntimeError('round failed to drain')
    horizon = max((s['completion'] for s in state.values()), default=0.)
    segments = _queue_segments(rows, horizon)
    client_rows = []
    for cid, current in state.items():
        member_rows = [jobs[cid, spec.batch_id] for spec in clients[cid]]
        forwards = [(r['client_forward_start'], r['client_forward_end']) for r in member_rows]
        backwards = [(r['client_backward_start'], r['client_backward_end']) for r in member_rows]
        optimizers = current['optimizer_intervals']
        compute = _union(forwards + backwards + optimizers)
        uploads = [(r['upload_start'], r['upload_serialization_end']) for r in member_rows]
        raw_upload = _union([(r['client_forward_end'], r['upload_end']) for r in member_rows])
        raw_gradient = _union([(r['upload_end'], r['download_end']) for r in member_rows])
        upload_wait = _difference(raw_upload, compute)
        gradient_wait = _difference(raw_gradient, compute + upload_wait)
        completion = current['completion']
        end_wait = horizon - completion
        busy = _length(compute)
        idle = horizon - busy
        if not math.isclose(_length(upload_wait) + _length(gradient_wait) + end_wait,
                            idle, rel_tol=1e-9, abs_tol=1e-10):
            raise RuntimeError('client idle interval partition is incomplete')
        client_rows.append(dict(client_id=cid, client_type=member_rows[0]['client_type'],
            completion_time=completion, round_completion_time=completion,
            batch_count=len(member_rows), client_updates=len(optimizers),
            max_inflight=current['max_inflight'],
            client_forward_busy=_length(forwards), client_backward_busy=_length(backwards),
            client_optimizer_busy=_length(optimizers), client_compute_busy=busy,
            client_upload_wait=_length(upload_wait), client_gradient_wait=_length(gradient_wait),
            client_round_end_wait=end_wait, client_compute_idle=idle,
            client_compute_idle_percent=100. * idle / horizon if horizon else 0.,
            client_upload_wait_raw=_length(raw_upload), client_gradient_wait_raw=_length(raw_gradient),
            forward_upload_overlap_seconds=max(0., _overlap(forwards, uploads)),
            compute_intervals=compute, upload_wait_intervals=upload_wait,
            gradient_wait_intervals=gradient_wait,
            round_end_wait_intervals=[(completion, horizon)] if horizon > completion else []))
    server_work = math.fsum(r['server_s'] for r in rows)
    area = math.fsum((s['end'] - s['start']) * s['depth'] for s in segments)
    empty = math.fsum(s['end'] - s['start'] for s in segments if s['depth'] == 0)
    shallow = math.fsum(s['end'] - s['start'] for s in segments if s['depth'] <= 1)
    total_wait = math.fsum(r['server_queue_wait'] for r in rows)
    metrics = dict(round_train_time=horizon, client_count=len(clients), job_count=len(rows),
        sample_visits=sum(r['samples'] for r in rows), server_updates=len(rows),
        client_updates=sum(c['client_updates'] for c in client_rows),
        total_ul_bytes=sum(r['upload_bytes'] for r in rows),
        total_dl_bytes=sum(r['download_bytes'] for r in rows),
        server_busy_seconds=server_work, server_idle_seconds=max(0., horizon - server_work),
        server_idle_percent=100. * max(0., horizon - server_work) / horizon if horizon else 0.,
        server_utilization=server_work / horizon if horizon else 0.,
        queue_max_depth=max((s['depth'] for s in segments), default=0), queue_area=area,
        queue_time_weighted_average=area / horizon if horizon else 0.,
        queue_mean_depth=area / horizon if horizon else 0.,
        queue_empty_time_ratio=empty / horizon if horizon else 1.,
        queue_0_or_1_time_ratio=shallow / horizon if horizon else 1.,
        total_queue_wait=total_wait, mean_queue_wait_per_job=total_wait / len(rows) if rows else 0.,
        max_queue_wait=max((r['server_queue_wait'] for r in rows), default=0.),
        max_inflight=max((c['max_inflight'] for c in client_rows), default=0),
        forward_upload_overlap_seconds=math.fsum(c['forward_upload_overlap_seconds'] for c in client_rows))
    for client_type in ('fast', 'slow'):
        members = [c for c in client_rows if c['client_type'] == client_type]
        metrics[client_type + '_completion_time'] = (
            math.fsum(c['completion_time'] for c in members) / len(members) if members else None)
        metrics[client_type + '_last_completion_time'] = (
            max(c['completion_time'] for c in members) if members else None)
        metrics[client_type + '_client_idle_percent'] = (
            math.fsum(c['client_compute_idle_percent'] for c in members) / len(members) if members else None)
    for field, suffix in [('completion_time', 'completion_gap'), ('last_completion_time', 'last_completion_gap')]:
        fast, slow = metrics['fast_' + field], metrics['slow_' + field]
        metrics['fast_slow_' + suffix] = slow - fast if fast is not None and slow is not None else None
    return dict(algorithm=algorithm, round_id=round_id, jobs=rows, clients=client_rows,
                metrics=metrics, queue_segments=segments)
