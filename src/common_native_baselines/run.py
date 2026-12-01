"""Public learning functions in GPU0's matched environment, on physical GPU1."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time
import traceback
from types import SimpleNamespace

from common import (B, ENV, GPU, admit, frozen, original, protected, public_functions,
                    read, require_cuda, save)


def digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        array = value.detach().cpu().contiguous().numpy()
        h.update(key.encode() + str(array.dtype).encode() + str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def source_method(relative, owner, name, namespace):
    path = ENV / relative
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == owner)
    node = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == name)
    scope = dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


def input_source(data, cap):
    import numpy as np
    import torch
    from data.data import build_loader
    namespace = dict(np=np, torch=torch, build_loader=build_loader)
    batches = source_method('utils/na_sfl_train.py', 'NASFLTrainer', '_client_batches', namespace)
    seed = source_method('utils/sflv2.py', 'SFLV2Trainer', '_seed', {})
    owner = SimpleNamespace(args=dict(seed=42, augmentation=True, local_epochs=1,
                         batch_size=128, max_batches_per_client=cap), augmentation_lock=threading.Lock())
    owner._seed = lambda *parts: seed(owner, *parts)
    partition = read(B / 'inputs/partition.json')['ids']
    return lambda cid, rid: batches(owner, data[0], data[1], partition[cid], rid, cid)


def sgd(model, method, lr):
    import torch
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0. if method == 'MergeSFL' else .9,
                           nesterov=method == 'HSFL', weight_decay=0. if method == 'MergeSFL' else .0001)


def models(method, device):
    import torch
    from models.model import FullModel, ClientModel, ServerModel, load_matching_state
    torch.manual_seed(42)
    full = FullModel('resnet18_cifar').to(device)
    state = full.state_dict()
    clients = [ClientModel('resnet18_cifar', 2).to(device) for _ in range(10)]
    servers = [ServerModel('resnet18_cifar', 2).to(device) for _ in range(1 if method == 'MergeSFL' else 10)]
    for m in clients + servers:
        load_matching_state(m, state)
    initial = {'client': digest(clients[0]), 'server': digest(servers[0])}
    target = read(B / 'inputs/gpu0_initial_model_hashes.json')['base']
    assert all(initial[k] == target[k] for k in initial), 'GPU0 initial state mismatch'
    return full, clients, servers, initial


def evaluate(full, data, device):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from data.data import build_loader
    full.eval()
    correct = seen = 0
    loss = 0.
    loader = build_loader(data[2], data[3], np.arange(len(data[3])), 250, False, 0,
                          torch.Generator().manual_seed(42))
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            z = full(x)
            if not torch.isfinite(z).all(): raise ArithmeticError('nonfinite Test logits')
            correct += int((z.argmax(1) == y).sum())
            loss += float(F.cross_entropy(z, y, reduction='sum'))
            seen += len(y)
    assert seen == 10000
    return correct * 100 / seen, loss / seen


def simulate_step(system, method, finish, sizes, index, rid, selected):
    """Advance the actual method's barrier/private-share dependencies online."""
    c = system['client_forward_flops_per_sample']
    s = system['server_forward_flops_per_sample']
    cp, sp = system['client_params'], system['server_params']
    backward = system['backward_multiplier']
    optimizer = 2. if method == 'MergeSFL' else 8.
    propagation = system['propagation_s']
    arrivals = {}
    for cid in selected:
        n = sizes[cid]
        rate = system['links'][cid]
        forward = n * c / (system['client_tflops'][cid] * 1e12)
        arrivals[cid] = finish[cid] + forward + n * (131072 + 8) * 8 / (rate['ul_mbps'] * 1e6) + propagation
    if method == 'MergeSFL':
        start = max(arrivals.values())
        end = start + ((1 + backward) * sum(sizes.values()) * s + optimizer * sp) / (system['server_tflops'] * 1e12)
    result = []
    for cid in selected:
        n = sizes[cid]
        if method == 'HSFL':
            start = arrivals[cid]
            # Public code has independent private tops, no resource solver: equal fixed shares.
            end = start + ((1 + backward) * n * s + optimizer * sp) / (system['server_tflops'] * 1e12 / 10)
        rate = system['links'][cid]
        received = end + n * 131072 * 8 / (rate['dl_mbps'] * 1e6) + propagation
        done = received + (backward * n * c + optimizer * cp) / (system['client_tflops'][cid] * 1e12)
        result.append(dict(round=rid, client_id=cid, local_batch_index=index, job_id=[rid, cid, index],
            samples=n, server_samples=n, sd_receive_complete_s=arrivals[cid], server_start_s=start,
            server_end_s=end, gradient_received_s=received, client_complete_s=done,
            sd_payload_bytes=n*(131072+8), activation_bytes=n*131072, gradient_bytes=n*131072,
            shared_service_group=[rid,index] if method == 'MergeSFL' else None,
            server_share_tflops=system['server_tflops'] if method == 'MergeSFL' else system['server_tflops']/10,
            clock='virtual FLOPs/FLOPS + bytes/Mbps', auxiliary_updated=False))
        finish[cid] = done
    return result


def aggregation_cost(system, method, clients, full):
    state = clients[0].state_dict()
    byte_count = sum(t.numel()*t.element_size() for t in state.values())
    values = state.values() if method == 'MergeSFL' else full.state_dict().values()
    floating = sum(t.numel() for t in values if t.is_floating_point())
    upload = max(byte_count*8/(link['ul_mbps']*1e6) for link in system['links'])
    broadcast = max(byte_count*8/(link['dl_mbps']*1e6) for link in system['links'])
    average = floating*19/(system['server_tflops']*1e12)
    return dict(model_upload_s=upload, model_broadcast_s=broadcast, aggregation_compute_s=average,
                model_upload_bytes=10*byte_count, model_broadcast_bytes=10*byte_count,
                total_s=upload+broadcast+average)


def plot(output, rows, jobs, method, status):
    from utils import na_sfl_standard_plots as plots
    original_plot = plots._accuracy_plot
    def accuracy(plt, rows, label, time_axis, scope):
        fig = original_plot(plt, rows, label, time_axis, scope)
        if time_axis: fig.axes[0].set_xlabel('Cumulative virtual training + aggregation time (s)')
        return fig
    plots._accuracy_plot = accuracy
    plot_rows = [dict(row, training_wall_s_debug_only=row['virtual_training_s']+row['virtual_aggregation_s'])
                 for row in rows]
    manifest = plots.render_standard_four(output, plot_rows, jobs,
        method_label=method+' | common environment | '+status)
    manifest.update(run_status=status, time_basis='virtual training + aggregation; Test/report/checkpoint excluded',
        physical_GPU1_shared=True, physical_network_reproduced=False,
        queue_scope='merge barrier available-feature wait' if method=='MergeSFL' else 'private-server fixed equal shares; no shared FIFO',
        virtual_resource_allocation='20TFLOPS shared top' if method=='MergeSFL' else '10 private servers each2TFLOPS')
    save(output/'standard_plots/four_plot_manifest.json', manifest)


def run(method, output, smoke):
    frozen(); protected()
    admission = admit()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from data.na_sfl_data import load_local_cifar10, balanced_partitions
    from models.model import load_matching_state
    device = require_cuda()
    output = Path(output)
    output.mkdir()
    save(output/'admission.json', admission)
    save(output/'device.json', dict(uuid=GPU, name=torch.cuda.get_device_name(0), device='cuda:0',
                                  single_physical_GPU=True, virtual_clients=10, MPI_ranks=0))
    rounds, cap = (2, 2) if smoke else (200, None)
    policy = read(B/'inputs/policy.json')
    save(output/'config.json', dict(method=method, rounds=rounds, smoke=smoke, policy=policy))
    data = load_local_cifar10('/workspace/HSFL/src/datasets')
    partition = read(B/'inputs/partition.json')
    generated = balanced_partitions(data[1], 10, 3000, .1, 42)
    assert [x.tolist() for x in generated] == partition['ids']
    save(output/'partition.json', partition)
    batches = input_source(data, cap)
    native = public_functions()
    full, clients, servers, initial = models(method, device)
    save(output/'initial_model_hashes.json', initial)
    optimizers = [sgd(m, method, .01) for m in clients + servers] if method == 'HSFL' else []
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=200, eta_min=.0001)
                  for o in optimizers]
    optimizer_ids = [id(o) for o in optimizers]
    system_all = read(B/'inputs/system.json')
    rows, all_jobs = [], []
    cumulative = actual = 0.
    status, error = 'running', None
    origin = time.perf_counter()
    save(output/'status.json', dict(status=status, phase='initial_test', pid=os.getpid(), completed_rounds=0))
    init_acc, init_loss = evaluate(full, data, device)
    save(output/'initial_evaluation.json', dict(test_accuracy=init_acc, test_loss=init_loss))
    np.random.seed(42); random.seed(42)
    try:
        for rid in range(1, rounds+1):
            frozen()
            save(output/'status.json', dict(status='running', round=rid, completed_rounds=len(rows), target_rounds=rounds))
            system = dict(system_all, links=system_all['round_links'][str(rid)])
            lr = max(.005, .1*.993**(rid-1)) if method=='MergeSFL' else optimizers[0].param_groups[0]['lr']
            for m in clients + servers: m.train()
            if method == 'MergeSFL':
                optimizers = [sgd(m, method, lr) for m in clients+servers]
                selected, bs = native.control(SimpleNamespace(batch_size=128), 10, clients)
                selected = [int(x) for x in selected]
                assert sorted(selected)==list(range(10)) and list(bs)==[128]*10
            else:
                selected = list(range(10))
            loaders = {cid:iter(batches(cid, rid)) for cid in selected}
            records, finish = [], dict.fromkeys(selected, 0.)
            torch.cuda.synchronize(); started = time.perf_counter()
            for bid in range(2 if smoke else 24):
                graphs, packets, metadata = {}, {}, {}
                for cid in selected:
                    index, (x,y,ids) = next(loaders[cid])
                    assert index==bid and len(y)==(56 if bid==23 else 128)
                    metadata[cid] = dict(sample_ids=ids.tolist(), labels=y.tolist(),
                        input_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
                    x,y = x.to(device),y.to(device)
                    z = clients[cid](x)
                    assert z.is_cuda and list(z.shape[1:])==[128,16,16]
                    if method=='MergeSFL':
                        graphs[cid]=z
                        packets[cid]=SimpleNamespace(config=SimpleNamespace(neighbor_paras=[z.detach(),y]))
                    else:
                        node=SimpleNamespace(server_net=servers[cid], optimizer_server=optimizers[10+cid], criterion=F.cross_entropy)
                        loss, grad, accuracy = native.hsfl_server(node,z.detach().requires_grad_(True),y)
                        if not torch.isfinite(loss): raise ArithmeticError('nonfinite HSFL loss')
                        z.backward(grad); optimizers[cid].step(); optimizers[cid].zero_grad()
                        metadata[cid].update(loss=float(loss), train_accuracy=accuracy)
                if method=='MergeSFL':
                    sizes=[len(packets[cid].config.neighbor_paras[1]) for cid in range(10)]
                    loss,_ = native.merge(None,servers[0],optimizers[10],selected,sizes,
                                          [packets[cid] for cid in selected],device)
                    if not torch.isfinite(loss): raise ArithmeticError('nonfinite MergeSFL loss')
                    for cid in selected:
                        optimizers[cid].zero_grad()
                        graphs[cid].backward(packets[cid].config.grad_in)
                        optimizers[cid].step()
                        metadata[cid].update(loss=float(loss), gradient_scale=10.)
                sizes={cid:len(metadata[cid]['labels']) for cid in selected}
                events=simulate_step(system,method,finish,sizes,bid,rid,selected)
                records.extend(dict(e,**metadata[e['client_id']]) for e in events)
                del graphs,packets
            torch.cuda.synchronize(); training_s=time.perf_counter()-started
            started=time.perf_counter()
            if method=='MergeSFL':
                workers=[SimpleNamespace(config=SimpleNamespace(neighbor_paras=m.state_dict())) for m in clients]
                state=native.bottom_average(clients[0],list(range(10)),workers,device)
                combined=dict(state); combined.update(servers[0].state_dict())
                full.load_state_dict(combined)
                for m in clients: load_matching_state(m,combined)
            else:
                native.hsfl_average(SimpleNamespace(global_model=full,device=device),
                    [m.state_dict() for m in clients],[m.state_dict() for m in servers],[.1]*10)
                for m in clients+servers: load_matching_state(m,full.state_dict())
                assert optimizer_ids==[id(o) for o in optimizers]
                for scheduler in schedulers: scheduler.step()
            for value in full.state_dict().values():
                if not value.is_cuda or not torch.isfinite(value).all(): raise ArithmeticError('invalid aggregated model')
            torch.cuda.synchronize(); agg_wall=time.perf_counter()-started
            agg=aggregation_cost(system,method,clients,full)
            virtual_training=max(finish.values()); duration=virtual_training+agg['total_s']
            cumulative+=duration; actual+=training_s+agg_wall
            started=time.perf_counter(); accuracy,loss=evaluate(full,data,device); eval_wall=time.perf_counter()-started
            assert len(records)==(20 if smoke else 240)
            assert sum(x['samples'] for x in records)==(2560 if smoke else 30000)
            raw=output/'rounds'/f'{rid:03d}'
            save(raw/'jobs.json',records)
            save(raw/'system.json',dict(links=system['links'],client_tflops=system['client_tflops'],server_tflops=20.,aggregation=agg))
            row=dict(round=rid,test_accuracy=accuracy,test_loss=loss,elapsed_wall_s=cumulative,
                virtual_training_fedavg_cumulative_s=cumulative,virtual_training_s=virtual_training,
                virtual_aggregation_s=agg['total_s'],actual_training_wall_s=training_s,
                actual_aggregation_wall_s=agg_wall,actual_training_fedavg_cumulative_s=actual,
                actual_evaluation_wall_s=eval_wall,raw_elapsed_wall_s=time.perf_counter()-origin,
                learning_rate=lr,actual_samples=sum(x['samples'] for x in records),
                server_steps=(2 if smoke else 24) if method=='MergeSFL' else len(records),
                client_steps=len(records),sd_payload_bytes=sum(x['sd_payload_bytes'] for x in records),
                gradient_bytes=sum(x['gradient_bytes'] for x in records),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                clock='online virtual; actual wall reported separately')
            rows.append(row)
            all_jobs.extend({k:v for k,v in x.items() if k not in ('sample_ids','labels','input_sha256')} for x in records)
            save(output/'rounds.json',rows)
            save(output/'status.json',dict(status='running',completed_rounds=len(rows),target_rounds=rounds,latest=row))
            print(json.dumps(dict(event='round_complete',method=method,**row)),flush=True)
        status='completed'
    except BaseException:
        status='failed';error=traceback.format_exc(); (output/'exception.log').write_text(error)
        raise
    finally:
        summary=dict(status=status,error=error,method=method,completed_rounds=len(rows),target_rounds=rounds,
            final_accuracy=rows[-1]['test_accuracy'] if status=='completed' else None,
            latest_accuracy=rows[-1]['test_accuracy'] if rows else None,
            best_accuracy=max(x['test_accuracy'] for x in rows) if rows else None,
            last10_mean=sum(x['test_accuracy'] for x in rows[-10:])/len(rows[-10:]) if rows else None,
            actual_samples=sum(x['actual_samples'] for x in rows),checkpoint_resume=False,
            virtual_training_fedavg_s=cumulative,actual_training_fedavg_s=actual,
            public_functions_unmodified=True,environment_adapted_to_GPU0=True)
        save(output/'summary.json',summary); save(output/'status.json',summary)
        if rows: plot(output,rows,all_jobs,method,status+(' SMOKE' if smoke else ''))
        frozen(); protected()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['MergeSFL','HSFL'],required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.method,args.output,args.smoke)
