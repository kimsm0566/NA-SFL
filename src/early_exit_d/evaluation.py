"""Frozen client-specific Test partition and integer-count system metrics."""
import hashlib
import math
import numpy as np


def partition_test(train_labels, train_parts, test_labels, seed=42):
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    n = len(train_parts)
    counts = np.asarray([np.bincount(train_labels[p], minlength=10) for p in train_parts])
    if np.any(counts.sum(axis=0) == 0):
        raise ValueError('Cannot infer Test ownership for an absent training class')
    key = hashlib.sha256(f'{seed}:early_exit_test_partition_v1'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'little'))
    parts = [[] for _ in range(n)]
    allocations = np.zeros((n, 10), dtype=np.int64)
    for k in range(10):
        ids = rng.permutation(np.flatnonzero(test_labels == k))
        quota = len(ids)*counts[:, k]/counts[:, k].sum()
        allocation = np.floor(quota).astype(np.int64)
        remaining = len(ids)-int(allocation.sum())
        order = np.argsort(-(quota-allocation), kind='stable')
        allocation[order[:remaining]] += 1
        allocations[:, k] = allocation
        for cid, own in enumerate(np.split(ids, np.cumsum(allocation)[:-1])):
            parts[cid].extend(own.tolist())
    assert sorted(x for p in parts for x in p) == list(range(len(test_labels)))
    ids = [sorted(p) for p in parts]
    return dict(ids=ids, training_class_counts=counts.tolist(),
                test_class_counts=allocations.tolist(), seed=seed,
                allocation='class-conditional train counts; largest remainder; ties by client ID',
                indices_sha256=hashlib.sha256(np.asarray([x for p in ids for x in p], dtype='<i8').tobytes()).hexdigest())


def aggregate(rows):
    keys = ('total', 'local_correct', 'server_correct', 'accepted',
            'accepted_correct', 'routed', 'routed_correct', 'inference_upload_bytes')
    sums = {k:sum(r[k] for r in rows) for k in keys}
    n = sums['total']
    assert n > 0 and sums['accepted']+sums['routed'] == n
    sums.update(early_exit_accuracy=100*(sums['accepted_correct']+sums['routed_correct'])/n,
                full_server_accuracy=100*sums['server_correct']/n,
                local_only_accuracy=100*sums['local_correct']/n,
                server_offloading_ratio=sums['routed']/n,
                accepted_local_accuracy=100*sums['accepted_correct']/sums['accepted'] if sums['accepted'] else None,
                routed_server_accuracy=100*sums['routed_correct']/sums['routed'] if sums['routed'] else None)
    assert 0 <= sums['accepted_correct'] <= sums['accepted']
    assert 0 <= sums['routed_correct'] <= sums['routed']
    return sums


def evaluate(owner, images, labels, partition, rid, output):
    import torch
    from data.data import build_loader
    from utils.sflv2 import sflv2_fp32
    from utils.na_sfl_train import model_digest
    from phase1_difficulty.train import dump
    from adaptive_sd.csv_io import append
    client, server = owner.clients[0].model, owner.server.model
    # All Client backbones must be the newly broadcast global state.
    global_hash = model_digest(client)
    assert all(model_digest(node.model) == global_hash for node in owner.clients)
    modules = [client, server]+[node.observer for node in owner.clients]
    before_hashes = [model_digest(m) for m in modules]
    states = [m.training for m in modules]
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(owner.device).clone()
    rows = []
    try:
        for m in modules: m.eval()
        with torch.inference_mode(), sflv2_fp32():
            for cid, ids in enumerate(partition['ids']):
                r = dict(round=rid, client_id=cid, total=0, local_correct=0, server_correct=0,
                         accepted=0, accepted_correct=0, routed=0, routed_correct=0,
                         inference_upload_bytes=0)
                own_ids = np.asarray(ids, dtype=np.int64)
                if not len(own_ids):
                    rows.append(r)
                    continue
                loader = build_loader(np.asarray(images)[own_ids], np.asarray(labels)[own_ids], own_ids,
                    owner.args['eval_batch_size'], False, 0,
                    torch.Generator().manual_seed(owner._seed('early_exit_eval', cid)))
                for x, y, _ in loader:
                    x, y = x.to(owner.device), y.to(owner.device)
                    z = client(x)
                    logits = owner.clients[cid].observer(z)
                    s = server(z)  # Diagnostic oracle only; never charged as deployment traffic.
                    assert torch.isfinite(logits).all() and torch.isfinite(s).all()
                    p = logits.softmax(1)
                    h = -(p*p.clamp_min(1e-12).log()).sum(1)/math.log(logits.shape[1])
                    accepted = h <= .5
                    lc, sc = logits.argmax(1) == y, s.argmax(1) == y
                    nr = int((~accepted).sum())
                    r['total'] += len(y)
                    r['local_correct'] += int(lc.sum()); r['server_correct'] += int(sc.sum())
                    r['accepted'] += int(accepted.sum()); r['routed'] += nr
                    r['accepted_correct'] += int((lc & accepted).sum())
                    r['routed_correct'] += int((sc & ~accepted).sum())
                    r['inference_upload_bytes'] += nr*z[0].numel()*z.element_size()
                rows.append(r)
    finally:
        for m, state in zip(modules, states): m.train(state)
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(owner.device))
    assert before_hashes == [model_digest(m) for m in modules]
    result = aggregate(rows)
    assert result['total'] == len(labels) == 10000
    dump(output/'rounds'/f'{rid:02d}'/'early_exit.json', dict(
        round=rid, global_backbone_sha256=global_hash, auxiliary_sha256=before_hashes[2:],
        threshold=.5, normalized_entropy=True, evaluation_state_unchanged=True,
        partition_sha256=partition['indices_sha256'], clients=rows, system=result))
    append(output/'early_exit_client_round.csv', rows)
    return result
