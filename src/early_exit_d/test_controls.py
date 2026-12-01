import math
from types import SimpleNamespace
import numpy as np
import pytest
from adaptive_sd.controller import Settings, Observation
from adaptive_sd.selection import indices, counts
from max_sd.controller import Controller as Original
from early_exit_d.controller import Controller, AppliedBudget
from early_exit_d.evaluation import partition_test, aggregate


def test_applied_ema_without_floor_or_extra():
    b = AppliedBudget(Settings())
    assert b.update([0.], 2)['b_applied'] == 1.
    for _ in range(150):
        previous = b.b
        r = b.update([0.], 3)
        assert r['b_raw'] == 0
        assert r['b_ema'] == pytest.approx(.7*previous)
        assert b.b == pytest.approx(max(previous-.1, .7*previous))
    assert b.b < 1e-12
    assert b.update([1.], 3)['b_applied'] == pytest.approx(.1)


@pytest.mark.parametrize('method', ['A0','A1','A2'])
def test_c_preserved_and_causal_hundred_rounds(method):
    cfg = Settings().variant('E')
    c = Controller(10, cfg, policy=method)
    ref = Original(10, cfg, policy='D1')
    for rid in range(1, 101):
        p, old = c.start_round(rid), ref.start_round(rid)
        assert p.a == old.a
        if method == 'A0': assert p == old
        assert p.policy == ('entropy_only' if method == 'A2' else 'mix80')
        assert all(.1 <= r <= 1 for r in p.rates)
        if rid <= 2: assert p.rates == (1.,)*10
        e = {i:np.r_[np.full(i, .8), np.full(100-i, .1)] for i in range(10)}
        stats = c.observe(rid, e); ref.observe(rid, e)
        obs = {i:Observation(100, float(e[i].sum()), stats[i]['high_entropy_count'],
                             1.+i, 0., 'virtual') for i in range(10)}
        rows, original = c.finish_round(rid, obs), ref.finish_round(rid, obs)
        for row, r in zip(rows, original):
            for k in ['a_raw','a_clipped','a_applied','time_reference']:
                assert row[k] == r[k]
            if method != 'A0' and rid >= 2:
                assert row['b_raw'] == row['high_entropy_ratio']
                assert row['b_ema'] == pytest.approx(.7*row['b_previous']+.3*row['b_raw'])


def test_top100_counts_ties_and_threshold_independence():
    for n in [128, 56, 100]:
        e = np.linspace(0., .4, n)
        m = math.ceil(.4*n)
        assert counts(n,.4,'entropy_only') == (m,m,0)
        assert indices(e,.4,'entropy_only',(3,0,0)).tolist() == list(range(n-m,n))
    assert indices(np.ones(10),.4,'entropy_only',(3,0,0)).tolist() == [0,1,2,3]


def test_partition_disjoint_class_margins_repeatable_no_global_rng():
    labels = np.repeat(np.arange(10), 100)
    parts = np.array_split(np.arange(1000), 10)
    test = np.repeat(np.arange(10), 17)
    before = np.random.get_state()
    p = partition_test(labels, parts, test)
    assert p == partition_test(labels, parts, test)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1])
    assert sorted(x for ids in p['ids'] for x in ids) == list(range(170))
    assert np.asarray(p['test_class_counts']).sum(0).tolist() == [17]*10
    assert p['ids'][0] == list(range(17))
    with pytest.raises(ValueError): partition_test(labels, [np.arange(100)], test)


def test_empty_path_is_null_and_micro_not_macro():
    rows = [dict(total=9,local_correct=9,server_correct=0,accepted=9,accepted_correct=9,
                 routed=0,routed_correct=0,inference_upload_bytes=0),
            dict(total=1,local_correct=0,server_correct=1,accepted=0,accepted_correct=0,
                 routed=1,routed_correct=1,inference_upload_bytes=4)]
    x = aggregate(rows)
    assert x['early_exit_accuracy'] == 100 and x['local_only_accuracy'] == 90
    assert aggregate(rows[:1])['routed_server_accuracy'] is None
    assert aggregate(rows[1:])['accepted_local_accuracy'] is None


def test_cuda_evaluation_oracle(tmp_path, monkeypatch):
    import torch
    if not torch.cuda.is_available(): pytest.skip('CUDA fixture is launched separately')
    from early_exit_d.evaluation import evaluate
    import data.data
    class Observer(torch.nn.Module):
        def __init__(self, cid):
            super().__init__(); self.register_buffer('cid', torch.tensor(cid, device='cuda'))
        def forward(self, z):
            out = torch.zeros(len(z),10,device=z.device)
            even = z[:,0].long()%2 == 0
            out[even, 0 if int(self.cid)==0 else 1] = 10.
            return out
    class Server(torch.nn.Module):
        def forward(self,z):
            out = torch.zeros(len(z),10,device=z.device); out[:,1] = 1.; return out
    def loader(images, labels, ids, *args):
        assert len(images) == len(labels) == len(ids)
        assert np.asarray(images)[:,0].tolist() == list(ids)
        for start in range(0,len(ids),128):
            idx = ids[start:start+128]
            yield torch.tensor(idx,dtype=torch.float32)[:,None], torch.ones(len(idx),dtype=torch.long), idx
    monkeypatch.setattr(data.data,'build_loader',loader)
    nodes = [SimpleNamespace(model=torch.nn.Identity().cuda(),observer=Observer(i)) for i in range(10)]
    owner = SimpleNamespace(clients=nodes,server=SimpleNamespace(model=Server().cuda()),
        args={'eval_batch_size':128},device=torch.device('cuda:0'),_seed=lambda *x:123)
    p = dict(ids=[list(range(i*1000,(i+1)*1000)) for i in range(10)],indices_sha256='fixture')
    (tmp_path/'rounds/01').mkdir(parents=True)
    x = evaluate(owner,np.arange(10000)[:,None],np.ones(10000),p,1,tmp_path)
    assert x['early_exit_accuracy'] == 95 and x['full_server_accuracy'] == 100
    assert x['accepted'] == x['routed'] == 5000
    assert x['accepted_correct'] == 4500 and x['routed_correct'] == 5000
