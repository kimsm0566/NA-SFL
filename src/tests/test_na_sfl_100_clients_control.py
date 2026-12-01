"""Count/model contracts; no CPU model training or privileged topology in pytest."""
import socket
import pytest
import torch

from utils import na_sfl_network as network


def network100():
    return dict(slow_client_ids=list(range(0,100,5)), round_rate_variation=.1, rate_seed=42)


def test_100_client_trace_preserves_legacy_ten_prefix_and_hash(tmp_path):
    legacy = {'round_rate_variation':.1}
    assert network.rate_scenario(legacy,2)['sha256'] == '3072cb97132284bc32e8d01c4d0cc744ac6128e522263c3cccfdc1b785ff04cb'
    config=network100()
    scenario=network.rate_scenario(config,2,n_clients=100)
    assert len(scenario['rounds'][0]['clients'])==100
    assert scenario['rounds'][1]['clients'][:10]==network.round_link_rates(legacy,2)
    last=scenario['rounds'][0]['clients'][99]
    assert last['client_id']==99 and 90<=last['uplink_mbps']<=110
    slow=scenario['rounds'][0]['clients'][95]
    assert 18<=slow['uplink_mbps']<=22 and 45<=slow['downlink_mbps']<=55
    assert network.link_parameters(config,95,n_clients=100)[0]['bw']==20
    topology=network.MininetNetwork(config,tmp_path,n_clients=100,rounds=2)
    assert topology.stats()['client_count']==100
    assert topology.scenario==scenario


@pytest.mark.parametrize('count',[0,True,101,-1,10.5])
def test_invalid_client_count_fails_before_namespace_or_files(tmp_path,count):
    with pytest.raises(ValueError):
        network.MininetNetwork({},tmp_path,n_clients=count)
    assert not list(tmp_path.iterdir())


def test_out_of_range_client_identity_fails_before_topology(tmp_path):
    with pytest.raises(ValueError):
        network.MininetNetwork({'slow_client_ids':[100]},tmp_path,n_clients=100)
    assert not list(tmp_path.iterdir())


def test_100_typed_model_frames_reach_matching_client_and_cleanup(tmp_path,monkeypatch):
    topology=network.MininetNetwork(network100(),tmp_path,n_clients=100)
    topology._active=True
    pairs=[socket.socketpair() for _ in range(100)]
    def connections():
        topology._connections.extend(pairs)
        return pairs
    monkeypatch.setattr(topology,'create_connections',connections)
    states=[{'weight':torch.tensor([float(cid),-float(cid)])} for cid in range(100)]
    received=topology.transfer_models(states,'upload','hundred')
    assert len(received)==100
    assert all(torch.equal(a['weight'],b['weight']) for a,b in zip(states,received))
    assert len(topology.stats()['model_traffic'][0]['clients'])==100
    assert topology._connections==[]
    assert all(sock.fileno()==-1 for pair in pairs for sock in pair)
    topology.close()


def test_vgg5_named_split_matches_meta_shapes_parameters_and_full_keys():
    from models.model import FullModel,ClientModel,ServerModel,model_layout
    with torch.device('meta'):
        full=FullModel('vgg5'); client=ClientModel('vgg5',2); server=ServerModel('vgg5',2)
        for batch in (1,116,128):
            x=torch.empty(batch,3,32,32)
            assert list(client(x).shape)==[batch,64,8,8]
            assert list(full(x).shape)==list(server(client(x)).shape)==[batch,10]
    assert [sum(p.numel() for p in m.parameters()) for m in (full,client,server)]==[189130,19584,169546]
    assert set(client.state_dict())|set(server.state_dict())==set(full.state_dict())
    assert not set(client.state_dict())&set(server.state_dict())
    assert model_layout('vgg5',2)['boundary_shape_per_sample']==[64,8,8]
    with pytest.raises(ValueError):ClientModel('vgg5',1)
    with pytest.raises(ValueError):model_layout('vgg5',3)


def test_vgg5_config_accepts_exact_50k_budget_and_100_compute_capabilities():
    from utils.na_sfl_compute import build_compute_config,validate_compute_config
    from utils.na_sfl_config import load_config
    profile=build_compute_config('vgg5',n_clients=100)
    options=dict(model='vgg5',cut=2,method='na_sfl_trainer_sender_pipeline',
        n_clients=100,samples_per_client=500,network=network100(),slow_client_ids=list(range(0,100,5)),
        compute_model=profile)
    config=load_config(overrides=options)
    assert config['training_subset']==50000
    assert len(config['compute_model']['client_tflops'])==100
    assert profile['client_params']==19584 and profile['server_params']==169546
    from simulation.profiles import profile_module
    from models.model import ClientModel,ServerModel
    with torch.device('meta'):
        cp=profile_module(ClientModel('vgg5',2),(1,3,32,32))
        sp=profile_module(ServerModel('vgg5',2),(1,64,8,8))
    assert cp['forward_flops']==profile['client_forward_flops_per_sample']
    assert sp['forward_flops']==profile['server_forward_flops_per_sample']
    with pytest.raises(ValueError):validate_compute_config({**profile,'client_params':19585},n_clients=100)
    with pytest.raises(ValueError):load_config(overrides={**options,'samples_per_client':501})


def test_vgg5_rejects_unprofiled_auxiliary_modes():
    from utils.na_sfl_config import load_config
    with pytest.raises(ValueError):load_config(overrides=dict(model='vgg5',method='na_sfl_v1'))
