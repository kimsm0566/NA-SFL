"""No-model controls for SD10% W2 configuration, work count and wire size."""
import pytest
import torch


@pytest.mark.parametrize('method', ['na_sfl_trainer_sender_pipeline', 'na_sfl_pipeline_sd_only'])
def test_sd10_w2_accepts_same_flops_profile(method):
    from utils.na_sfl_config import load_config
    from utils.na_sfl_compute import build_compute_config
    c = load_config(overrides=dict(method=method, random_sd={'sample_ratio': .1, 'sample_seed': 42},
        compute_model=build_compute_config(), client_compute_seconds=dict(forward=0., backward=0., auxiliary=0.)))
    assert c['random_sd']['sample_ratio'] == .1
    assert c['pipeline']['max_inflight_per_client'] == c['pipeline']['accumulation_batches'] == 2
    assert c['slow_client_ids'] == [0, 5]
    assert c['compute_model']['server_tflops'] == 20.


@pytest.mark.parametrize('full,selected', [(128, 13), (56, 6)])
def test_typed_sd_only_uses_transmitted_count_preserving_full_visits(full, selected):
    from utils.na_sfl_proto_protocol import request_message, reply_message
    packet = dict(row=dict(job_id=(1, 0, 0), client_id=0, run_id='sd10', samples=full,
                          server_samples=selected), job_kind='SD_JOB',
                  activation=torch.zeros(selected, 2, 2, 2), labels=torch.zeros(selected, dtype=torch.long))
    tensors, meta = request_message(packet)
    assert meta['actual_batch_size'] == selected and packet['row']['samples'] == full
    _, reply = reply_message(meta, torch.zeros_like(tensors['sd']))
    assert reply['actual_batch_size'] == selected


@pytest.mark.parametrize('jobs,expected', [
    ([dict(samples=13)], 13),
    ([dict(samples=128, job_kind='SD_JOB', proto_class_ids=[0, 2, 7])], 131),
    ([dict(samples=128, job_kind='HYBRID_JOB', selected_sd_count=13, proto_class_ids=[0, 2, 7])], 16),
])
def test_server_flops_counts_actual_sd_and_proto_forward_samples(jobs, expected):
    from utils.na_sfl_compute import server_work_samples
    assert server_work_samples({'samples': 128, 'jobs': jobs}) == expected




def test_selected_sd_actual_tcp_roundtrip_keeps_full_visit_count():
    import socket,threading,time
    from utils.na_sfl_transport import TCPRoundTransport
    accepted, received, errors = [], [], []
    done = threading.Event()
    channel = None
    def admit(packet):
        accepted.append(packet)
        channel.send_gradient(packet, torch.ones_like(packet['activation']))
    def reply(job, gradient):
        received.append(gradient); done.set()
    channel = TCPRoundTransport([socket.socketpair()], admit, reply, errors.append,
        time.monotonic, capacity=2, worker_timeout_s=3).start()
    try:
        packet = dict(row=dict(job_id=(1, 0, 0), client_id=0, run_id='sd10', samples=128,
            server_samples=13, pipeline_group_id=0), job_kind='SD_JOB',
            activation=torch.zeros(13, 2, 2, 2), labels=torch.zeros(13, dtype=torch.long),
            return_cut_gradient=True, future=object(), ready=None)
        channel.reserve(0, lambda: None); channel.submit(packet)
        assert done.wait(3) and not errors
        channel.finish()
        assert accepted[0]['row']['samples'] == 128 and len(accepted[0]['activation']) == 13
        assert received[0].shape == (13, 2, 2, 2)
        stats = channel.stats()
        assert stats['sd_payload_bytes_sent'] == 13 * (2*2*2*4 + 8)
        assert stats['gradient_payload_bytes_sent'] == 13 * 2*2*2*4
        assert stats['frames_sent'] == stats['frames_received'] == 2 and stats['workers_alive'] == 0
    finally:
        channel.abort()


