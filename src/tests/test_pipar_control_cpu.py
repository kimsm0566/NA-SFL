"""CPU-only PiPAR typed TCP and immutable sender contracts."""
import socket
import threading
from types import SimpleNamespace

import pytest
import torch


def adapter():
    try:
        from utils import pipar_control
    except ImportError as error:
        pytest.fail('PiPAR typed sender adapter is missing: ' + str(error))
    return pipar_control


def test_sender_freezes_graph_tensor_before_async_queue_and_wire_audits_drain():
    module = adapter()
    left, right = socket.socketpair()
    abort = threading.Event()
    a, b = [module.TypedChannel(sock, abort=abort, client_id=2, side=side)
            for sock, side in [(left, 'client'), (right, 'server')]]
    value = torch.arange(12., requires_grad=True).reshape(3, 4)
    expected = value.detach().clone()
    a.send(SimpleNamespace(title='activation', msg_type='train', end=False,
                           content=[value, torch.tensor([1, 2, 3])]))
    with torch.no_grad():
        value.fill_(-1)
    received = b.receive()
    assert received.title == 'activation' and received.msg_type == 'train'
    assert torch.equal(received.content[0], expected)
    assert received.content[0].grad_fn is None and not received.content[0].requires_grad
    b.send(SimpleNamespace(title='gradient', msg_type='train', end=False,
                           content=[received.content[0] + 1, 2.5]))
    assert torch.equal(a.receive().content[0], expected + 1)
    a.finish(); b.finish()
    one, two = a.stats(), b.stats()
    assert one['wire_sent_bytes'] == two['wire_received_bytes'] > 0
    assert two['wire_sent_bytes'] == one['wire_received_bytes'] > 0
    assert one['frames_sent'] == one['frames_received'] == 1
    assert one['pending_sends'] == two['pending_sends'] == 0
    a.close(); b.close()


def test_tensor_dict_and_end_frame_keep_types_and_identity():
    module = adapter()
    left, right = socket.socketpair()
    abort = threading.Event()
    a, b = [module.TypedChannel(sock, abort=abort, client_id=0, side=side)
            for sock, side in [(left, 'client'), (right, 'server')]]
    state = {'w': torch.ones(2), 'counter': torch.tensor(9)}
    a.send(SimpleNamespace(title='state', msg_type='agg', end=False,
                           content={'state': state, 'tuple': (1, True, None)}))
    received = b.receive(msg_type='agg')
    assert isinstance(received.content['tuple'], tuple)
    assert received.content['tuple'] == (1, True, None)
    assert received.content['state']['counter'].dtype == torch.int64
    a.send(SimpleNamespace(title='end', msg_type='train', end=True, content=None))
    assert b.receive().end is True
    a.finish(); b.finish(); a.close(); b.close()


def test_receive_rejects_wrong_message_stream_and_close_stops_sender():
    module = adapter()
    left, right = socket.socketpair()
    abort = threading.Event()
    a, b = [module.TypedChannel(sock, abort=abort, client_id=0, side=side)
            for sock, side in [(left, 'client'), (right, 'server')]]
    a.send(SimpleNamespace(title='end', msg_type='train', end=True, content=None))
    with pytest.raises(ValueError, match='message type'):
        b.receive(msg_type='agg')
    a.close(); b.close()
    assert not a.sender.is_alive() and not b.sender.is_alive()
