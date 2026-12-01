"""Environment-only typed TCP sender for the unchanged PipeLearn loops.

The learning methods see the author's Message-shaped objects. Every outgoing
payload is detached and cloned on CPU before queue admission. Only finite JSON
and the project's SHA256 checked tensor frames cross the actual TCP sockets.
"""
from __future__ import annotations

import queue
import socket
import threading
import time
from types import SimpleNamespace

import torch

from utils.na_sfl_transport import recv_tensors, send_tensors


class CancelledTraining(RuntimeError):
    pass


def pack_content(value, tensors):
    """Preserve container types without pickle or graph ownership."""
    if isinstance(value, torch.Tensor):
        key = str(len(tensors))
        tensors[key] = value.detach().cpu().clone().contiguous()
        return {'tensor': key}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('wire dictionary keys must be strings')
        return {'dict': [[key, pack_content(item, tensors)] for key, item in value.items()]}
    if isinstance(value, (list, tuple)):
        return {('tuple' if isinstance(value, tuple) else 'list'):
                [pack_content(item, tensors) for item in value]}
    if value is None or type(value) in (int, float, str, bool):
        return {'scalar': value}
    raise ValueError('unsupported PiPAR wire content: ' + type(value).__name__)


def unpack_content(value, tensors):
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError('invalid PiPAR wire content')
    kind, content = next(iter(value.items()))
    if kind == 'tensor':
        return tensors[content]
    if kind == 'dict':
        return {key: unpack_content(item, tensors) for key, item in content}
    if kind in ('list', 'tuple'):
        result = [unpack_content(item, tensors) for item in content]
        return tuple(result) if kind == 'tuple' else result
    if kind == 'scalar':
        return content
    raise ValueError('unknown PiPAR wire content')


class _CountedSocket:
    def __init__(self, sock):
        self.sock, self.sent, self.received = sock, 0, 0

    def sendall(self, data):
        self.sock.sendall(data)
        self.sent += len(data)

    def recv_into(self, buffer):
        count = self.sock.recv_into(buffer)
        self.received += count
        return count

    def recv(self, length):
        data = self.sock.recv(length)
        self.received += len(data)
        return data


class TypedChannel:
    """One bounded asynchronous CPU sender and one caller-owned receiver."""
    def __init__(self, sock, *, abort, client_id, side, capacity=2, audit=None):
        self.sock, self.abort = sock, abort
        self.client_id, self.side, self.audit = client_id, side, audit
        self.socket = _CountedSocket(sock)
        self.queue = queue.Queue(maxsize=capacity)
        self.error, self.closed = None, False
        self.frames_sent, self.frames_received = 0, 0
        self.payload_sent_bytes, self.payload_received_bytes = 0, 0
        self.events = []
        self.sender = threading.Thread(target=self._send, name=f'pipar-{side}-sender-{client_id}', daemon=True)
        self.sender.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError('PiPAR sender failed') from self.error
        if self.closed or self.abort.is_set():
            raise CancelledTraining('PiPAR communication cancelled')

    def send(self, message):
        self._check()
        tensors = {}
        content = pack_content(message.content, tensors)
        metadata = dict(title=message.title, msg_type=message.msg_type,
                        end=bool(message.end), content=content,
                        client_id=self.client_id, side=self.side,
                        send_time=time.time(), sequence=self.frames_sent + self.queue.qsize())
        if self.audit is not None:
            self.audit('send', metadata, tensors)
        while True:
            self._check()
            try:
                self.queue.put((tensors, metadata), timeout=.1)
                return
            except queue.Full:
                continue

    def _send(self):
        try:
            while True:
                try:
                    record = self.queue.get(timeout=.1)
                except queue.Empty:
                    if self.abort.is_set() or self.closed:
                        return
                    continue
                try:
                    if record is None:
                        return
                    tensors, metadata = record
                    started = time.monotonic()
                    stats = send_tensors(self.socket, tensors, metadata)
                    self.frames_sent += 1
                    self.payload_sent_bytes += stats['payload_bytes']
                    self.events.append(dict(kind='sent', title=metadata['title'],
                        msg_type=metadata['msg_type'], end=metadata['end'],
                        started_monotonic_s=started, completed_monotonic_s=time.monotonic(), **stats))
                finally:
                    self.queue.task_done()
        except BaseException as error:
            self.error = error
            self.abort.set()

    def receive(self, msg_type='train'):
        self._check()
        before = self.socket.received
        tensors, metadata = recv_tensors(self.socket)
        if metadata['client_id'] != self.client_id or metadata['side'] == self.side:
            raise ValueError('PiPAR message identity mismatch')
        if metadata['msg_type'] != msg_type:
            raise ValueError('PiPAR message type mismatch')
        if self.audit is not None:
            self.audit('receive', metadata, tensors)
        self.frames_received += 1
        self.payload_received_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
        received = time.time()
        self.events.append(dict(kind='received', title=metadata['title'],
            msg_type=msg_type, end=metadata['end'], wire_bytes=self.socket.received - before,
            completed_monotonic_s=time.monotonic()))
        return SimpleNamespace(title=metadata['title'], msg_type=msg_type,
            end=metadata['end'], content=unpack_content(metadata['content'], tensors),
            send_time=metadata['send_time'], receive_time=received)

    def finish(self, timeout=120.):
        deadline = time.monotonic() + timeout
        while self.queue.unfinished_tasks:
            self._check()
            if time.monotonic() >= deadline:
                raise TimeoutError('PiPAR sender did not drain')
            time.sleep(.01)
        self._check()

    def stats(self):
        return dict(client_id=self.client_id, side=self.side,
            wire_sent_bytes=self.socket.sent, wire_received_bytes=self.socket.received,
            payload_sent_bytes=self.payload_sent_bytes, payload_received_bytes=self.payload_received_bytes,
            frames_sent=self.frames_sent, frames_received=self.frames_received,
            pending_sends=self.queue.unfinished_tasks, events=list(self.events))

    def close(self):
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self.sender.join(timeout=5.)
        if self.sender.is_alive():
            raise RuntimeError('PiPAR sender survived socket closure')
