"""Resource control only: no CUDA or model execution."""
import gc
import threading
import weakref
from types import SimpleNamespace

import pytest

from utils.na_sfl_async_resources import WorkerSlot


def test_worker_identity_reused_and_old_closure_released():
    slot = WorkerSlot('test-persistent')
    class Payload:
        pass
    payload = Payload()
    reference = weakref.ref(payload)
    first = slot.task(lambda item: threading.get_ident(), (payload,))
    first.start(); first.join(2)
    identity = first.result
    del payload
    second = slot.task(lambda: threading.get_ident(), ())
    second.start(); second.join(2)
    gc.collect()
    assert reference() is None
    assert identity == second.result and not second.is_alive()
    slot.close(2)
    assert not slot.thread.is_alive()


def test_overlap_and_task_restart_are_rejected_and_close_is_bounded():
    slot = WorkerSlot('test-busy')
    release = threading.Event()
    first = slot.task(lambda: release.wait(5), ())
    first.start()
    try:
        with pytest.raises(RuntimeError):
            first.start()
        second = slot.task(lambda: None, ())
        with pytest.raises(RuntimeError):
            second.start()
        with pytest.raises(TimeoutError):
            slot.close(.01)
    finally:
        release.set()
        slot.close(2)
    assert not slot.thread.is_alive()
    with pytest.raises(RuntimeError):
        slot.task(lambda: None, ()).start()


def test_task_error_does_not_kill_slot_and_releases_target():
    slot = WorkerSlot('test-error')
    def fail():
        raise ValueError('expected')
    task = slot.task(fail, ())
    task.start()
    with pytest.raises(ValueError, match='expected'):
        task.join(2)
    assert not task.is_alive()
    next_task = slot.task(lambda: 7, ())
    next_task.start(); next_task.join(2)
    assert next_task.result == 7
    slot.close(2)


def test_owner_pool_rejects_reuse_after_failed_boundary(monkeypatch):
    from utils.na_sfl_async_resources import get_async_resources
    pool = SimpleNamespace(device='cuda:0', count=1)
    owner = SimpleNamespace(_async_resources=pool, last_async_boundary={'success': False})
    with pytest.raises(RuntimeError, match='failed'):
        get_async_resources(owner, 'cuda:0', 1)
