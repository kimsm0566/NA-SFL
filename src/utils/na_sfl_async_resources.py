"""Trainer-owned model workers and CUDA streams, reused between drained rounds."""
import queue
import threading
import time


class _Task:
    def __init__(self, slot, target, args):
        self.slot, self.target, self.args = slot, target, args
        self.done = threading.Event()
        self.started = False
        self.result = self.error = None

    def start(self):
        with self.slot.lock:
            if self.started or self.slot.closed or self.slot.busy:
                raise RuntimeError('persistent worker closed, busy, or task already started')
            self.started = self.slot.busy = True
            self.slot.commands.put_nowait(self)

    def is_alive(self):
        return self.started and not self.done.is_set()

    def join(self, timeout=None):
        if self.started and self.done.wait(timeout) and self.error is not None:
            raise self.error


class WorkerSlot:
    """One daemon OS thread; one round task at a time; bounded explicit shutdown."""
    def __init__(self, name):
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.busy = self.closed = False
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def task(self, target, args):
        return _Task(self, target, args)

    def _run(self):
        while True:
            task = self.commands.get()
            if task is None:
                return
            try:
                task.result = task.target(*task.args)
            except BaseException as error:
                task.error = error
            finally:
                task.target = task.args = None
                with self.lock:
                    self.busy = False
                task.done.set()
                del task

    def close(self, timeout):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.commands.put_nowait(None)
        self.thread.join(max(0., timeout))
        if self.thread.is_alive():
            raise TimeoutError('persistent model worker did not stop')


class AsyncResources:
    def __init__(self, device, count):
        import torch
        self.device, self.count = str(device), count
        self.client_streams = [torch.cuda.Stream(device=device) for _ in range(count)]
        self.server_stream = torch.cuda.Stream(device=device)
        self.slots = [WorkerSlot(f'na-sfl-client-{cid}') for cid in range(count)]
        self.slots.append(WorkerSlot('na-sfl-server'))
        self.closed = False

    def task(self, *, target, args, name, daemon):
        cid = args[1] if len(args) == 2 else -1
        return self.slots[cid].task(target, args)

    def close(self, timeout):
        self.closed = True
        deadline = time.perf_counter() + timeout
        errors = []
        for slot in self.slots:
            try:
                slot.close(max(0., deadline - time.perf_counter()))
            except TimeoutError as error:
                errors.append(error)
        if errors:
            raise errors[0]


def get_async_resources(owner, device, count):
    resource = getattr(owner, '_async_resources', None)
    if resource is not None:
        if getattr(owner, 'last_async_boundary', {}).get('success') is False:
            raise RuntimeError('cannot reuse persistent resources after a failed round')
        if resource.closed or resource.device != str(device) or resource.count != count:
            raise RuntimeError('persistent resource owner/device/client count changed')
    else:
        resource = AsyncResources(device, count)
        owner._async_resources = resource
    return resource


def close_async_resources(owner, timeout=5.):
    resource = getattr(owner, '_async_resources', None)
    if resource is not None:
        resource.close(timeout)
        # Do not detach a still-running resource following a timeout.
        owner._async_resources = None
