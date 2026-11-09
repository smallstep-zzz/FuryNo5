"""Candidate-local process isolation; trusted local callbacks, never shell commands.

Callbacks accept one JSON payload and return a small stage receipt with status
passed/failed/pending. Explicit unsupported/numerical failures are deterministic;
resource/trace failures are transient. Identity values must describe exact inputs.
"""
from dataclasses import asdict, dataclass
import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time

MAX_BYTES = 64 * 1024
TRANSIENT = {'resource', 'trace', 'timeout', 'crash'}
DETERMINISTIC = {'unsupported', 'numerical', 'cpu_route'}


def _encode(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > MAX_BYTES:
        raise ValueError('receipt or payload exceeds 64 KiB')
    return data


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _failed(kind, cause):
    return {'status': 'failed', 'kind': kind, 'root_cause': str(cause)[:500]}


@dataclass(frozen=True)
class FaultScope:
    environment: object
    source: object
    contract: object
    candidate: object
    phase: str
    prerequisite: object = ''


def _invoke(callback, payload):
    try:
        if not isinstance(callback, str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', callback):
            raise ValueError('invalid callback module:function')
        module, name = callback.split(':')
        value = getattr(importlib.import_module(module), name)(payload)
        if not isinstance(value, dict) or value.get('status') not in {'passed', 'failed', 'pending'}:
            raise ValueError('callback must return a passed/failed/pending receipt')
        if value['status'] == 'failed':
            kind = value.get('kind', 'error')
            value['kind'] = kind if isinstance(kind, str) and kind in TRANSIENT | DETERMINISTIC else 'error'
            value['root_cause'] = str(value.get('root_cause', value.get('reason', 'unspecified failure')))[:500]
        data = _encode(value)
    except BaseException as exc:
        kind = 'unsupported' if isinstance(exc, NotImplementedError) else 'error'
        if isinstance(exc, (MemoryError, BlockingIOError)) or (
            isinstance(exc, OSError) and exc.errno in {errno.ENOMEM, errno.ENOSPC, errno.EAGAIN, errno.EBUSY}
        ):
            kind = 'resource'
        if type(exc).__name__=='OutOfMemoryError' and type(exc).__module__.startswith(('torch','furiosa')):
            kind = 'resource'
        if isinstance(exc, TimeoutError):
            kind = 'timeout'
        data = _encode(_failed(kind, type(exc).__name__ + ': ' + str(exc)[:400]))
    return data


def _serve(writer):
    if sys.platform=='linux':
        # A killed coordinator must not leave an orphan holding the NPU lease.
        import ctypes
        expected=int(os.environ['TCL_WORKER_PARENT_PID'])
        if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)!=0:
            raise OSError('cannot arm parent-death signal')
        if os.getppid()!=expected:return
    if os.name=='posix':
        import resource
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    with os.fdopen(int(writer), 'wb') as output:
        while True:
            line = sys.stdin.buffer.readline(MAX_BYTES + 2)
            if not line:
                return
            if len(line) > MAX_BYTES + 1 or not line.endswith(b'\n'):
                return
            request = json.loads(line)
            output.write(_invoke(request['callback'], request['payload']) + b'\n')
            output.flush()


class PersistentWorker:
    """One serial POSIX worker; imported callback/SDK globals persist until restart.

    Use as a context manager. Callbacks/source must stay immutable during a session;
    close after changing code. Receipts have a dedicated pipe, separate from SDK I/O.
    """

    def __init__(self):
        self._process = self._reader = self._settings = None
        self._busy = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        process = self._process
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    try:
                        process.kill()
                    except (ProcessLookupError, PermissionError):
                        pass
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
            if process.stdin:
                process.stdin.close()
            # A stuck kernel task must exit before another device worker can start.
            if process.poll() is not None:
                self._process = None
        if self._reader is not None:
            os.close(self._reader)
            self._reader = None

    def _start(self, cwd, env):
        self.close()
        if self._process is not None:
            raise OSError(errno.EBUSY, 'previous worker has not terminated')
        child_env = dict(os.environ)
        child_env.update(env or {})
        child_env['TCL_WORKER_PARENT_PID']=str(os.getpid())
        source_root = str(Path(__file__).resolve().parents[2])
        child_env['PYTHONPATH'] = os.pathsep.join(filter(None, [source_root, child_env.get('PYTHONPATH', '')]))
        reader, writer = os.pipe()
        try:
            self._process = subprocess.Popen(
                [sys.executable, '-m', 'tplmachine.research.fault_domains', '--worker', str(writer)],
                cwd=cwd, env=child_env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(writer,), bufsize=0,
            )
        except BaseException:
            os.close(reader)
            raise
        finally:
            os.close(writer)
        self._reader = reader
        os.set_blocking(reader, False)
        os.set_blocking(self._process.stdin.fileno(), False)

    @staticmethod
    def _ready(fd, deadline, write=False):
        remaining = max(0, deadline - time.monotonic())
        if remaining == 0:
            raise TimeoutError('candidate deadline exceeded')
        ready = select.select([] if write else [fd], [fd] if write else [], [], remaining)
        if not (ready[1] if write else ready[0]):
            raise TimeoutError('candidate deadline exceeded')

    def __call__(self, callback, payload, timeout_s=30, *, cwd=None, env=None):
        started = time.monotonic()
        if not self._busy.acquire(blocking=False):
            return dict(_failed('resource', 'worker already serving a request'), cost_s=time.monotonic() - started)
        try:
            if timeout_s <= 0:
                raise TimeoutError('deadline exhausted')
            data = _encode({'callback': callback, 'payload': payload}) + b'\n'
            settings = _digest({'cwd': str(cwd) if cwd else None, 'env': env})
            deadline = started + timeout_s
            if self._process is None or self._process.poll() is not None or self._settings != settings:
                self._start(cwd, env)
                self._settings = settings
            fd = self._process.stdin.fileno()
            pending = memoryview(data)
            while pending:
                self._ready(fd, deadline, write=True)
                pending = pending[os.write(fd, pending):]
            data = bytearray()
            while not data.endswith(b'\n'):
                self._ready(self._reader, deadline)
                chunk = os.read(self._reader, 4096)
                if not chunk:
                    raise BrokenPipeError('worker exited without receipt')
                data.extend(chunk)
                if len(data) > MAX_BYTES + 1:
                    raise ValueError('receipt exceeds 64 KiB')
            receipt = json.loads(data)
            if not isinstance(receipt, dict) or receipt.get('status') not in {'passed', 'failed', 'pending'}:
                raise ValueError('invalid worker receipt')
            if receipt['status']=='failed' and receipt.get('kind')=='resource':
                self.close()  # Discard partial SDK/allocator state before bounded retry.
        except (OSError, ValueError, TypeError) as exc:
            self.close()
            kind = 'timeout' if isinstance(exc, TimeoutError) else ('crash' if isinstance(exc, BrokenPipeError) else 'error')
            if isinstance(exc, OSError) and not isinstance(exc, (TimeoutError, BrokenPipeError)):
                kind = 'resource'
            receipt = _failed(kind, type(exc).__name__ + ': ' + str(exc))
        finally:
            self._busy.release()
        return dict(receipt, cost_s=time.monotonic() - started)


def run_isolated(callback, payload, timeout_s=30, *, cwd=None, env=None):
    """One-shot transport for callers that do not need reusable SDK imports."""
    started = time.monotonic()
    with PersistentWorker() as worker:
        receipt = worker(callback, payload, timeout_s, cwd=cwd, env=env)
    return dict(receipt, cost_s=time.monotonic() - started)


class FaultDomains:
    """Small session-local failure ledger; no failure becomes global support policy."""

    def __init__(self, max_retries=1, failure_limit=3, cooldown_s=60, *, runner=run_isolated):
        if not 0 <= max_retries <= 2 or failure_limit < 1 or cooldown_s < 0:
            raise ValueError('retries must be 0..2; positive failure limit and nonnegative cooldown required')
        self.max_retries, self.failure_limit, self.cooldown_s = max_retries, failure_limit, cooldown_s
        self.failures, self._deterministic, self._circuits = {}, {}, {}
        self.runner = runner

    def run(self, scope, callback, payload, timeout_s=30, *, incumbent=None, cwd=None, env=None):
        """Retain incumbent on failure. Scope must include every semantic payload field.

        Deadlines/history are deliberately excluded from failure identity. Source must
        include callback code; prerequisite must bind artifacts and semantic options.
        """
        started = time.monotonic()
        identity = {'scope': asdict(scope), 'callback': callback, 'env': env, 'cwd': str(cwd) if cwd else None}
        scope_key = _digest(identity)
        if scope_key in self._deterministic:
            receipt = dict(self.failures[self._deterministic[scope_key]], cached=True, attempts=0)
        else:
            count, opened = self._circuits.get(scope_key, (0, 0))
            if count >= self.failure_limit and time.monotonic() - opened < self.cooldown_s:
                receipt = dict(_failed('circuit', 'candidate-local circuit open'), circuit_open=True, attempts=0)
            else:
                if count >= self.failure_limit:
                    count = 0
                deadline = time.monotonic() + max(0, timeout_s)
                for attempt in range(self.max_retries + 1):
                    receipt = self.runner(callback, payload, max(0, deadline - time.monotonic()), cwd=cwd, env=env)
                    receipt = dict(receipt, attempts=attempt + 1)
                    if receipt['status'] != 'failed':
                        self._circuits.pop(scope_key, None)
                        return dict(receipt, cost_s=time.monotonic() - started)
                    kind = receipt.get('kind', 'error')
                    cause = receipt.get('root_cause', receipt.get('reason', 'unspecified failure'))
                    failure_key = _digest({'identity': identity, 'kind': kind, 'root_cause': cause})
                    receipt['failure_key'] = failure_key
                    self.failures[failure_key] = dict(receipt)
                    count += 1
                    self._circuits[scope_key] = (count, time.monotonic())
                    if kind in DETERMINISTIC:
                        self._deterministic[scope_key] = failure_key
                    if kind not in TRANSIENT or count >= self.failure_limit or time.monotonic() >= deadline:
                        break
        receipt = dict(receipt)
        receipt['incumbent'] = incumbent
        return dict(receipt, cost_s=time.monotonic() - started)


def commit_verified(path, receipt):
    """Atomically publish an immutable verified receipt; identical retries are idempotent.

    Verification is the caller's numerical/trace gate, never inferred from timing.
    """
    if receipt.get('status') != 'passed' or receipt.get('verified') is not True:
        raise ValueError('only explicitly verified passed receipts can be committed')
    data = _encode(receipt)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.evidence-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.stat().st_size != len(data) or path.read_bytes() != data:
                    raise ValueError('conflicting evidence already exists: ' + str(path))
        finally:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


if __name__ == '__main__':
    if sys.argv[1:2] != ['--worker']:
        raise SystemExit('internal worker entry point only')
    _serve(sys.argv[2])
