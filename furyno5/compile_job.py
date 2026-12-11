"""Bounded compiler subprocesses with durable, independently replayable evidence."""
import math
from hashlib import sha256
import re
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .io import digest, write_json


MEMORY_EXCEEDED = 'Compilation failed: compile memory budget exceeded'
TIME_EXCEEDED = 'Compilation failed: compile time budget exceeded'


def compile_split_seconds():
    """Per-kernel compile time after which the kernel is split instead (FURYNO5_COMPILE_SPLIT_S).

    Default 600 s; 0 disables. Compile time grows steeply for oversized kernels (an FP32
    [2,6,128,64]x[2,6,64,128] contraction: 2308 s whole, 8.5 s per batch-head tile), so a kernel
    past this budget is stopped and reported as a rejection: its layer is split, or split retry
    compiles it as smaller pieces that are joined afterwards.
    """
    raw = os.environ.get('FURYNO5_COMPILE_SPLIT_S', '').strip().lower()
    return 600.0 if raw == '' else (0.0 if raw == 'none' else float(raw))


def _group_rss(pgid):
    """Resident bytes of every process in a process group (Linux /proc; 0 elsewhere)."""
    total, page = 0, os.sysconf('SC_PAGE_SIZE') if hasattr(os, 'sysconf') else 4096
    try:
        entries = os.listdir('/proc')
    except OSError:
        return 0
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/stat') as f:
                fields = f.read().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid:  # field 5 (pgrp) after the command name
                with open(f'/proc/{entry}/statm') as f:
                    total += int(f.read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            continue
    return total


def _tree(root):
    """PIDs of ``root`` and all its descendants (Linux /proc), whatever session or group they moved to.

    furiosa-tcc starts its own session, so a process-group sum misses the compiler itself.
    """
    parent = {}
    try:
        entries = os.listdir('/proc')
    except OSError:
        return [root]
    for entry in entries:
        if entry.isdigit():
            try:
                with open(f'/proc/{entry}/stat') as f:
                    parent[int(entry)] = int(f.read().rsplit(')', 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
    found, frontier = [root], [root]
    while frontier:
        frontier = [pid for pid, ppid in parent.items() if ppid in frontier and pid not in found]
        found += frontier
    return found


def _tree_rss(root):
    """Resident bytes of ``root`` and all its descendants (Linux /proc; 0 elsewhere)."""
    total, page = 0, os.sysconf('SC_PAGE_SIZE') if hasattr(os, 'sysconf') else 4096
    for pid in _tree(root):
        try:
            with open(f'/proc/{pid}/statm') as f:
                total += int(f.read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            continue
    return total


def _kill_tree(root):
    """SIGKILL ``root``'s descendants (any session) and its own process group."""
    for pid in reversed(_tree(root)[1:]):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.killpg(root, signal.SIGKILL)


def compile_memory_limit():
    """Per-compile resident-memory budget (FURYNO5_COMPILE_MEM_BYTES, default 40 GB; 0 disables).

    One tcc process compiling an admitted but very large kernel can grow past a container's
    memory cap (a 4224x3072x9216 BF16 linear reached 52 GB). Over the budget the compile is
    stopped and reported as a rejection, so split retry compiles the kernel in smaller pieces.
    """
    raw = os.environ.get('FURYNO5_COMPILE_MEM_BYTES', '').strip()
    return int(float(raw)) if raw else 40_000_000_000


def _die_with_parent():
    """Linux: SIGKILL the compiler when its parent dies. tcc runs in its own session, so killing the
    export's process group otherwise leaves it running (seen: a 16 GB orphan after a restart)."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def _cgroup_memory():
    """Container usage without reclaimable page cache (inactive file pages).

    The kernel drops these under pressure, so counting them stopped compiles on a
    shared host whose cgroup was full of cache while anonymous memory was tiny.
    """
    root = Path('/sys/fs/cgroup')
    used = int((root/'memory.current').read_text())
    try:
        for line in (root/'memory.stat').read_text().splitlines():
            key, _, value = line.partition(' ')
            if key == 'inactive_file':
                used = max(0, used-int(value))
                break
    except (OSError, ValueError):
        pass
    maximum = (root/'memory.max').read_text().strip()
    return used, None if maximum == 'max' else int(maximum)


def run_compiler(command, *, log, env, timeout, memory_limit=None, split_seconds=None,
                 cgroup_memory_limit=None, tree_memory_limit=0):
    """Own one process group so a timeout or memory/time budget also stops compiler children.

    ``cgroup_memory_limit`` guards the whole container (other users included);
    ``tree_memory_limit`` caps this command's own process tree, furiosa-tcc children in
    their own sessions included (0 disables). Over either, the run stops with MEMORY_EXCEEDED.
    """
    if type(tree_memory_limit) is not int or tree_memory_limit < 0:
        raise ValueError('Process-tree memory limit must be a nonnegative integer')
    import time
    limit = compile_memory_limit() if memory_limit is None else memory_limit
    budget = compile_split_seconds() if split_seconds is None else split_seconds
    if cgroup_memory_limit is not None:
        used, maximum = _cgroup_memory()
        if (type(cgroup_memory_limit) is not int or cgroup_memory_limit <= 0
                or maximum is not None and cgroup_memory_limit >= maximum):
            raise ValueError('Host memory guard must be positive and below the cgroup maximum')
        if used >= cgroup_memory_limit:
            log.write(b'Host memory admission denied; compiler not started\n')
            log.flush()
            return 1
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               env=env, start_new_session=True, preexec_fn=_die_with_parent)
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while True:
            try:
                return process.wait(timeout=.2 if cgroup_memory_limit is not None else 1)
            except subprocess.TimeoutExpired:
                pass
            if deadline is not None and time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(command, timeout)
            elapsed = time.monotonic() - started
            if budget > 0 and elapsed > budget:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                log.write(f'\n{TIME_EXCEEDED} ({int(elapsed)} > {int(budget)} s)\n'.encode())
                log.flush()
                return 1
            if cgroup_memory_limit is not None:
                used, _ = _cgroup_memory()
                if used >= cgroup_memory_limit:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    log.write(f'\n{MEMORY_EXCEEDED} (cgroup {used} >= {cgroup_memory_limit} bytes)\n'.encode())
                    log.flush()
                    return 1
            if tree_memory_limit:
                used = _tree_rss(process.pid)
                if used > tree_memory_limit:
                    _kill_tree(process.pid)
                    process.wait()
                    log.write(f'\n{MEMORY_EXCEEDED} (process tree {used} > {tree_memory_limit} bytes)\n'.encode())
                    log.flush()
                    return 1
            used = _group_rss(process.pid) if limit > 0 else 0
            if limit > 0 and used > limit:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                log.write(f'\n{MEMORY_EXCEEDED} ({used} > {limit} bytes)\n'.encode())
                log.flush()
                return 1
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()
        finally:
            # The leader may exit while a child ignores SIGTERM.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise


# tcc diagnostics that reproduce on every attempt for the same kernel; only these qualify for
# exact rejection reuse and for split retry. Each was reproduced before being listed.
DETERMINISTIC_REJECTIONS = (
    r'^Compilation failed: Inconsistent tensor group offsets for T\d+ and T\d+\s*$',
    # FP32 vector contraction wider than 4096 output columns (8/16/32 x 128 x 4224 FLUX.2 scores)
    r'^Compilation failed: while lowering vector_contract_y\s*$',
    # tactic-solver panic on a 12.5M-element BF16 layout copy (FLUX.2 1024)
    r'^Compilation failed: EdgeIndex\(\d+\) has empty transition cost table\s*$',
    # one kernel's compile outgrew the per-compile memory budget (see compile_memory_limit)
    r'^Compilation failed: compile memory budget exceeded \(\d+ > \d+ bytes\)\s*$',
    # one kernel's compile outgrew the per-kernel split budget (see compile_split_seconds)
    r'^Compilation failed: compile time budget exceeded \(\d+ > \d+ s\)\s*$',
)


def compile_job(source, base, context, root, flags):
    from .edf_export import EDFExportError

    # No limit by default: compile time is cheap next to serving performance, and large
    # vision kernels (e.g. DINOv2 patch embedding) take over 30 min. Set a positive value to bound it.
    raw_timeout = os.environ.get('FURYNO5_COMPILE_TIMEOUT_S', '').strip().lower()
    timeout = None if raw_timeout in ('', '0', 'none') else float(raw_timeout)
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('FURYNO5_COMPILE_TIMEOUT_S must be finite and positive, or 0/none for no limit')
    identity = {'source': source, 'base_contract': base, 'context': context}
    key = digest(identity)
    parent = Path(root) / 'compile-attempts' / key
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=parent)).resolve()
    (attempt / 'source.tc').write_text(source)
    command = ['furiosa-tcc', *flags, '--output', str(attempt / 'model.edf'),
               str(attempt / 'source.tc')]
    env = dict(os.environ, RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS', '5'))
    report = {'schema': 'furyno5.compile-attempt.v1', 'compile_key': key,
              'base_contract': base, 'context': context, 'command': command,
              'source_sha256': sha256(source.encode()).hexdigest(), 'threads': env['RAYON_NUM_THREADS'],
              'timeout_s': timeout, 'started_unix': time.time(), 'status': 'running'}
    receipt = attempt / 'result.json'
    write_json(receipt, report)
    started = time.monotonic()
    try:
        with (attempt / 'compile.log').open('wb') as log:
            code = run_compiler(command, log=log, env=env, timeout=timeout)
        report['returncode'] = code
        report['status'] = 'compiled' if code == 0 else ('signal' if code < 0 else 'compiler_rejected')
        if code:
            with (attempt / 'compile.log').open('rb') as log:
                log.seek(max(0, log.seek(0, 2) - 1800))
                tail = log.read().decode(errors='replace')
            error = EDFExportError('TCL_COMPILE_FAILED', f'{tail}\nevidence={receipt}')
            # Only a reproduced lowering diagnostic qualifies for exact rejection reuse.
            error.deterministic = code > 0 and any(re.search(p, tail, re.MULTILINE) for p in DETERMINISTIC_REJECTIONS)
            report['deterministic'] = error.deterministic
            raise error
        raw = (attempt / 'model.edf').read_bytes()
        return raw, attempt
    except subprocess.TimeoutExpired as error:
        report['status'] = 'timeout'
        raise EDFExportError('TCL_COMPILE_TIMEOUT',
                            f'Compiler exceeded {timeout:g}s; evidence={receipt}' if timeout else f'Compiler timed out; evidence={receipt}') from error
    except BaseException as error:
        if report['status'] in ('running', 'compiled'):
            report['status'] = 'interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'environment_error'
        report['error'] = f'{type(error).__name__}: {error}'[-2200:]
        raise
    finally:
        log_path = attempt / 'compile.log'
        if log_path.exists():
            with log_path.open('rb') as log:
                log.seek(max(0, log.seek(0, 2) - 8192))
                stages = re.findall(r'\[\d+/\d+\][^\n]*', log.read().decode(errors='replace'))
            report['last_stage'] = stages[-1] if stages else None
        report['elapsed_s'] = time.monotonic() - started
        report['finished_unix'] = time.time()
        # Timeout, OOM, interruption and rejection remain separate observations.
        # None is a permanent unsupported declaration or a successful artifact.
        write_json(receipt, report)
