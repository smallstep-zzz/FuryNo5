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


def run_compiler(command, *, log, env, timeout):
    """Own one process group so a timeout also stops compiler children."""
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               env=env, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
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
            error.deterministic = code > 0 and bool(re.search(
                r'^Compilation failed: Inconsistent tensor group offsets for T\d+ and T\d+\s*$',
                tail, re.MULTILINE))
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
