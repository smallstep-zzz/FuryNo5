"""Loopback HTTP API and static app, with persistent agent-readable selections."""
import argparse
from collections import OrderedDict
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .catalog import Catalog, context_text, read_json
from .worker import save
from .context import compact, delta, detail


def worker_runtime(default_python, profile):
    """Only the host's immutable profile selects an already installed SDK."""
    runtime=(profile or {}).get('runtime') or {}
    if not runtime:return default_python,None
    python=Path(runtime['python'])
    paths=runtime.get('pythonpath')
    if not python.is_absolute() or not python.is_file() or not os.access(python,os.X_OK):
        raise ValueError('Host runtime interpreter is not an executable absolute path')
    if paths is not None and (not isinstance(paths,list) or not paths
            or any(not isinstance(p,str) or not Path(p).is_absolute() or not Path(p).is_dir() for p in paths)):
        raise ValueError('Host runtime pythonpath requires existing absolute directories')
    return str(python),os.pathsep.join(paths) if paths is not None else None


def smi(command):
    return subprocess.check_output(['furiosa-smi', *command], text=True, timeout=10)


def machine_sample():
    result = {'time': time.time(), 'npu': None}
    try:
        result['npu'] = json.loads(smi(['status', '--format', 'json']))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result['npu_error'] = str(error)
    try:
        values = Path('/proc/stat').read_text().splitlines()[0].split()[1:9]
        ticks = list(map(int, values))
        result['cpu_ticks'] = sum(ticks)
        result['cpu_idle_ticks'] = ticks[3] + ticks[4]
    except (OSError, ValueError):
        pass
    return result


def process_ticks(pid):
    """Whole worker process tree, in kernel ticks (Linux /proc)."""
    tree = {pid}
    records = []
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            tail = p.read_text().rsplit(')', 1)[1].split()
            records.append((int(p.parent.name), int(tail[1]), int(tail[11]) + int(tail[12])))
        except (OSError, ValueError, IndexError):
            continue
    for _ in range(16):
        expanded = tree | {p for p, parent, _ in records if parent in tree}
        if expanded == tree:
            break
        tree = expanded
    return sum(ticks for p, _, ticks in records if p in tree)


class App:
    def __init__(self, catalog, data, python=sys.executable, profiles=None, timeout=1800, server_id=None):
        self.catalog = catalog
        self.data = Path(data).expanduser().resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.python = str(Path(python).absolute())  # Preserve the virtualenv executable identity.
        self.profiles = profiles or {}
        from . import source_stamp
        self.source_stamp=source_stamp()
        self.timeout = timeout
        self.guard = threading.Lock()
        self.active = None
        self.context_history = OrderedDict()
        from .points import Points, identifier
        from hashlib import sha256
        self.server_id = identifier(server_id or 'host-'+sha256(os.uname().nodename.encode()).hexdigest()[:12])
        self.points = Points(self)

    def select(self, payload):
        session = payload.get('session', 'shared')
        if not isinstance(session, str) or not 1 <= len(session) <= 64 or not all(c.isalnum() or c in '-_' for c in session):
            raise ValueError('Invalid session')
        model = self.catalog.inspect(payload['model'])
        value = context_text(model, payload['component'], payload['entry'], payload.get('step'), self.latest(model))
        value.update(session=session, server_id=self.server_id, model_id=model['id'], updated_at=time.time(),
                     view=str(payload.get('view', 'mapping'))[:64],
                     visible_filter=str(payload.get('filter', ''))[:500],
                     visible_steps=payload.get('visible_steps', [])[:500])
        with self.guard:
            snapshot = compact(value, model)
            value['revision'] = snapshot['rev']
            save(self.data/f'context-full-{session}.json', value)
            save(self.data/'context-full.json', value)
            save(self.data/f'context-{session}.json', snapshot, compact=True)
            save(self.data/'context.json', snapshot, compact=True)
            self.context_history[snapshot['rev']] = snapshot
            while len(self.context_history) > 128:
                self.context_history.popitem(last=False)
        return snapshot

    def latest(self, model):
        rows = []
        for path in sorted(self.data.glob('runs/*/result.json'), reverse=True):
            value = read_json(path)
            if value.get('artifact_identity') == model['identity']:
                rows.append({**value, 'job_id': path.parent.name})
            if len(rows) >= 20:
                break
        return rows

    def benchmark(self, payload):
        model = self.catalog.inspect(payload['model'])
        component = next(c for c in model['components'] if c['id'] == payload['component'])
        entry = payload['entry']
        if entry not in component['entries']:
            raise ValueError('Unknown entry')
        profile = self.profiles.get(str(self.catalog.paths[payload['model']]))
        if not profile and (component['kind'] != 'execution-plan' or component['id'] != 'model'):
            raise ValueError('This package needs a host-configured predict benchmark profile; see docs/FXBX_INSPECTOR.md')
        repeats = payload.get('repeats', 10)
        if type(repeats) is not int or not 3 <= repeats <= 100:
            raise ValueError('repeats must be 3..100')
        with self.guard:
            if self.active:
                raise BlockingIOError('Another benchmark is running: ' + self.active)
            from fxbex.settings import lock_path as canonical_lock_path
            lock_path = canonical_lock_path()
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = lock_path.open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                from ..research.npu_lease import external_owners
                owners = external_owners()
                if owners:
                    raise BlockingIOError('NPU occupied by PID(s): ' + ', '.join(map(str, owners)))
                job = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid4().hex[:8]
                directory = self.data/'runs'/job
                directory.mkdir(parents=True)
                request = {'package': model['path'], 'artifact_identity': model['identity'],
                           'component': component['id'], 'entry': entry, 'repeats': repeats,
                           'profile': profile, 'threads': 4, 'compatibility': model.get('compatibility')}
                # Predict adapters do not open ExecutionFXB's native plan. Pass
                # only catalog-verified macro markers, never browser-supplied ones.
                if profile and profile.get('kind') == 'predict':
                    from .worker import predict_trace_plan
                    request['trace_plan'] = predict_trace_plan(component, entry)
                save(directory/'request.json', request)
                save(directory/'status.json', {'id': job, 'status': 'running', 'started_at': time.time()})
                self.active = job
                thread = threading.Thread(target=self._measure, args=(job, lock), daemon=True)
                thread.start()
                return {'id': job, 'status': 'running'}
            except BaseException:
                lock.close()
                raise

    def _measure(self, job, lock):
        directory = self.data/'runs'/job
        samples = []
        request = read_json(directory/'request.json')
        started = time.monotonic()
        process = None
        try:
            env = dict(os.environ, FXBEX_NPU_LOCK_FD=str(lock.fileno()), FXBX_TRACE_STEPS='0',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            python,pythonpath=worker_runtime(self.python,request.get('profile'))
            if pythonpath is not None:env['PYTHONPATH']=pythonpath
            with (directory/'worker.log').open('w') as log:
                process = subprocess.Popen([python, '-m', 'tplmachine.inspector.worker', str(directory)],
                    env=env, stdout=log, stderr=log, pass_fds=(lock.fileno(),), start_new_session=True)
                previous = None
                while process.poll() is None:
                    phase_path = directory/'phase.json'
                    phase = read_json(phase_path).get('phase') if phase_path.exists() else 'starting'
                    sample = machine_sample()
                    after_phase = read_json(phase_path).get('phase') if phase_path.exists() else 'starting'
                    sample['phase'] = phase if phase == after_phase else 'transition'
                    sample['worker_ticks'] = process_ticks(process.pid)
                    if previous and sample['phase'] == previous['phase']:
                        delta = sample['time'] - previous['time']
                        sample['process_cpu_percent'] = max(0, sample['worker_ticks'] - previous['worker_ticks']) / os.sysconf('SC_CLK_TCK') / delta * 100
                        total = sample.get('cpu_ticks', 0) - previous.get('cpu_ticks', 0)
                        idle = sample.get('cpu_idle_ticks', 0) - previous.get('cpu_idle_ticks', 0)
                        sample['system_cpu_percent'] = 100 * (1 - idle / total) if total > 0 else None
                    samples.append(sample)
                    previous = sample
                    if time.monotonic() - started > self.timeout:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        raise TimeoutError('Benchmark exceeded configured timeout')
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
                code = process.wait()
            value = read_json(directory/'result.json') if (directory/'result.json').is_file() else {
                'status': 'failed', 'error': f'Worker exited {code}; see worker.log'}
        except BaseException as error:
            value = {'status': 'failed', 'error': str(error)}
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            # The subprocess has exited before the shared file description is released.
            lock.close()
        value.update(artifact_identity=request['artifact_identity'], component=request['component'], entry=request['entry'])
        value['telemetry'] = {'tool': 'official furiosa-smi JSON + Linux /proc', 'samples': samples,
            'scope': 'sampled over entire worker lifetime including load, first, warm and separate trace',
            'cpu_scope': 'process CPU can exceed 100% (one core=100%); system CPU normalized to all cores',
            'npu_scope': 'per-device/per-core occupancy and utilization; short kernels may fall between SMI samples'}
        save(directory/'result.json', value)
        save(directory/'status.json', {'id': job, 'status': value['status'], 'finished_at': time.time()})
        with self.guard:
            self.active = None


def handler(app):
    static = Path(__file__).parent/'static'
    class Handler(BaseHTTPRequestHandler):
        def response(self, value, status=200, mime='application/json; charset=utf-8'):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                if url.path == '/api/focus':
                    return self.response(app.points.latest(q.get('session')))
                if url.path == '/api/view/receipt':
                    return self.response(app.points.receipt(session=q['session']))
                if url.path.startswith('/api/points/'):
                    ref = url.path.split('/')[3]
                    if url.path.endswith('/receipt'):
                        return self.response(app.points.receipt(ref=ref))
                    offset, limit = int(q.get('offset', '0')), int(q.get('limit', '40'))
                    if offset < 0 or not 1 <= limit <= 80:
                        raise ValueError('offset >= 0; limit 1..80 required')
                    return self.response(app.points.read(ref, kind=q.get('kind'), offset=offset,
                                                        limit=limit, since=q.get('since')))
                if url.path == '/api/models':
                    return self.response(app.catalog.listing())
                if url.path == '/api/experiments':
                    from .experiments import snapshot
                    model_path = app.catalog.inspect(q['model'])['path'] if q.get('model') else None
                    return self.response(snapshot(app.data, model_path, q.get('since')))
                if url.path == '/api/model':
                    model = app.catalog.inspect(q['id'])
                    return self.response({**model, 'performance': app.latest(model),
                        'benchmark_profile': app.profiles.get(model['path']) is not None})
                if url.path in ('/api/context', '/api/context.txt'):
                    session = q.get('session')
                    if session and (len(session) > 64 or not all(c.isalnum() or c in '-_' for c in session)):
                        raise ValueError('Invalid session')
                    path = app.data/(f'context-{session}.json' if session else 'context.json')
                    value = read_json(path) if path.exists() else {'selection': None}
                    since = q.get('since')
                    value = delta(value, app.context_history.get(since), since) if 'rev' in value else value
                    if url.path.endswith('.txt'):
                        return self.response(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode(), mime='text/plain; charset=utf-8')
                    return self.response(value)
                if url.path == '/api/context/detail':
                    session = q.get('session')
                    if session and (len(session) > 64 or not all(c.isalnum() or c in '-_' for c in session)):
                        raise ValueError('Invalid session')
                    path = app.data/(f'context-full-{session}.json' if session else 'context-full.json')
                    full = read_json(path)
                    if q.get('rev') and q['rev'] != full['revision']:
                        return self.response({'error': 'Selection changed; read compact context again', 'rev': full['revision']}, 409)
                    model = app.catalog.inspect(full['model_id'])
                    if model['identity'] != full['artifact_metadata_identity']:
                        return self.response({'error': 'Artifact changed; select it again'}, 409)
                    offset, limit = int(q.get('offset', '0')), int(q.get('limit', '40'))
                    if offset < 0 or not 1 <= limit <= 80:
                        raise ValueError('offset >= 0; limit 1..80 required')
                    result = detail(full, model, q.get('kind', 'ops'), offset=offset, limit=limit)
                    if len(json.dumps(result, ensure_ascii=False).encode()) > 32768:
                        raise ValueError('Detail exceeds 32 KiB; request fewer rows/lines')
                    return self.response({'rev': full['revision'], 'kind': q.get('kind', 'ops'), 'data': result})
                if url.path == '/api/agent-contract':
                    return self.response({'schema': 'inspector.ctx.v2',
                        'start': 'GET /api/context; retain rev',
                        'update': 'GET /api/context?since=REV; apply JSON merge patch; reset means replace snapshot',
                        'unchanged': 'changed:false means no new context',
                        'details': '/api/context/detail?kind=overview|ops|tensors|tcl|neighbors|metrics|profile|identity|optimization&rev=REV&offset=0&limit=40',
                        'scope': 'selected semantic state only; full graphs/TCL/traces are opt-in; 409 requires rereading context',
                        'evidence': 'hardware timing and NPU Task coverage do not establish numerical/model quality acceptance; device spans are from a separate profiled request',
                        'sessions': 'add session=ID to read a specific collaborator; otherwise latest shared selection',
                        'points': 'GET /api/focus returns the last user reference; GET /api/points/REF returns its immutable compact target; add kind/offset/limit only as needed',
                        'execution': 'GET /api/health?server=ID exposes the trusted worker_python; use that interpreter for an experiment, not a possibly different controller virtualenv',
                        'experiments': 'GET /api/experiments?since=REV; input_profile separates native capacity, service target, compiler length and validated NPU lengths; these are experimental receipts, not the selected package capability',
                        'receipt': 'POST /api/points/REF/ack or /api/view/ack with consumer, rev and target echo; confirms exact data retrieval, not LLM comprehension'})
                if url.path == '/api/health':
                    return self.response({'status': 'ok', 'active_job': app.active,
                                          'host': os.uname().nodename, 'server_id': app.server_id,
                                          'worker_python': app.python,
                                          'api_version': 3, 'source_stamp':app.source_stamp,
                                          'pid': os.getpid(), 'models': len(app.catalog.paths)})
                if url.path == '/api/telemetry':
                    return self.response(machine_sample())
                if url.path == '/api/job':
                    job = q['id']
                    if not all(c.isalnum() or c in '-_' for c in job) or len(job) > 80:
                        raise ValueError('Invalid job id')
                    root = app.data/'runs'/job
                    file = q.get('file', 'status.json')
                    if file not in ('status.json', 'result.json', 'trace.json', 'worker.log', 'failure.txt'):
                        raise ValueError('Invalid job file')
                    path = root/file
                    if path.stat().st_size > 256 * 1024**2:
                        raise ValueError('File too large for HTTP; read on host')
                    return self.response(path.read_bytes(), mime='text/plain; charset=utf-8' if file.endswith(('.log', '.txt')) else 'application/json')
                files = {'/': ('index.html', 'text/html; charset=utf-8'),
                         '/design': ('design.html', 'text/html; charset=utf-8'),
                         '/design.js': ('design.js', 'text/javascript; charset=utf-8'),
                         '/design.css': ('design.css', 'text/css; charset=utf-8'),
                         '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                         '/style.css': ('style.css', 'text/css; charset=utf-8')}
                files.update({'/collab.js': ('collab.js', 'text/javascript; charset=utf-8'),
                              '/collab.css': ('collab.css', 'text/css; charset=utf-8'),
                              '/servers': ('servers.html', 'text/html; charset=utf-8'),
                              '/servers.js': ('servers.js', 'text/javascript; charset=utf-8')})
                if url.path in files:
                    name, mime = files[url.path]
                    return self.response((static/name).read_bytes(), mime=mime)
                self.response({'error': 'Not found'}, 404)
            except BlockingIOError as error:
                self.response({'error': str(error)}, 409)
            except (KeyError, StopIteration, FileNotFoundError):
                self.response({'error': 'Not found'}, 404)
            except (ValueError, OSError, TypeError, AttributeError, zip_error()) as error:
                self.response({'error': str(error)}, 400)

        def do_POST(self):
            try:
                if urlsplit('http://' + self.headers.get('Host', '')).hostname not in ('127.0.0.1', 'localhost', '::1'):
                    return self.response({'error': 'Loopback Host required'}, 403)
                origin = self.headers.get('Origin')
                if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                    return self.response({'error': 'Cross-origin mutation rejected'}, 403)
                if not self.headers.get('Content-Type', '').startswith('application/json'):
                    return self.response({'error': 'application/json required'}, 415)
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError('Request exceeds size limit')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('JSON object required')
                if self.path == '/api/points':
                    return self.response(app.points.create(payload), 201)
                if self.path == '/api/view/ack':
                    return self.response(app.points.acknowledge(payload))
                if self.path.startswith('/api/points/') and self.path.endswith('/ack'):
                    return self.response(app.points.acknowledge(payload, ref=self.path.split('/')[3]))
                if self.path == '/api/select':
                    return self.response(app.select(payload))
                if self.path == '/api/benchmark':
                    return self.response(app.benchmark(payload), 202)
                if self.path == '/api/refresh':
                    app.catalog.refresh()
                    return self.response(app.catalog.listing())
                self.response({'error': 'Not found'}, 404)
            except BlockingIOError as error:
                self.response({'error': str(error)}, 409)
            except (KeyError, StopIteration, ValueError, TypeError, OSError, subprocess.SubprocessError) as error:
                self.response({'error': str(error)}, 400)
    return Handler


def zip_error():
    from zipfile import BadZipFile
    return BadZipFile


def main(argv=None):
    parser = argparse.ArgumentParser(description='FXBX graph/TCL inspector and explicit NPU benchmarks')
    parser.add_argument('--root', action='append', required=True)
    parser.add_argument('--tcl-root', action='append', default=[])
    parser.add_argument('--data', default=str(Path.home()/'.cache/furyno5-inspector'))
    parser.add_argument('--python', default=sys.executable, help='Trusted host SDK interpreter')
    parser.add_argument('--profiles', help='Host-owned JSON mapping absolute package paths to benchmark profiles')
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--server-id', help='Stable ID used by the multi-server hub')
    args = parser.parse_args(argv)
    app = App(Catalog(args.root, args.tcl_root), args.data, args.python,
              read_json(Path(args.profiles)) if args.profiles else None, args.timeout, args.server_id)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(app))
    print(f'FuryNo5 FXBX Inspector: http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
