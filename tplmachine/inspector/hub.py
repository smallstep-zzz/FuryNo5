"""Loopback multi-server controller and a data-only reverse SSH agent gateway."""
import argparse
import atexit
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import signal
import sys
import threading
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request

from .connections import Connections
from .worker import save


class Hub:
    def __init__(self, connections):
        self.connections = connections
        self.path = connections.root/'hub-state.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'selected': '3', 'last_view': {}, 'sessions': {}, 'latest_ref': None}
        self.guard = threading.Lock()

    def persist(self):
        save(self.path, self.state)

    def server_for(self, path, query, payload=None):
        payload = payload or {}
        if path.startswith('/api/points/'):
            server = path.split('/')[3].split('.', 1)[0]
        else:
            session = query.get('session') or payload.get('session')
            server = query.get('server') or self.state['sessions'].get(session) or self.state['selected']
            if path.startswith(('/api/context', '/api/view')) and not session and not query.get('server'):
                server = self.state['last_view'].get('server', server)
                session = self.state['last_view'].get('session')
                if session:
                    if path == '/api/view/ack':
                        payload['session'] = session
                    else:
                        query['session'] = session
        if server not in self.connections.records:
            raise ValueError('Unknown server')
        return server

    def forward(self, method, path, query, payload=None):
        server = self.server_for(path, query, payload)
        query = {k: v for k, v in query.items() if k != 'server'}
        url = self.connections.endpoint(server)+path+('?' + urlencode(query) if query else '')
        request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                          method=method, headers={'Content-Type': 'application/json'})
        try:
            with self.connections.opener.open(request, timeout=120) as response:
                data = response.read(256 * 1024**2 + 1)
                if len(data) > 256 * 1024**2:
                    raise ValueError('Response exceeds 256 MiB')
                status, mime = response.status, response.headers.get('Content-Type', 'application/json')
        except HTTPError as error:
            return error.read(), error.code, 'application/json'
        if method == 'POST' and path == '/api/select':
            with self.guard:
                self.state['sessions'][payload['session']] = server
                self.state['last_view'] = {'server': server, 'session': payload['session']}
                self.state['selected'] = server
                self.persist()
        elif method == 'POST' and path == '/api/points':
            with self.guard:
                self.state['latest_ref'] = json.loads(data)['ref']
                self.persist()
        return data, status, mime


def handler(hub, *, agent_only=False):
    static = Path(__file__).parent/'static'
    read_routes = ('/api/context', '/api/points/', '/api/focus', '/api/agent-contract', '/api/job', '/api/view/receipt', '/api/experiments')
    class Handler(BaseHTTPRequestHandler):
        def response(self, value, status=200, mime='application/json; charset=utf-8'):
            raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def dispatch(self, method):
            url = urlsplit(self.path)
            path = url.path
            query = {k: values[0] for k, values in parse_qs(url.query).items()}
            payload = None
            if urlsplit('http://'+self.headers.get('Host', '')).hostname not in ('localhost', '127.0.0.1', '::1'):
                return self.response({'error': 'Loopback Host required'}, 403)
            if method == 'POST':
                origin = self.headers.get('Origin')
                if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                    return self.response({'error': 'Cross-origin mutation rejected'}, 403)
                if not self.headers.get('Content-Type', '').startswith('application/json'):
                    return self.response({'error': 'application/json required'}, 415)
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 262144:
                    raise ValueError('JSON request must be <=256 KiB')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('JSON object required')
            if agent_only:
                allowed = ((method == 'GET' and (path.startswith(read_routes) or path == '/api/health'))
                           or (method == 'POST' and (path == '/api/view/ack' or
                               re.fullmatch(r'/api/points/[A-Za-z0-9_.-]+/ack', path))))
                if not allowed:
                    return self.response({'error': 'Agent gateway permits data reads and receipts only'}, 403)
            if path == '/api/health':
                health = {'status': 'ok', 'mode': 'agent_gateway' if agent_only else 'hub',
                    'server_id': hub.state['selected'], 'host': hub.connections.records[hub.state['selected']]['name'],
                    'active_job': None, 'agent_url': 'http://127.0.0.1:8879'}
                server = query.get('server', hub.state['selected'])
                current = hub.connections.runtime.get(server, {})
                if current.get('status') == 'connected':
                    try:
                        with hub.connections.opener.open(current['url']+'/api/health', timeout=3) as response:
                            health.update(json.load(response))
                    except OSError:
                        pass
                return self.response(health)
            if method == 'GET' and path == '/api/focus' and not query.get('session') and hub.state.get('latest_ref'):
                return self.response({'ref': hub.state['latest_ref']})
            if not agent_only and path == '/api/servers':
                if method == 'GET':
                    return self.response({'servers': hub.connections.listing(), 'selected': hub.state['selected'],
                                          'agent_url': 'http://127.0.0.1:8879'})
                return self.response(hub.connections.add(payload), 201)
            if not agent_only and method == 'POST' and path.startswith('/api/servers/'):
                action = path.rsplit('/', 1)[1]
                server = payload['id']
                if server not in hub.connections.records:
                    raise ValueError('Unknown server')
                if action in ('connect', 'check'):
                    if action == 'check':
                        hub.connections.close(server)
                    result = hub.connections.connect(server)
                    if action == 'connect':
                        with hub.guard:
                            hub.state['selected'] = server
                            hub.persist()
                    return self.response(result)
                if action == 'key':
                    return self.response(hub.connections.update_key(server, payload))
                if action == 'renew':
                    return self.response(hub.connections.renew(server))
                raise ValueError('Unknown server action')
            if path.startswith('/api/'):
                data, status, mime = hub.forward(method, path, query, payload)
                return self.response(data, status, mime)
            files = {'/': 'index.html', '/design': 'design.html', '/servers': 'servers.html'}
            name = files.get(path, path.lstrip('/'))
            if method == 'GET' and name in {'index.html', 'design.html', 'servers.html', 'app.js', 'style.css',
                                           'design.js', 'design.css', 'collab.js', 'collab.css', 'servers.js'}:
                mime = mimetypes.guess_type(name)[0] or 'application/octet-stream'
                return self.response((static/name).read_bytes(), mime=mime+'; charset=utf-8')
            return self.response({'error': 'Not found'}, 404)

        def run_request(self, method):
            try:
                self.dispatch(method)
            except BlockingIOError as error:
                self.response({'error': str(error)}, 409)
            except (KeyError, FileNotFoundError):
                self.response({'error': 'Not found'}, 404)
            except (ValueError, TypeError) as error:
                self.response({'error': str(error)}, 400)
            except Exception as error:
                self.response({'error': str(error)[-1800:]}, 502)

        def do_GET(self):
            self.run_request('GET')

        def do_POST(self):
            self.run_request('POST')
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(Path.cwd()/'.inspector-local'))
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--bridge-port', type=int, default=8891)
    args = parser.parse_args(argv)
    connections = Connections(args.data, bridge_local_port=args.bridge_port)
    controller_lock = (connections.root/'controller.lock').open('a')
    try:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This Inspector controller is already running')
    connections.seed()
    if not connections.records:
        raise ValueError('No SSH profiles found; configure a local profile before starting the hub')
    hub = Hub(connections)
    if hub.state['selected'] not in connections.records:
        hub.state['selected'] = next(iter(connections.records))
    atexit.register(connections.close_all)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    bridge = ThreadingHTTPServer(('127.0.0.1', args.bridge_port), handler(hub, agent_only=True))
    threading.Thread(target=bridge.serve_forever, daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(hub))
    def coordinator():
        try:
            connections.connect('3')
        except Exception:
            pass  # The registry retains the concrete error for the management UI.
    if '3' in connections.records:
        threading.Thread(target=coordinator, daemon=True).start()
    print(f'FuryNo5 multi-server: http://127.0.0.1:{args.port}; read-only SSH bridge: {args.bridge_port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
