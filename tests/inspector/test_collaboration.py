import base64
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from test_inspector import fixture
from tplmachine.inspector.catalog import Catalog
from tplmachine.inspector.client import InspectorClient
from tplmachine.inspector.connections import Connections, auth_info, classify_error
from tplmachine.inspector.hub import Hub, handler as hub_handler
from tplmachine.inspector.points import target
from tplmachine.inspector.server import App, handler


class CollaborationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        path, _ = fixture(self.root)
        self.catalog = Catalog([path])
        self.model = next(iter(self.catalog.paths))
        self.app = App(self.catalog, self.root/'data', server_id='3')
        self.payload = {'session': 'browser', 'model': self.model, 'component': 'model',
                        'entry': 'forward', 'step': '0', 'view': 'mapping'}

    def tearDown(self):
        self.tmp.cleanup()

    def test_point_is_pinned_and_receipt_rejects_a_different_target(self):
        snapshot = self.app.select(self.payload)
        point = self.app.points.create({'session': 'browser', 'rev': snapshot['rev'],
                                       'focus': {'panel': 'graph', 'quote': 'encoder'}, 'note': 'inspect this'})
        self.payload['step'] = '1'
        self.app.select(self.payload)
        pinned = self.app.points.read(point['ref'])
        self.assertEqual(pinned['snapshot']['selection']['id'], '0')
        self.assertNotIn('full', pinned)
        self.assertEqual(self.app.points.read(point['ref'], since=point['rev'])['changed'], False)
        echo = {'consumer': 'FHA', 'rev': point['rev'], 'target': target(snapshot)}
        receipt = self.app.points.acknowledge(echo, ref=point['ref'])
        self.assertTrue(receipt['matched'])
        echo['target']['server'] = '19'
        with self.assertRaises(BlockingIOError):
            self.app.points.acknowledge(echo, ref=point['ref'])

    def test_view_receipt_becomes_stale_after_selection_changes(self):
        snapshot = self.app.select(self.payload)
        self.app.points.acknowledge({'consumer': 'FHA', 'rev': snapshot['rev'], 'target': target(snapshot)})
        self.payload['step'] = '1'
        current = self.app.select(self.payload)
        self.assertNotEqual(current['rev'], self.app.points.receipt(session='browser')['rev'])
        with self.assertRaises(BlockingIOError):
            self.app.points.create({'session': 'browser', 'rev': snapshot['rev']})

    def test_pinned_tcl_range_returns_only_requested_lines(self):
        self.catalog.contracts['e'*64] = (self.root/'contract.json', {'graph_metadata': 'one\ntwo\nthree\nfour'})
        snapshot = self.app.select(self.payload)
        point = self.app.points.create({'session': 'browser', 'rev': snapshot['rev'], 'lines': [2, 3]})
        result = self.app.points.read(point['ref'], kind='tcl')
        self.assertEqual(result['data']['lines'], ['two', 'three'])
        with self.assertRaises(ValueError):
            self.app.points.create({'session': 'browser', 'rev': snapshot['rev'], 'lines': [2, 99]})

    def test_point_routing_is_bound_to_its_server_not_the_current_picker(self):
        other = App(self.catalog, self.root/'other', server_id='9')
        a = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.app))
        b = ThreadingHTTPServer(('127.0.0.1', 0), handler(other))
        threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (a, b)]
        for thread in threads:thread.start()
        connections = Connections(self.root/'hub')
        connections.records = {s: {'id': s, 'name': s, 'host': 'example.com'} for s in ('3', '9')}
        addresses = {'3': f'http://127.0.0.1:{a.server_port}', '9': f'http://127.0.0.1:{b.server_port}'}
        hub = Hub(connections)
        try:
            with patch.object(connections, 'endpoint', side_effect=lambda server: addresses[server]):
                raw, _, _ = hub.forward('POST', '/api/select', {'server': '9'}, self.payload.copy())
                snapshot = json.loads(raw)
                self.assertEqual(snapshot['server'], '9')
                raw, _, _ = hub.forward('POST', '/api/points', {'server': '9'},
                                       {'session': 'browser', 'rev': snapshot['rev']})
                point = json.loads(raw)
                hub.state['selected'] = '3'
                raw, _, _ = hub.forward('GET', '/api/points/'+point['ref'], {'server': '3'})
                self.assertEqual(json.loads(raw)['snapshot']['server'], '9')
        finally:
            for server in (a, b):server.shutdown();server.server_close()
            for thread in threads:thread.join()

    def test_python_client_returns_changes_and_acknowledges_exact_target(self):
        self.app.select(self.payload)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.app))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = InspectorClient(f'http://127.0.0.1:{server.server_port}')
            first = client.current()
            second = client.current()
            self.assertFalse(second['changed'])
            self.assertEqual(self.app.points.receipt(session='browser')['target'], target(first))
            self.payload['step'] = '1'
            self.app.select(self.payload)
            changed = client.current()
            self.assertEqual(changed['patch']['selection']['id'], '1')
            self.assertEqual(client.state['selection']['id'], '1')
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_read_only_gateway_cannot_update_keys_or_start_jobs(self):
        connections = Connections(self.root/'hub')
        connections.records = {'3': {'id': '3', 'name': '3', 'host': 'example.com'}}
        hub = Hub(connections)
        server = ThreadingHTTPServer(('127.0.0.1', 0), hub_handler(hub, agent_only=True))
        thread = threading.Thread(target=server.serve_forever, daemon=True);thread.start()
        try:
            for path in ('/api/servers/key', '/api/benchmark', '/api/select'):
                request = Request(f'http://127.0.0.1:{server.server_port}'+path,
                                  data=b'{"id":"3"}', headers={'Content-Type': 'application/json'})
                with self.assertRaises(HTTPError) as error:
                    urlopen(request)
                self.assertEqual(error.exception.code, 403)
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_key_upload_is_local_private_and_does_not_overwrite_previous_key(self):
        key = self.root/'example'
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(key)], check=True)
        connections = Connections(self.root/'hub')
        row = connections.add({'name': 'test server', 'port': 37070,
            'key_base64': base64.b64encode(key.read_bytes()).decode()})
        record = connections.records[row['id']]
        saved = Path(record['identity'])
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertIsNone(auth_info(saved)['expires_at'])
        self.assertNotIn('identity', connections.public(row['id']))
        with patch.object(connections, 'connect', return_value={'status': 'checked'}):
            connections.update_key(row['id'], {'key_base64': base64.b64encode(key.read_bytes()).decode()})
        self.assertTrue(saved.exists())
        self.assertNotEqual(saved, Path(record['identity']))
        with self.assertRaises(ValueError):
            connections.add({'name': 'duplicate', 'port': 37070, 'key_base64': ''})
        self.assertEqual(classify_error('REMOTE HOST IDENTIFICATION HAS CHANGED'), 'host_key_changed')

    def test_renewal_runs_only_the_host_configured_command_and_checks_connection(self):
        connections = Connections(self.root/'hub')
        command = ['/usr/local/bin/example-renewer', '--profile', '3']
        connections.records = {'3': {'renew_command': command}}
        with patch('tplmachine.inspector.connections.subprocess.run') as run, \
                patch.object(connections, 'connect', return_value={'verified': True}) as connect:
            run.return_value.returncode = 0
            self.assertEqual(connections.renew('3'), {'verified': True})
            self.assertEqual(run.call_args.args[0], command)
            self.assertNotIn('shell', run.call_args.kwargs)
            connect.assert_called_once_with('3')
            connect.reset_mock()
            run.return_value.returncode = 1
            with self.assertRaises(RuntimeError):
                connections.renew('3')
            connect.assert_not_called()


if __name__ == '__main__':
    unittest.main()
