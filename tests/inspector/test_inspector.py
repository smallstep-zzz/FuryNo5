from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

from tplmachine.inspector.catalog import Catalog, context_text
from tplmachine.inspector.mapping import digest, plan_identity
from tplmachine.inspector.server import App, handler
from tplmachine.inspector.worker import trace_summary, union_us
from tplmachine.inspector.context import compact, delta, detail


def fixture(root):
    path = root/'tiny.fxbx'
    plan = {'source_identity': {'graph_sha256': 'abc'}, 'source_metadata': {'architecture': 'tiny'},
            'tensors': {'x': {'shape': [16], 'dtype': 'float32', 'stride': [1]}, 'a': {}, 'b': {}},
            'kernels': {'k': {'edf_sha256': 'e' * 64, 'member': 'edfs/a.edf'}},
            'entries': {'forward': {'inputs': ['x'], 'outputs': ['b'], 'steps': [
                {'kernel': 'k', 'inputs': ['x'], 'outputs': ['a'], 'scope': 'encoder'},
                {'kernel': 'k', 'inputs': ['a'], 'outputs': ['b'], 'scope': 'decoder'}]}}}
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('manifest.json', json.dumps({'model': {'name': 'tiny'}}))
        archive.writestr('fxbex.provenance.json', json.dumps({'execution_plan': plan, 'execution_plan_sha256': digest(plan)}))
    return path, plan


class InspectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path, self.plan = fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_graph_dependencies_and_shared_edf(self):
        catalog = Catalog([self.root])
        model = catalog.inspect(next(iter(catalog.paths)))
        entry = model['components'][0]['entries']['forward']
        self.assertEqual(entry['edges'], [{'source': '0', 'target': '1', 'tensor': 'a'}])
        self.assertEqual(len(model['components'][0]['kernels']), 1)
        context = context_text(model, 'model', 'forward', '1')
        self.assertEqual(context['selection']['scope'], 'decoder')
        self.assertEqual(context['kernel']['tcl']['status'], 'unavailable')

    def test_exact_sidecar_and_stale_sidecar(self):
        sidecar = {'schema': 'furyno5.inspector-map.v1', 'plan_identity': plan_identity(self.plan),
                   'nodes': [{'name': 'relu', 'target': 'aten.relu.default'}],
                   'regions': [{'kernel': 'k', 'outputs': ['b'], 'original_nodes': ['relu'],
                                'edf_sha256': 'e'*64, 'tcl': 'test TCL'}]}
        target = Path(str(self.path) + '.inspector.json')
        target.write_text(json.dumps(sidecar))
        catalog = Catalog([self.root])
        c = catalog.inspect(next(iter(catalog.paths)))['components'][0]
        self.assertEqual(c['entries']['forward']['steps'][1]['original_nodes'][0]['target'], 'aten.relu.default')
        self.assertEqual(c['kernels']['k']['tcl']['text'], 'test TCL')
        sidecar['plan_identity'] = 'stale'
        target.write_text(json.dumps(sidecar))
        catalog.refresh()
        c = catalog.inspect(next(iter(catalog.paths)))['components'][0]
        self.assertFalse(c['entries']['forward']['steps'][1]['original_nodes'])

    def test_tcl_links_only_matching_edf_hash(self):
        cache = self.root/'cache'
        cache.mkdir()
        (cache/'contract.json').write_text(json.dumps({'edf_sha256': 'e'*64, 'graph_metadata': 'public TCL',
            'source_scope':'input fragments; native operations not included'}))
        catalog = Catalog([self.path], [cache])
        c = catalog.inspect(next(iter(catalog.paths)))['components'][0]
        self.assertEqual(c['kernels']['k']['tcl']['text'], 'public TCL')
        self.assertEqual(c['kernels']['k']['tcl']['source_scope'],'input fragments; native operations not included')
        self.assertEqual(catalog._tcl('wrong')['status'], 'unavailable')

    def test_replay_nodes_are_exact_and_no_invented_intergraph_edges(self):
        with zipfile.ZipFile(self.path, 'w') as z:
            z.writestr('manifest.json', '{}')
            z.writestr('execution_plan.json', json.dumps({'format': 'sdk-runnable', 'steps': [
                {'key': 'r', 'path': 'a.runnable', 'sha256': 'a'*64, 'args': {'nodes': [
                    {'name': 'x', 'op': 'placeholder', 'target': 'x'},
                    {'name': 'relu', 'op': 'call_function', 'target': 'aten.relu.default', 'args': {'tuple': [{'node': 'x'}]}}]}}]}))
        catalog = Catalog([self.path])
        c = catalog.inspect(next(iter(catalog.paths)))['components'][0]
        e = c['entries']['compile requests']
        self.assertEqual(e['steps'][0]['original_nodes'][1]['inputs'], ['x'])
        self.assertEqual(e['edges'], [])

    def test_plan_tampering_is_rejected(self):
        with zipfile.ZipFile(self.path, 'w') as z:
            z.writestr('manifest.json', '{}')
            z.writestr('fxbex.provenance.json', json.dumps({'execution_plan': self.plan, 'execution_plan_sha256': 'wrong'}))
        catalog = Catalog([self.path])
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            catalog.inspect(next(iter(catalog.paths)))

    def test_same_graph_with_different_package_weights_has_different_identity(self):
        catalog = Catalog([self.path])
        first = catalog.inspect(next(iter(catalog.paths)))['identity']
        with zipfile.ZipFile(self.path, 'w') as z:
            z.writestr('manifest.json', json.dumps({'model': {'name': 'tiny'}, 'weights_sha256': 'changed'}))
            z.writestr('fxbex.provenance.json', json.dumps({'execution_plan': self.plan, 'execution_plan_sha256': digest(self.plan)}))
        catalog.refresh()
        self.assertNotEqual(first, catalog.inspect(next(iter(catalog.paths)))['identity'])

    def test_device_intervals_merge_and_missing_attribution_stays_unknown(self):
        events = [{'ph': 'X', 'ts': 1, 'dur': 10, 'name': 'npu::Task::execution_plan::forward::0::k'},
                  {'ph': 'X', 'ts': 5, 'dur': 10, 'name': 'npu::Task::execution_plan::forward::0::k'}]
        self.assertEqual(union_us(events), 14)
        result = trace_summary(events, [{'kernel': 'k'}, {'kernel': 'k'}])
        self.assertEqual(result['steps'][0]['device_union_us'], 14)
        self.assertIsNone(result['steps'][1]['device_union_us'])

    def test_compact_context_omits_source_and_unchanged_delta_is_small(self):
        catalog = Catalog([self.path])
        model = catalog.inspect(next(iter(catalog.paths)))
        full = context_text(model, 'model', 'forward', '1')
        full.update(view='tcl', visible_filter='', visible_steps=['0', '1'])
        full['kernel']['tcl'] = {'status': 'available', 'text': 'very large source\n' * 10000}
        first = compact(full, model)
        self.assertEqual(first['graph']['count_scope'], 'logical_execution_plan')
        self.assertIsNone(first['selection']['calls_in_entry'])
        encoded = json.dumps(first, ensure_ascii=False, separators=(',', ':')).encode()
        self.assertLessEqual(len(encoded), 1400)
        self.assertNotIn(b'very large source', encoded)
        self.assertEqual(compact(full, model)['rev'], first['rev'])
        self.assertEqual(delta(first, since=first['rev']), {'rev': first['rev'], 'changed': False})
        full['view'] = 'performance'
        second = compact(full, model)
        self.assertEqual(delta(second, first, first['rev'])['patch'], {'view': 'performance'})
        page = detail(full, model, 'tcl', offset=3, limit=2)
        self.assertEqual(page['lines'], ['very large source', 'very large source'])
        self.assertEqual(page['next_offset'], 5)

    def test_text_context_and_cross_origin_protection(self):
        catalog = Catalog([self.path])
        app = App(catalog, self.root/'data')
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(app))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = 'http://127.0.0.1:' + str(server.server_port)
        try:
            payload = {'model': next(iter(catalog.paths)), 'component': 'model', 'entry': 'forward', 'step': '1', 'view': 'tcl'}
            request = Request(base+'/api/select', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request) as response:
                snapshot = json.load(response)
                self.assertEqual(snapshot['selection']['id'], '1')
            with urlopen(base+'/api/context.txt') as response:
                self.assertEqual(json.loads(response.read())['view'], 'tcl')
            request.add_header('Origin', 'https://unrelated.example')
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 403)
            with urlopen(base+'/api/context?since='+snapshot['rev']) as response:
                self.assertFalse(json.load(response)['changed'])
            with self.assertRaises(HTTPError) as error:
                urlopen(base+'/api/context/detail?kind=ops&rev=stale')
            self.assertEqual(error.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_profile_detail_is_on_demand_and_bound_to_selected_entry(self):
        catalog = Catalog([self.path])
        model = catalog.inspect(next(iter(catalog.paths)))
        profile = trace_summary([dict(name='npu0::Task', ph='X', ts=1, dur=5,
            args=dict(uid='1', device_index=0, chip_index=0, stream_id=0))])['device_profile']
        measurement = dict(job_id='proof', status='measured', component='model', entry='forward',
                           trace=dict(device_profile=profile), trace_sha256='a'*64)
        full = context_text(model, 'model', 'forward', '1', [measurement])
        full.update(view='performance', visible_steps=[], visible_filter='')
        snapshot = compact(full, model)
        self.assertTrue(snapshot['measurement']['profile_available'])
        self.assertEqual(snapshot['measurement']['profiled_device_ms'], 0.005)
        self.assertNotIn('hotspots', json.dumps(snapshot))
        page = detail(full, model, 'profile', limit=1)
        self.assertEqual(page['job_id'], 'proof')
        self.assertEqual(page['trace_sha256'], 'a'*64)
        self.assertEqual(page['hotspots'][0]['device_us'], 5)
        full['performance'][0]['entry'] = 'another'
        self.assertEqual(detail(full, model, 'profile')['status'], 'unavailable')


if __name__ == '__main__':
    unittest.main()
