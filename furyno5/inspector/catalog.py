"""Bounded metadata inspection. No package code, weights or EDFs are executed."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from .mapping import digest, plan_identity
from .optimization import read_optimization

JSON_LIMIT = 64 * 1024**2
NESTED_LIMIT = 1024**3


def read_json(path):
    if path.is_symlink() or path.stat().st_size > JSON_LIMIT:
        raise ValueError('JSON symlink/size rejected')
    return json.loads(path.read_bytes())


def document(archive, name):
    info = archive.getinfo(name)
    if info.file_size > JSON_LIMIT:
        raise ValueError('Archive metadata exceeds 64 MiB')
    return json.loads(archive.read(name))


def refs(value):
    if isinstance(value, dict):
        if set(value) == {'node'}:
            yield value['node']
        else:
            for item in value.values():
                yield from refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from refs(item)


class Catalog:
    def __init__(self, roots, tcl_roots=()):
        self.roots = [Path(p).expanduser().resolve() for p in roots]
        self.tcl_roots = [Path(p).expanduser().resolve() for p in tcl_roots]
        self.paths = {}
        self.cache = {}
        self.contracts = {}
        self.refresh()

    def refresh(self):
        self.paths = {}
        for root in self.roots:
            def packages():
                if root.is_file():
                    yield root
                    return
                for directory, names, files in os.walk(root):
                    names[:] = [n for n in names if n not in ('.git', '.venv', 'venv', 'node_modules', '__pycache__', 'site-packages')]
                    for name in files:
                        if name.endswith('.fxbx'):
                            yield Path(directory)/name
            for p in packages():
                if p.is_symlink() or not p.resolve().is_relative_to(root if root.is_dir() else root.parent):
                    continue
                self.paths[sha256(str(p).encode()).hexdigest()[:20]] = p
        if len(self.paths) > 10000:
            raise ValueError('More than 10000 packages; narrow --root')
        self.contracts = {}
        for root in self.tcl_roots:
            for number, p in enumerate(root.rglob('contract.json')):
                if number >= 100000:
                    raise ValueError('Too many contracts; narrow --tcl-root')
                if not p.resolve().is_relative_to(root):
                    continue
                try:
                    data = read_json(p)
                    if data.get('edf_sha256'):
                        self.contracts[data['edf_sha256']] = (p, data)
                except (OSError, ValueError, TypeError):
                    continue
        self.cache.clear()

    def listing(self):
        return [{'id': k, 'name': p.stem, 'path': str(p), 'size_bytes': p.stat().st_size}
                for k, p in sorted(self.paths.items(), key=lambda item: str(item[1]))]

    def inspect(self, model_id):
        path = self.paths[model_id]
        receipt = Path(str(path)+'.optimization.json')
        receipt_stamp = (receipt.lstat().st_mtime_ns,receipt.lstat().st_size) if receipt.exists() or receipt.is_symlink() else None
        stamp = (path.stat().st_mtime_ns, path.stat().st_size, receipt_stamp)
        if model_id in self.cache and self.cache[model_id][0] == stamp:
            return self.cache[model_id][1]
        sidecar = Path(str(path) + '.inspector.json')
        mapping = read_json(sidecar) if sidecar.is_file() else None
        with zipfile.ZipFile(path) as archive:
            components = self._components(archive, '', mapping, 0, [0])
            manifest = document(archive, 'manifest.json')
        identity = digest({'manifest': manifest, 'components': [c['identity'] for c in components]})
        result = {'id': model_id, 'name': manifest.get('model', {}).get('name', path.stem),
                  'path': str(path), 'identity': identity, 'size_bytes': stamp[1],
                  'provenance': manifest.get('provenance', {}),
                  'compatibility': manifest.get('compatibility', manifest.get('versions', {})),
                  'components': components,
                  'inspection': 'metadata only; runtime archive integrity is verified by fxbX before execution'}
        optimization = read_optimization(path)
        if optimization:
            result['optimization'] = optimization
            if optimization['status'] == 'matched':
                regions = optimization['record']['summary'].get('compiler_regions',[])
                for region in regions[:16] if isinstance(regions,list) else []:
                    if not isinstance(region,dict):
                        continue
                    scope = region.get('scope')
                    if not isinstance(scope,str) or not 0 < len(scope) <= 140:
                        continue
                    for component in components:
                        if component['kind'] != 'sdk-replay':
                            continue
                        for entry in component['entries'].values():
                            for step in entry['steps']:
                                if step['kernel'] == region.get('request_key'):
                                    step.update(scope=scope,scope_origin='package-hash-bound FHA compiler receipt')
        self.cache[model_id] = stamp, result
        return result

    def _components(self, archive, prefix, mapping, depth, budget):
        if depth > 3 or len(archive.infolist()) > 100000:
            raise ValueError('Nested package depth/member limit exceeded')
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError('Duplicate archive members')
        manifest = document(archive, 'manifest.json')
        if 'fxbex.provenance.json' in members:
            producer = document(archive, 'fxbex.provenance.json')
            plan = producer.get('execution_plan')
            if plan:
                if producer.get('execution_plan_sha256') != digest(plan):
                    raise ValueError('Execution plan fingerprint mismatch')
                return [self._native(plan, prefix or 'model', mapping)]
            if producer.get('graph_plan'):
                plan = producer['graph_plan']
                return [{'id': prefix or 'model', 'kind': 'native-graph', 'identity': digest(plan),
                         'entries': {'forward': {'steps': [{'id': '0', 'kernel': 'graph',
                           'scope': '', 'inputs': plan.get('inputs', []), 'outputs': plan.get('outputs', []),
                           'original_nodes': [], 'mapping_status': 'graph metadata only'}], 'edges': []}},
                         'kernels': {'graph': {'edf_sha256': plan.get('edf_sha256'),
                           'member': plan.get('kernel', {}).get('file'),
                           'tcl': self._tcl(plan.get('edf_sha256'))}}, 'tensors': {}}]
        if 'execution_plan.json' not in members:
            return [{'id': prefix or 'model', 'kind': 'opaque-native', 'identity': digest(manifest),
                     'entries': {}, 'kernels': {}, 'tensors': {}, 'missing': 'No public execution plan'}]
        plan = document(archive, 'execution_plan.json')
        components = []
        if plan.get('format') == 'sdk-runnable':
            steps, kernels = [], {}
            for index, item in enumerate(plan.get('steps', [])):
                args = item.get('args', {})
                nodes = args.get('nodes', [])
                key = item.get('key', str(index))
                original = [{**n, 'inputs': list(refs([n.get('args'), n.get('kwargs')]))} for n in nodes]
                steps.append({'id': str(index), 'kernel': key, 'scope': '',
                              'inputs': [n['name'] for n in nodes if n.get('op') == 'placeholder'],
                              'outputs': [n['name'] for n in nodes if n.get('op') == 'output'],
                              'original_nodes': original, 'mapping_status': 'exact recorded SDK compile request'})
                kernels[key] = {'member': item.get('path'), 'edf_sha256': item.get('sha256'),
                                'execution_kind': 'sdk_runnable', 'tcl': self._tcl(item.get('sha256'))}
            from .macros import recorded_macros
            entries={'compile requests': {'steps': steps, 'edges': [],'note':'Unique SDK compile requests; runtime order is not retained for this entry.'}}
            try:
                macro=recorded_macros(archive,plan,steps,document) if not prefix else None
                if macro:
                    for key,tcl in macro.pop('kernel_tcl').items():kernels[key]['tcl']=tcl
                    entries={'forward':macro,**entries}
            except (ValueError,KeyError,TypeError) as error:
                entries['compile requests']['note']+=' Macro mapping rejected: '+str(error)[:160]
            components.append({'id': prefix or 'model', 'kind': 'sdk-replay', 'identity': digest(plan),
                               'entries': entries,
                               'kernels': kernels, 'tensors': {},
                               'missing': 'Recorded compile requests are unique graph templates; inter-request runtime order is not retained.'})
        for name in members:
            if not name.endswith(('.fxbx', '.fxb')):
                continue
            info = archive.getinfo(name)
            budget[0] += info.file_size
            if info.file_size > NESTED_LIMIT or budget[0] > 2 * 1024**3:
                components.append({'id': prefix + name, 'kind': 'nested-size-limit',
                                   'identity': digest({'member': name, 'crc': info.CRC}),
                                   'entries': {}, 'kernels': {}, 'tensors': {}, 'missing': 'Nested inspection size limit'})
                continue
            with tempfile.SpooledTemporaryFile(max_size=16 * 1024**2) as stream:
                with archive.open(name) as source:
                    shutil.copyfileobj(source, stream, length=1024**2)
                stream.seek(0)
                with zipfile.ZipFile(stream) as nested:
                    components.extend(self._components(nested, prefix + name + '/', None, depth + 1, budget))
        return components or [{'id': prefix or 'model', 'kind': 'adapter', 'identity': digest(plan),
                              'entries': {}, 'kernels': {}, 'tensors': {},
                              'missing': 'Adapter package has no retained execution graph'}]

    def _tcl(self, edf_sha):
        found = self.contracts.get(edf_sha)
        if not found:
            return {'status': 'unavailable', 'reason': 'No retained TCL bound to this EDF SHA-256'}
        path, contract = found
        source = contract.get('graph_metadata')
        if isinstance(source, str) and source.strip():
            return {'status': 'available', 'text': source, 'sha256': sha256(source.encode()).hexdigest(),
                    'contract': str(path), 'rule': contract.get('tcl_rule'),
                    'source_scope': contract.get('source_scope','retained public source')}
        return {'status': 'unavailable', 'reason': 'Contract has no public TCL source', 'contract': str(path)}

    def _native(self, plan, component, mapping):
        identity = plan_identity(plan)
        valid = mapping and mapping.get('schema') == 'furyno5.inspector-map.v1' and mapping.get('plan_identity') == identity
        nodes = {n['name']: n for n in mapping['nodes']} if valid else {}
        regions = mapping['regions'] if valid else []
        kernels = {k: {**v, 'tcl': self._tcl(v.get('edf_sha256'))} for k, v in plan['kernels'].items()}
        for region in regions:
            key = region['kernel']
            if key in kernels and region.get('tcl') and region.get('edf_sha256') == kernels[key]['edf_sha256']:
                kernels[key]['tcl'] = {'status': 'available', 'text': region['tcl'],
                                       'sha256': sha256(region['tcl'].encode()).hexdigest(), 'origin': 'bound producer sidecar'}
        entries = {}
        for name, entry in plan['entries'].items():
            steps, edges, producers = [], [], {}
            for i, step in enumerate(entry['steps']):
                groups = [r for r in regions if r['kernel'] == step['kernel'] and set(r['outputs']) & set(step['outputs'])]
                original_names = list(dict.fromkeys(n for r in groups for n in r['original_nodes']))
                steps.append({**step, 'id': str(i), 'original_nodes': [nodes[n] for n in original_names if n in nodes],
                              'mapping_basis': list(dict.fromkeys(r.get('mapping_basis', '') for r in groups)),
                              'mapping_status': 'producer group boundaries' if groups else 'retained tensor/scope boundary; exact original nodes unavailable'})
                for tensor in step['inputs']:
                    if tensor in producers:
                        edges.append({'source': str(producers[tensor]), 'target': str(i), 'tensor': tensor})
                producers.update({tensor: i for tensor in step['outputs']})
            entries[name] = {**entry, 'steps': steps, 'edges': edges,
                             'count_scope': 'logical_execution_plan',
                             'note': '보존된 논리 실행 계획입니다. 준비된 replay/merge 경로의 실제 호출 수와 다를 수 있으며, 구간 trace는 별도 진단 실행입니다.'}
        return {'id': component, 'kind': 'execution-plan', 'identity': identity,
                'source_identity': plan.get('source_identity'), 'entries': entries,
                'kernels': kernels, 'tensors': plan.get('tensors', {}),
                'mapping': 'verified sidecar' if valid else 'sidecar missing or stale',
                'graph_stage': mapping.get('graph_stage') if valid else None}


def context_text(model, component, entry, step, performance=None):
    c = next(c for c in model['components'] if c['id'] == component)
    recipe = c['entries'][entry]
    selected = next((s for s in recipe['steps'] if s['id'] == str(step)), None)
    measurements = [{key: p.get(key) for key in ('job_id', 'status', 'component', 'entry', 'first_ms',
                    'warm_median_ms', 'warm_p95_ms', 'timing_scope', 'trace_sha256')}
                    for p in (performance or [])]
    for measurement, raw in zip(measurements, performance or []):
        measurement['npu_coverage'] = raw.get('trace', {}).get('coverage', {}).get('status', 'unknown')
        measurement['cpu_route_events'] = raw.get('trace', {}).get('cpu_route_events')
        measurement['input_kind'] = raw.get('input_scope', {}).get('kind')
        measurement['profile'] = raw.get('trace', {}).get('device_profile')
        row = next((r for r in raw.get('trace', {}).get('steps', []) if r['step'] == str(step)), None)
        if row:
            measurement['selected_device_us'] = row.get('device_union_us')
    value = {'schema': 'furyno5.inspector-context.v1', 'model': model['name'],
             'package': model['path'], 'artifact_metadata_identity': model['identity'],
             'component': component, 'entry': entry, 'view': 'execution graph',
             'selection': selected, 'performance': measurements,
             'graph_scope': c.get('missing') or c.get('graph_stage')}
    if model.get('optimization'):
        value['optimization'] = model['optimization']
    if selected:
        value['kernel'] = c['kernels'][selected['kernel']]
        value['tensors'] = {n: c['tensors'].get(n) for n in selected['inputs'] + selected['outputs'] if isinstance(n, str)}
    return value
