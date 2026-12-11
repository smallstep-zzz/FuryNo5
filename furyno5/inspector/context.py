"""Small semantic snapshots, merge-patch deltas and explicit detail requests."""
import json
import re

from .mapping import digest


def compact(full, model):
    component = next(c for c in model['components'] if c['id'] == full['component'])
    entry = component['entries'][full['entry']]
    selected = full.get('selection')
    measurements = [p for p in full.get('performance', [])
                    if p.get('component') == full['component'] and p.get('entry') == full['entry']
                    and p.get('status') == 'measured']
    latest = measurements[0] if measurements else None
    snapshot = {'schema': 'inspector.ctx.v2', 'server': full.get('server_id', 'local'),
                'model': {'id': model['id'], 'name': model['name'][:80],
                'artifact': model['identity'][:16]}, 'component': full['component'][:160],
                'entry': full['entry'][:48], 'view': full['view'][:64],
                'graph': {'kind': component['kind'], 'steps': len(entry['steps']), 'kernels': len({s['kernel'] for s in entry['steps']}),
                          'count_scope': entry.get('count_scope') or ('unique_compile_requests' if component['kind'] == 'sdk-replay' else 'execution_entry_steps')},
                'selection': None, 'detail': '/api/context/detail'}
    if full.get('visible_filter'):
        snapshot['filter'] = full['visible_filter'][:100]
    visible = full.get('visible_steps') or []
    if visible:
        snapshot['viewport'] = {'count': len(visible), 'first': visible[0], 'last': visible[-1]}
    if selected:
        kernel = component['kernels'][selected['kernel']]
        original_ops=[n for n in selected.get('original_nodes',[]) if n.get('op') in ('call_function','call_method','call_module')]
        ops = list(dict.fromkeys(n['target'] for n in original_ops))
        output = selected.get('outputs') or []
        spec = component['tensors'].get(output[0], {}) if output and isinstance(output[0], str) else {}
        snapshot['selection'] = {'id': selected['id'], 'kernel': selected['kernel'],
            'scope': selected.get('scope', '')[:140], 'original_ops': ops[:4],
            'original_op_count': len(original_ops),
            'calls_in_entry': None if entry.get('count_scope') == 'logical_execution_plan' or (component['kind'] == 'sdk-replay' and entry.get('count_scope')!='recorded_macro_dispatch') else sum(s['kernel'] == selected['kernel'] for s in entry['steps']),
            'tcl': kernel.get('tcl', {}).get('status', 'unavailable'),
            'mapping': 'retained' if ops else 'boundary_only'}
        if spec.get('shape'):
            snapshot['selection']['output'] = f"{spec.get('dtype')}[{','.join(map(str, spec['shape']))}]"[:100]
    if latest:
        snapshot['measurement'] = {k: latest.get(k) for k in ('job_id', 'first_ms', 'warm_median_ms', 'warm_p95_ms',
                                                           'npu_coverage', 'cpu_route_events', 'selected_device_us', 'input_kind')}
        for key, value in snapshot['measurement'].items():
            if isinstance(value, float):
                snapshot['measurement'][key] = round(value, 3)
        if latest.get('profile'):
            snapshot['measurement']['profile_available'] = True
            snapshot['measurement']['profiled_device_ms'] = round(latest['profile']['device_busy_us']/1000, 3)
    optimization = full.get('optimization') or {}
    if optimization:
        snapshot['optimization'] = {'status':optimization['status']}
        if optimization['status'] == 'matched':
            record = optimization['record']
            snapshot['optimization'].update(id=optimization['id'], decision=record['review']['decision'],
                npu_graphs=record['verification']['confirmed_graphs'], fixtures=len(record['verification']['fixtures']))
            mode = record['verification'].get('numerical_mode')
            if mode:
                snapshot['optimization']['numerical_mode'] = mode
            granularity = record['summary'].get('granularity',{})
            counts = granularity.get('whole_model_outer_calls',{}) if isinstance(granularity,dict) else {}
            calls = counts.get('candidate') if isinstance(counts,dict) else None
            if type(calls) is int and 0 < calls < 1_000_000:
                snapshot['optimization']['runtime_calls'] = calls
    # A byte budget is deterministic; it is not an exact model tokenizer count.
    def size():
        return len(json.dumps(snapshot, ensure_ascii=False, separators=(',', ':')).encode())
    if size() > 1400:
        snapshot.pop('viewport', None)
        snapshot.pop('filter', None)
        if snapshot['selection']:
            snapshot['selection']['original_ops'] = snapshot['selection']['original_ops'][:1]
            snapshot['selection']['scope'] = snapshot['selection']['scope'][-80:]
    while size() > 1360:
        selected = snapshot.get('selection')
        if selected and selected.get('original_ops'):
            selected['original_ops'].pop()
        elif selected and len(selected.get('scope', '')) > 16:
            selected['scope'] = selected['scope'][len(selected['scope']) // 2:]
        elif len(snapshot['component']) > 32:
            snapshot['component'] = '…' + snapshot['component'][-len(snapshot['component']) // 2:]
        elif len(snapshot['model']['name']) > 16:
            snapshot['model']['name'] = snapshot['model']['name'][:len(snapshot['model']['name']) // 2]
        elif selected and 'output' in selected:
            selected.pop('output')
        elif selected and len(selected['kernel']) > 32:
            selected['kernel'] = selected['kernel'][:32]
        else:
            snapshot.pop('measurement', None)
            break
    snapshot['rev'] = digest(snapshot)[:20]
    return snapshot


def merge_patch(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict):
        return after
    result = {key: None for key in before.keys() - after.keys()}
    for key, value in after.items():
        if key not in before:
            result[key] = value
        elif before[key] != value:
            result[key] = merge_patch(before[key], value)
    return result


def delta(current, previous=None, since=None):
    if since == current['rev']:
        return {'rev': current['rev'], 'changed': False}
    if previous is None:
        return {'reset': True, 'snapshot': current} if since else current
    return {'base': previous['rev'], 'rev': current['rev'],
            'patch': merge_patch({k: v for k, v in previous.items() if k != 'rev'},
                                 {k: v for k, v in current.items() if k != 'rev'})}


def detail(full, model, kind, *, offset=0, limit=40):
    component = next(c for c in model['components'] if c['id'] == full['component'])
    entry = component['entries'][full['entry']]
    selected = full.get('selection')
    if kind == 'overview':
        groups = {}
        for step in entry['steps']:
            scope = step.get('scope') or 'unscoped'
            match = re.match(r'^(.*?\.layers?\.\d+)', scope)
            scope = scope if entry.get('count_scope')=='recorded_macro_dispatch' else match[1] if match else '.'.join(scope.split('.')[:2])
            group = groups.setdefault(scope, {'steps': 0, 'kernels': set()})
            group['steps'] += 1
            group['kernels'].add(step['kernel'])
        return {'kind': component['kind'], 'count_scope': entry.get('count_scope') or ('unique_compile_requests' if component['kind'] == 'sdk-replay' else 'execution_entry_steps'),
                'modules_total': len(groups), 'offset': offset,
                'modules': [{'scope': name, 'steps': group['steps'], 'kernels': len(group['kernels'])}
                            for name, group in list(groups.items())[offset:offset + limit]],
                'next_offset': offset + limit if offset + limit < len(groups) else None}
    if kind == 'identity':
        return {**{k: model.get(k) for k in ('id', 'name', 'path', 'identity', 'provenance', 'compatibility')},
                'component': full['component'], 'entry': full['entry']}
    if kind == 'metrics':
        measurements = full.get('performance', [])
        return {'total': len(measurements), 'measurements': measurements[offset:offset + limit]}
    if kind == 'profile':
        latest = next((p for p in full.get('performance', []) if p.get('component') == full['component']
                       and p.get('entry') == full['entry'] and p.get('status') == 'measured'), None)
        if not latest or not latest.get('profile'):
            return {'status': 'unavailable', 'next_action': 'Run an NPU benchmark with the current FuryFast worker'}
        profile = latest['profile']
        return {**profile, 'job_id': latest['job_id'], 'trace_sha256': latest.get('trace_sha256'),
                'hotspots': profile['hotspots'][offset:offset+limit]}
    if kind == 'optimization':
        return full.get('optimization', {'status':'unavailable'})
    if not selected:
        return {'selection': None}
    if kind == 'ops':
        nodes = selected.get('original_nodes', [])
        return {'total': len(nodes), 'offset': offset,
                'nodes': [{k: v for k, v in node.items() if k not in ('source', 'stack_trace')}
                          for node in nodes[offset:offset + limit]]}
    if kind == 'tensors':
        return full.get('tensors', {})
    if kind == 'tcl':
        source = full.get('kernel', {}).get('tcl') or {}
        lines = (source.get('text') or '').splitlines()
        return {'status': source.get('status'), 'sha256': source.get('sha256'),
                'source_scope': source.get('source_scope'),
                'total_lines': len(lines), 'offset': offset,
                'lines': lines[offset:offset + limit], 'next_offset': offset + limit if offset + limit < len(lines) else None}
    if kind == 'neighbors':
        edges = [e for e in entry['edges'] if selected['id'] in (e['source'], e['target'])]
        ids = {i for e in edges for i in (e['source'], e['target'])}
        nodes = [{k: s.get(k) for k in ('id', 'kernel', 'scope', 'inputs', 'outputs')}
                 for s in entry['steps'] if s['id'] in ids]
        return {'total_neighbors': len(nodes), 'nodes': nodes[:limit], 'edges': edges[:limit]}
    raise ValueError('kind must be overview, identity, metrics, profile, optimization, ops, tensors, tcl or neighbors')
