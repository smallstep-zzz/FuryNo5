"""Probe installed Core ATen overloads with real CPU inputs and FuryNo5 preflight."""
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
import tempfile
from unittest.mock import patch

from .core_aten import inference_scope
from .core_aten_fixtures import fixture, no_inference_fixture
from ..io import read_json, write_json


def opinfo_index():
    try:
        from torch.testing._internal.common_methods_invocations import op_db
    except ImportError as exc:
        raise RuntimeError('PyTorch OpInfo fixtures are unavailable. Install expecttest in the probe environment.') from exc
    index = defaultdict(list)
    for entry in op_db:
        for name in {entry.name, entry.aten_name} - {None, ''}:
            index[name].append(entry)
    return index


def _samples(torch, op, dtype, entries):
    sample = fixture(torch, str(op), dtype) if torch.Tag.core in op.tags else None
    if sample is not None:
        yield 'synthetic', *sample
    for entry in entries:
        if dtype not in entry.supported_dtypes('cpu'):
            continue
        for sample in islice(entry.sample_inputs('cpu', dtype, requires_grad=False), 12):
            yield f'OpInfo:{entry.name}', (sample.input, *sample.args), sample.kwargs


def _error(exc):
    return f'{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ""}'[:400]


def _tensor_contract(tensor):
    return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'stride': list(tensor.stride())}


def _case(torch, op, args, kwargs, temporary, output_layout):
    from ..edf_export import EDFExportError
    from ..execution_plan import export_model
    from torch.utils._pytree import tree_flatten, tree_unflatten

    leaves, spec = tree_flatten((args, kwargs))
    indices = [i for i, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
    inputs = tuple(leaves[i] for i in indices)

    class Operator(torch.nn.Module):
        def forward(self, *values):
            bound = list(leaves)
            for i, value in zip(indices, values):
                bound[i] = value
            positional, keywords = tree_unflatten(bound, spec)
            return op(*positional, **keywords)

    case = {'inputs': [_tensor_contract(tensor) for tensor in inputs]}
    try:
        exported = torch.export.export(Operator().eval(), inputs, strict=False)
    except Exception as exc:
        return case | {'status': 'capture_failed', 'reason': _error(exc)}
    captured = [str(node.target) for node in exported.graph.nodes if node.op == 'call_function']
    case['captured_targets'] = captured
    if str(op) not in captured:
        return case | {'status': 'capture_rewritten'}
    output = Path(temporary) / 'probe.fxbx'
    try:
        result = export_model(exported, inputs, output, preflight_only=True, region_fusion='off',
                              output_layout=output_layout,
                              source_metadata={'architecture': 'core_aten_single_overload_probe'})
    except EDFExportError as exc:
        report_path = output.with_name('probe.fxbx.plan') / 'preflight.json'
        blockers = read_json(report_path).get('first_failures', []) if report_path.is_file() else []
        status = 'rule_or_contract_gap' if exc.code == 'EXECUTION_RULE_GAP' else 'binding_or_contract_gap'
        return case | {'status': status, 'code': exc.code, 'reason': _error(exc), 'blockers': blockers[:2]}
    except (RuntimeError, TypeError, ValueError, LookupError) as exc:
        return case | {'status': 'probe_error', 'reason': _error(exc)}
    if result['status'] != 'admitted_not_compiled' or output.exists():
        raise AssertionError('unexpected compilation or output in preflight')
    return case | {'status': 'metadata_admitted', 'planned_kernels': result['unique_kernels']}


def _sample_results(torch, op, dtype, entries, trials, output_layout):
    from torch.utils._pytree import tree_flatten

    seen = set()
    attempts = []
    cases = []
    eligible = []
    generator = iter(_samples(torch, op, dtype, entries))
    for _ in range(32):
        try:
            source, args, kwargs = next(generator)
        except StopIteration:
            break
        except Exception as exc:
            attempts.append(_error(exc))
            break
        leaves, tree = tree_flatten((args, kwargs))
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        if any(t.device.type != 'cpu' or t.layout != torch.strided or t.numel() > 262144 for t in tensors):
            continue
        key = (repr(tree), tuple(
            (tuple(t.shape), t.dtype, t.stride()) if isinstance(t, torch.Tensor) else repr(t) for t in leaves
        ))
        if key in seen:
            continue
        seen.add(key)
        try:
            # Call the precise overload, not a Python alias that can dispatch elsewhere.
            op(*args, **kwargs)
        except (RuntimeError, TypeError, ValueError, IndexError) as exc:
            attempts.append(_error(exc))
            continue
        # OpInfo often starts with scalar or empty cases: prefer ordinary tensors.
        priority = (any(t.numel() == 0 for t in tensors),
                    not any(t.ndim >= 2 and t.numel() > 1 for t in tensors),
                    sum(t.ndim == 0 or not t.is_contiguous() for t in tensors))
        eligible.append((priority, source, args, kwargs))
    eligible.sort(key=lambda sample: sample[0])
    for _, source, args, kwargs in eligible[:trials]:
        with tempfile.TemporaryDirectory(prefix='furyno5-aten-') as directory:
            case = _case(torch, op, args, kwargs, directory, output_layout)
        cases.append({'dtype': str(dtype).removeprefix('torch.'), 'fixture': source} | case)
    return cases, attempts[:2]


def _status(cases):
    statuses = {case['status'] for case in cases}
    if not statuses:
        return 'no_valid_cpu_fixture'
    if statuses == {'metadata_admitted'}:
        return 'metadata_admitted'
    if 'metadata_admitted' in statuses:
        return 'mixed_results'
    if statuses & {'rule_or_contract_gap', 'binding_or_contract_gap'}:
        return 'blocked_for_tested_inputs'
    if 'probe_error' in statuses:
        return 'probe_error'
    if 'capture_failed' in statuses:
        return 'capture_failed'
    return 'capture_rewritten'


def probe(baseline, *, dtypes, trials=1, selected=(), output_layout='preserve'):
    import torch
    from fxbx import ExecutionFXB
    from torch._dynamo import reset

    rows = [row for row in baseline['operators'] if not selected or row['operator'] in selected]
    missing = set(selected) - {row['operator'] for row in rows}
    if missing:
        raise ValueError('Unknown overloads in selected inventory: ' + ', '.join(sorted(missing)))
    index = opinfo_index()
    results = []
    with (
        torch.random.fork_rng(devices=[]),
        torch.no_grad(),
        patch('tplmachine.execution_plan._compile_groups', side_effect=AssertionError('probe must not compile')),
        patch.object(ExecutionFXB, '__init__', side_effect=AssertionError('probe must not load NPU')),
    ):
        torch.random.default_generator.manual_seed(0)
        for row in rows:
            op_name = row['operator']
            if row['scope'] == 'excluded_training_only':
                results.append(row | {'status': 'excluded_training_only', 'cases': []})
                continue
            reason = no_inference_fixture(op_name)
            if reason:
                results.append(row | {'status': 'requires_training_attributes', 'reason': reason, 'cases': []})
                continue
            _, packet, name = op_name.split('.')
            op = getattr(getattr(torch.ops.aten, packet), name)
            if not row.get('core', True) and op._schema.is_mutable:
                results.append(row | {'status': 'requires_mutation_fixture', 'cases': []})
                continue
            cases, skipped = [], {}
            for dtype in dtypes:
                entries = index.get(packet, ()) if inference_scope(op_name) == 'inference' else ()
                checks, errors = _sample_results(torch, op, getattr(torch, dtype), entries, trials, output_layout)
                cases.extend(checks)
                if not checks:
                    skipped[dtype] = errors or ['no matching CPU fixture']
            results.append(row | {'status': _status(cases), 'cases': cases, 'untested_dtypes': skipped})
            reset()
    try:
        consumer_version = version('fxbx')
    except PackageNotFoundError:
        consumer_version = None
    return {'schema': 'furyno5.core-aten-probe.v1', 'torch_version': str(torch.__version__),
            'fxbx_version': consumer_version, 'baseline_sha256': baseline['operators_sha256'],
            'inventory': 'all_aten' if baseline['schema'] == 'tclmachine.aten-registry.v1' else 'core_aten',
            'dtypes': list(dtypes), 'max_cases_per_dtype': trials, 'selected_overloads': len(rows),
            'output_layout': output_layout,
            'compilation': 'not_run', 'npu_execution': 'not_run',
            'status_counts': dict(Counter(row['status'] for row in results)), 'operators': results}


def write_reports(out, result):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'probe.json', result)
    title = 'ATen' if result['inventory'] == 'all_aten' else 'Core ATen'
    lines = [f'# FuryNo5 {title} preflight', '', f"Torch {result['torch_version']} · fxbX {result['fxbx_version']}",
             'CPU cases and metadata admission only. EDF compilation and NPU execution were not run.', '']
    lines.extend(f'- {status}: {count}' for status, count in sorted(result['status_counts'].items()))
    lines += ['',
             '| Overload | Result | CPU cases | First blocker |', '|---|---|---:|---|']
    for row in result['operators']:
        cases = row['cases']
        first = next((case['blockers'][0]['reason'] if case.get('blockers') else
                      (case.get('code') or case['reason']) for case in cases
                      if case.get('code') or case.get('reason')), row.get('reason', ''))
        first = first.replace('|', '\\|').replace('\n', ' ')[:160]
        lines.append(f"| `{row['operator']}` | {row['status']} | {len(cases)} | {first} |")
    filename = 'ATEN_PROBE.md' if result['inventory'] == 'all_aten' else 'CORE_ATEN_PROBE.md'
    (out / filename).write_text('\n'.join(lines) + '\n', encoding='utf-8')
