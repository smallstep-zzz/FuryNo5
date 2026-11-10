"""Diagnostic CPU references and one compiler-free retained-FXB replay.

CPU evaluation here is an oracle, never an execution-plan replacement. Runtime
wrappers return the original objects unchanged and retain summaries, not a full
activation dump. Existing package, weights and replay evidence remain read-only.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def compare(actual, expected, atol, rtol):
    import torch
    if actual.shape != expected.shape:
        return {'contract_matches': False, 'actual_shape': list(actual.shape),
                'expected_shape': list(expected.shape), 'actual_dtype': str(actual.dtype),
                'expected_dtype': str(expected.dtype), 'gate_mismatches': actual.numel(),
                'nonidentical': actual.numel()}
    integer = actual.dtype in (torch.int32, torch.int64) and expected.dtype in (torch.int32, torch.int64)
    a, b = (actual.double(), expected.double()) if integer else (actual.float(), expected.float())
    difference = (a-b).abs()
    finite = torch.isfinite(a) & torch.isfinite(b)
    bad = (actual != expected) if integer else ~torch.isclose(a, b, atol=atol, rtol=rtol, equal_nan=False)
    finite_diff = difference[finite]
    return {'contract_matches': actual.dtype == expected.dtype,
            'actual_dtype': str(actual.dtype), 'expected_dtype': str(expected.dtype),
            'comparison': 'exact_integer_values' if integer else 'floating_tolerance',
            'integer_values_equal': bool(torch.equal(actual.to(torch.int64), expected.to(torch.int64))) if integer else None,
            'numel': actual.numel(), 'shape': list(actual.shape),
            'dtype': str(actual.dtype).removeprefix('torch.'),
            'nonidentical': int((actual != expected).sum()), 'gate_mismatches': int(bad.sum()),
            'nonfinite': int((~finite).sum()),
            'max_abs': float(finite_diff.max()) if finite_diff.numel() else None,
            'rmse': float(finite_diff.square().mean().sqrt()) if finite_diff.numel() else None,
            'reference_max_abs': float(b[finite].abs().max()) if finite_diff.numel() else None,
            'first_bad_indices': bad.nonzero()[:5].tolist()}


def flatten(value):
    import torch
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in flatten(item)]
    if isinstance(value, dict):
        return [t for item in value.values() for t in flatten(item)]
    return []


class CPUReference:
    """Advance the normalized FX graph while releasing values after last use."""
    def __init__(self, exported, runtime_args, checkpoints, memory_bytes):
        import torch
        self.graph_module = exported.graph_module
        self.nodes = list(exported.graph.nodes)
        self.by_name = {n.name: n for n in self.nodes}
        self.positions = {n: i for i, n in enumerate(self.nodes)}
        self.last_use = {n: max((self.positions[u] for u in n.users), default=self.positions[n]) for n in self.nodes}
        placeholders = [n for n in self.nodes if n.op == 'placeholder']
        self.env = dict(zip(placeholders, runtime_args))
        self.pending = set(checkpoints)
        self.cursor = 0
        self.memory_bytes = memory_bytes
        self.peak_activation_bytes = 0
        self.torch = torch

    def evaluate(self, node, env):
        from torch.fx.node import map_arg
        args = map_arg(node.args, lambda n: env[n])
        kwargs = map_arg(node.kwargs, lambda n: env[n])
        if node.op == 'call_function':
            return node.target(*args, **kwargs)
        if node.op == 'get_attr':
            value = self.graph_module
            for key in str(node.target).split('.'):
                value = getattr(value, key)
            return value
        if node.op == 'output':
            return args[0]
        raise ValueError('unsupported diagnostic FX operation: ' + node.op)

    def release(self):
        for node in list(self.env):
            if self.last_use[node] < self.cursor and node.name not in self.pending:
                del self.env[node]
        storages = {}
        for node, value in self.env.items():
            if node.op == 'placeholder':
                continue
            for tensor in flatten(value):
                storage = tensor.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        size = sum(storages.values())
        self.peak_activation_bytes = max(self.peak_activation_bytes, size)
        if size > self.memory_bytes:
            raise MemoryError(f'diagnostic CPU activation cap exceeded: {size}/{self.memory_bytes}')

    def get(self, name):
        target = self.by_name[name]
        while self.cursor <= self.positions[target]:
            node = self.nodes[self.cursor]
            if node.op != 'placeholder':
                self.env[node] = self.evaluate(node, self.env)
            self.cursor += 1
            self.release()
        if target not in self.env:
            raise ValueError('CPU checkpoint was released before observation: ' + name)
        return self.env[target]

    def consumed(self, name):
        self.pending.discard(name)
        self.release()

    def local(self, name, inputs, all_boundaries):
        """Evaluate only this region, stopping at its actual NPU input values."""
        env = {self.by_name[n]: v for n, v in inputs.items()}
        boundary = set(all_boundaries) - {name}
        def visit(node):
            from torch.fx.node import map_arg
            if node in env:
                return env[node]
            if node.op == 'placeholder' or node.name in boundary:
                raise ValueError('unresolved local region boundary: ' + node.name)
            map_arg((node.args, node.kwargs), lambda n: visit(n))
            env[node] = self.evaluate(node, env)
            return env[node]
        return visit(self.by_name[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-spec', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--factory-file', type=Path, required=True)
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-npu', action='store_true')
    parser.add_argument('--normalization-stages', action='store_true')
    parser.add_argument('--layer-norm-variants', action='store_true')
    parser.add_argument('--activation-mib', type=int, default=512)
    parser.add_argument('--local-mib', type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.source_root))
    report = {'status': 'running', 'stage': 'integrity', 'cpu_work': 'diagnostic_reference_only',
              'npu_execution': 'not_run', 'compile_attempts': 0, 'steps': []}
    summary = args.out / 'summary.json'
    started = time.perf_counter()
    try:
        import torch
        import furiosa.torch as sdk
        from safetensors.torch import load_file, save_file
        from fxbex.execution_fxb import read_execution_plan
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.edf_export import bind_exported
        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        spec = json.loads(args.replay_spec.read_text())
        root = args.replay_spec.parent
        call = spec['calls'][0]
        for name, expected in spec['files'].items():
            if sha(root / name) != expected:
                raise ValueError('preserved validation artifact changed: ' + name)
        report.update(replay_spec_sha256=sha(args.replay_spec), fxb_sha256=sha(root / spec['fxb']),
                      tolerances={'atol': spec['atol'], 'rtol': spec['rtol']},
                      source_root=str(args.source_root), factory_sha256=sha(args.factory_file))
        def forbidden(*unused, **kwargs):
            report['compile_attempts'] += 1
            raise RuntimeError('diagnostic replay forbids compilation and subprocesses')
        with patch.object(sdk.compiler, 'compile', forbidden), patch.object(torch, 'compile', forbidden), patch.object(subprocess, 'Popen', forbidden):
            inputs = tuple(load_file(str(root / name))['value'] for name in call['inputs'])
            expected = [load_file(str(root / name))['value'] for name in call['expected']]
            plan = read_execution_plan(root / spec['fxb'])
            factory_spec = importlib.util.spec_from_file_location('qualified_fixture', args.factory_file)
            factory = importlib.util.module_from_spec(factory_spec)
            factory_spec.loader.exec_module(factory)
            report['stage'] = 'cpu_original'
            model, unused_inputs, identity = factory.fixture(args.fixture)
            with torch.no_grad():
                original = flatten(model(*inputs))
            report['original_cpu_vs_saved'] = [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(original, expected)]
            if args.normalization_stages:
                from collections import Counter
                from tplmachine.graph_capture import normalize_layer_norm
                with torch.no_grad():
                    raw = torch.export.export(model, inputs, strict=False)
                    empty = raw.run_decompositions({})
                    stage_graphs = [('raw_export', raw), ('empty_decomposition', empty),
                                    ('layer_norm_after_empty', normalize_layer_norm(empty)),
                                    ('layer_norm_direct', normalize_layer_norm(raw))]
                    report['normalization_stages'] = []
                    for name, stage_graph in stage_graphs:
                        stage_outputs = flatten(stage_graph.module()(*inputs))
                        report['normalization_stages'].append({'stage': name,
                            'graph_sha256': hashlib.sha256(str(stage_graph.graph).encode()).hexdigest(),
                            'operators': dict(Counter(str(n.target) for n in stage_graph.graph.nodes if n.op == 'call_function')),
                            'vs_original': [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(stage_outputs, original)]})
                        write(summary, report)
                        print(json.dumps({'stage': name, 'vs_original': report['normalization_stages'][-1]['vs_original']}), flush=True)
            if args.layer_norm_variants:
                from collections import Counter
                from tplmachine.graph_capture import normalize_exported
                from tplmachine.public_decompositions import inference_mean
                def variant(kind):
                    def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
                        dims = tuple(range(x.ndim-len(normalized_shape), x.ndim))
                        work = x.float()
                        if kind == 'A_two_pass_affine':
                            mean = inference_mean(work, dims, True)
                            centered = work-mean
                            variance = inference_mean(centered*centered, dims, True)
                        else:
                            variance, mean = torch.var_mean(work, dim=dims, unbiased=False, keepdim=True)
                        rstd = torch.rsqrt(variance+eps)
                        if kind == 'B_var_mean_centered':
                            y = (work-mean)*rstd
                            if weight is not None:
                                y = y*weight.to(work.dtype)
                            if bias is not None:
                                y = y+bias.to(work.dtype)
                        else:
                            scale = rstd if weight is None else rstd*weight.to(work.dtype)
                            offset = -mean*scale if bias is None else bias.to(work.dtype)-mean*scale
                            y = torch.addcmul(offset, work, scale)
                        return y.to(x.dtype), mean.to(x.dtype), rstd.to(x.dtype)
                    return layer_norm
                with torch.no_grad():
                    raw_variants = torch.export.export(model, inputs, strict=False)
                    report['layer_norm_variants'] = []
                    for name in ('A_two_pass_affine', 'B_var_mean_centered', 'C_var_mean_affine'):
                        start = time.perf_counter()
                        with patch('tplmachine.public_decompositions.inference_layer_norm', variant(name)):
                            variant_graph = normalize_exported(raw_variants)
                        variant_outputs = flatten(variant_graph.module()(*inputs))
                        report['layer_norm_variants'].append({'variant': name, 'cpu_only': True,
                            'graph_sha256': hashlib.sha256(str(variant_graph.graph).encode()).hexdigest(),
                            'operators': dict(Counter(str(n.target) for n in variant_graph.graph.nodes if n.op == 'call_function')),
                            'vs_original': [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(variant_outputs, original)],
                            'elapsed_s': time.perf_counter()-start})
                        write(summary, report)
                        print(json.dumps(report['layer_norm_variants'][-1]), flush=True)
            report['stage'] = 'cpu_normalized'
            exported = capture_for_export(model, inputs)
            graph_sha = hashlib.sha256(str(exported.graph).encode()).hexdigest()
            report['normalized_graph_sha256'] = graph_sha
            report['expected_graph_sha256'] = plan['source_identity']['graph_sha256']
            if graph_sha != report['expected_graph_sha256']:
                raise ValueError('normalized graph differs from the preserved compile graph')
            with torch.no_grad():
                normalized = flatten(exported.module()(*inputs))
            report['normalized_cpu_vs_original'] = [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(normalized, original)]
            report['normalized_cpu_vs_saved'] = [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(normalized, expected)]
            save_file({f'output{i}': v.detach().contiguous() for i, v in enumerate(normalized)}, str(args.out / 'normalized-output.safetensors'))
            write(summary, report)
            print(json.dumps({'stage': 'cpu_baseline', 'normalized_cpu_vs_original': report['normalized_cpu_vs_original']}), flush=True)
            if not args.run_npu:
                report.update(status='cpu_diagnosis_complete', stage='complete')
            else:
                import fxbx
                from furiosa.torch.profiler import Profiler
                steps = plan['entries']['forward']['steps']
                checkpoints = {name for step in steps for name in step['outputs']}
                binding = bind_exported(exported, inputs)
                reference = CPUReference(exported, binding.runtime_args, checkpoints, args.activation_mib << 20)
                cursor = 0
                inventory_path = Path(str(root / spec['fxb']) + '.plan') / 'operator-inventory.json'
                inventory = {n['node']: n for n in json.loads(inventory_path.read_text())['nodes']}
                with fxbx.GraphFXB(root / spec['fxb'], weights=fxbx.SafeTensorWeights(root / 'weights')) as runtime:
                    def wrap(kernel, program):
                        def run(*values):
                            nonlocal cursor
                            index = cursor
                            step = steps[index]
                            if step['kernel'] != kernel or len(values) != len(step['inputs']):
                                raise ValueError('runtime step order/input arity changed')
                            cursor += 1
                            result = program(*values)
                            outputs = list(result) if isinstance(result, (tuple, list)) else [result]
                            if len(outputs) != len(step['outputs']):
                                raise ValueError('runtime step output arity changed')
                            row = {'index': index, **step, 'comparisons': []}
                            local_bytes = sum(v.numel()*v.element_size() for v in values) + sum(v.numel()*v.element_size() for v in outputs)
                            cpu_inputs = ({name: v.detach().cpu() for name, v in zip(step['inputs'], values)}
                                          if local_bytes <= args.local_mib << 20 else None)
                            with torch.no_grad():
                                for name, output in zip(step['outputs'], outputs):
                                    actual = output.detach().cpu()
                                    global_expected = reference.get(name)
                                    detail = {'output': name, 'operator': inventory.get(name, {}).get('operator'),
                                              'global': compare(actual, global_expected, spec['atol'], spec['rtol'])}
                                    if cpu_inputs is not None:
                                        try:
                                            local_expected = reference.local(name, cpu_inputs, checkpoints)
                                            detail['local'] = compare(actual, local_expected, spec['atol'], spec['rtol'])
                                        except (ValueError, KeyError) as exc:
                                            detail['local_unknown'] = str(exc)
                                    else:
                                        detail['local_unknown'] = 'per-region diagnostic byte cap'
                                    row['comparisons'].append(detail)
                                    reference.consumed(name)
                                    for mode in ('global', 'local'):
                                        metric = detail.get(mode)
                                        if metric and metric['nonidentical'] and 'first_' + mode + '_inexact' not in report:
                                            report['first_' + mode + '_inexact'] = {'index': index, **step, **detail}
                                        if metric and metric['gate_mismatches'] and 'first_' + mode + '_gate_failure' not in report:
                                            node = reference.by_name[name]
                                            report['first_' + mode + '_gate_failure'] = {'index': index, **step, **detail,
                                                'target': str(node.target), 'source': node.meta.get('stack_trace', '')[-1600:]}
                            report['steps'].append(row)
                            if index % 25 == 0:
                                report.update(completed_steps=cursor, peak_cpu_activation_bytes=reference.peak_activation_bytes)
                                write(summary, report)
                                print(json.dumps({'stage': 'npu_diagnosis', 'completed_steps': cursor}), flush=True)
                            return result
                        return run
                    runtime.programs = {key: wrap(key, program) for key, program in runtime.programs.items()}
                    report.update(stage='npu_diagnosis', npu_execution='unknown')
                    runtime.reset()
                    with torch.no_grad(), Profiler(str(args.out / 'trace.json')):
                        actual_outputs = runtime.predict(inputs)
                if cursor != len(steps):
                    raise ValueError('not all preserved plan steps executed')
                report['npu_vs_original'] = [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(actual_outputs, original)]
                report['npu_vs_normalized'] = [compare(a, b, spec['atol'], spec['rtol']) for a, b in zip(actual_outputs, normalized)]
                events = json.loads((args.out / 'trace.json').read_text())['traceEvents']
                report['npu_tasks'] = sum('::Task' in e.get('name', '') for e in events)
                report['cpu_runtime_routes'] = sum('run_by_cpu' in e.get('name', '') for e in events)
                report.update(status='diagnosis_complete', stage='complete', completed_steps=cursor,
                              npu_execution='observed' if report['npu_tasks'] else 'unknown',
                              peak_cpu_activation_bytes=reference.peak_activation_bytes)
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        (args.out / 'failure.txt').write_text(traceback.format_exc())
    trace = args.out / 'trace.json'
    if trace.exists():
        events = json.loads(trace.read_text())['traceEvents']
        report['npu_tasks'] = sum('::Task' in e.get('name', '') for e in events)
        report['cpu_runtime_routes'] = sum('run_by_cpu' in e.get('name', '') for e in events)
        report['npu_execution'] = 'observed' if report['npu_tasks'] else 'unknown'
        report['completed_steps'] = len(report['steps'])
    report['elapsed_s'] = time.perf_counter()-started
    write(summary, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'steps'}), flush=True)
    return int(report['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
