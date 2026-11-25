"""Compare FP32 SAM 3.1 QKV layout kernels at retained real-frame geometries.

Run prepare and run separately with Furiosa SDK 2026.4.0 and the FuryNo5 source
on PYTHONPATH. The fixture is the projection output captured from the original
checkpoint, before layout packing. No projection or attention is benchmarked.
"""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch


def tensor_spec(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype='float32')


def packed_gather(batch, seq, heads, dim, *, split_outputs):
    # The row index of [q,b,h,s,d] in the original [b,s,q,h,d] storage is
    # ((b * seq + s) * 3 + q) * heads + h. An entire D row moves together.
    rows = batch * seq * 3 * heads
    dense = '[Q, B, H, S, D]/f32'
    plane = '[B, H, S, D]/f32'
    output_type = f'{plane}, {plane}, {plane}' if split_outputs else dense
    output = ('    query: ' + plane + ' = slice(packed, Q, 0)\n'
              '    k: ' + plane + ' = slice(packed, Q, 1)\n'
              '    v: ' + plane + ' = slice(packed, Q, 2)\n'
              '    return query, k, v\n') if split_outputs else '    return packed\n'
    return f'''def qkv_layout<B={batch}, S={seq}, Q=3, H={heads}, D={dim}, R={rows}>(
    x: [B, S, Q, H, D]/f32, R: Axis
) -> {output_type}:
    assert B == {batch}
    assert S == {seq}
    assert Q == 3
    assert H == {heads}
    assert D == {dim}
    assert R == {rows}
    base: [R, D]/f32 = reshape(x)
    b: [B]/i32 = {'full(0)' if batch == 1 else f'arange(start=0, {rows}, step={seq * 3 * heads})'}
    q: [Q]/i32 = arange(start=0, {3 * heads}, step={heads})
    h: [H]/i32 = arange(start=0, {heads}, step=1)
    s: [S]/i32 = arange(start=0, {seq * 3 * heads}, step={3 * heads})
    grid: [Q, B, H, S]/i32 = tk.TensorOperation(
        %0 = read(q, broadcast_to=[Q, B, H, S])
        write.to([Q, B, H, S]/i32)
    )
    offset: [Q, B, H, S]/i32 = tk.Elementwise(
        %0 = read(grid)
        %1 = read(b)
        %2 = read(h)
        %3 = read(s)
        %4 = ve.exec(%0 +_fxp %1)
        %5 = ve.exec(%4 +_fxp %2)
        %6 = ve.exec(%5 +_fxp %3)
        write.to([Q, B, H, S]/i32)
    )
    indices: [R]/i32 = reshape(offset)
    result: [R, D]/f32 = gather(base, indices, R)
    packed: {dense} = reshape(result)
{output}'''.replace('    query: ' + plane, '    query: ' + plane).replace('return q, k, v', 'return query, k, v')


def prepare(value, output):
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import build_layout

    packed = value.permute(2, 0, 3, 1, 4).contiguous()
    comparators = [
        (f'baseline-{index}', build_layout(value.shape, 'float32', [
            {'op': 'select', 'dim': 2, 'index': index},
            {'op': 'permute', 'dims': [0, 2, 1, 3]},
            {'op': 'contiguous'},
        ]).dsl, (packed[index],))
        for index in range(3)
    ]
    batch, seq, _, heads, dim = value.shape
    comparators += [
        ('packed', packed_gather(batch, seq, heads, dim, split_outputs=False), (packed,)),
        ('split', packed_gather(batch, seq, heads, dim, split_outputs=True), packed.unbind(0)),
    ]
    records = {}
    for name, source, refs in comparators:
        start = perf_counter()
        contract = {
            'inputs': [dict(tensor_spec(value), name='x', kind='user_input', user_index=0)],
            'outputs': [dict(tensor_spec(ref), name=f'out{index}') for index, ref in enumerate(refs)],
            'source_identity': {'kind': 'sam31-layout-experiment', 'variant': name},
        }
        (output / f'{name}.tc').write_text(source)
        try:
            result = compile_source(source, contract, artifact_root=output / 'artifacts').contract
            records[name] = {
                'status': 'compiled',
                'edf': result['edf_path'],
                'edf_sha256': result['edf_sha256'],
                'abi': result['abi'],
                'reuse': result.get('source_cache_reused', False),
            }
        except Exception as error:
            records[name] = {'status': 'failed', 'reason': str(error)[-1600:]}
        records[name]['compile_s'] = perf_counter() - start
        (output / 'compile.json').write_text(json.dumps(records, indent=2) + '\n')
        print(name, json.dumps(records[name]), flush=True)


def run(value, output, repetitions):
    import fcntl
    import os
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import lock_path

    lock = lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        sdk.config.set_cpu_fallback(False)
        device = torch.device('furiosa:0')
        stream = sdk.current_stream(device)
        records = json.loads((output / 'compile.json').read_text())
        programs = {name: sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(Path(rec['edf']).read_bytes())).to(device)
                    for name, rec in records.items() if rec['status'] == 'compiled'}
        modes = ['baseline'] + [name for name in ('split', 'packed') if name in programs]
        if len(modes) == 1:
            raise RuntimeError('No compiled candidate to compare')
        resident_cases = [value.to(device), (-value).to(device)]
        stream.synchronize()

        def execute(mode, x):
            if mode == 'baseline':
                return tuple(programs[f'baseline-{i}'](x)[0] for i in range(3))
            if mode == 'packed_views':
                return tuple(programs['packed'](x)[0].unbind(0))
            return tuple(programs[mode](x))

        # A packed result is measured through one contiguous tensor download;
        # its three planes are checked after the completion timer.
        def logical(mode, out):
            return out[0].unbind(0) if mode == 'packed' else out

        expected = [x.permute(2, 0, 3, 1, 4).contiguous().unbind(0) for x in (value, -value)]
        view_probe_error = None
        if 'packed' in programs:
            try:
                views = execute('packed_views', resident_cases[0])
                assert len(views) == 3 and all(v.device == device for v in views)
                assert all(v.shape == expected[0][0].shape and v.is_contiguous() for v in views)
            except Exception as error:
                view_probe_error = str(error)[-1000:]
            else:
                modes.append('packed_views')
            stream.synchronize()
        evidence = {mode: {'resident_ms': [], 'cpu_output_ms': []} for mode in modes}
        for mode in modes:
            for case, ref in zip(resident_cases, expected, strict=True):
                for actual, target in zip(logical(mode, tuple(t.cpu() for t in execute(mode, case))), ref, strict=True):
                    assert actual.shape == target.shape and actual.dtype == target.dtype
                    assert torch.equal(actual.view(torch.int32), target.view(torch.int32))
            for _ in range(5):
                execute(mode, resident_cases[0])
                stream.synchronize()

        # Keep 60 MiB device-to-host transfers outside of the resident timing phase.
        for timing in ('resident', 'cpu_output'):
            for iteration in range(repetitions):
                for mode in modes if iteration % 2 == 0 else reversed(modes):
                    start = perf_counter()
                    outputs = execute(mode, resident_cases[0])
                    if timing == 'cpu_output':
                        outputs = tuple(t.cpu() for t in outputs)
                    stream.synchronize()
                    evidence[mode][f'{timing}_ms'].append((perf_counter() - start) * 1000)
                    del outputs

        os.environ['FURIOSA_TORCH_PROFILE'] = 'info'
        for mode, row in evidence.items():
            row.update(cases_bitwise_equal=2, runnable_calls=3 if mode == 'baseline' else 1)
            for label in ('resident', 'cpu_output'):
                samples = row.pop(f'{label}_ms')
                row[f'{label}_median_ms'] = median(samples)
                row[f'{label}_p95_ms'] = quantiles(samples, n=20, method='inclusive')[-1]
                row[f'{label}_samples_ms'] = samples
            counts = []
            for attempt in range(3):
                trace = output / f'{mode}-trace-{attempt}.json'
                with Profiler(str(trace)):
                    execute(mode, resident_cases[0])
                    stream.synchronize()
                events = json.loads(trace.read_text())['traceEvents']
                counts.append({'tasks': sum('::Task' in e.get('name', '') for e in events),
                               'cpu_routes': sum('run_by_cpu' in e.get('name', '') for e in events)})
            row['trace_repetitions'] = counts
            if any(t['cpu_routes'] for t in counts) or not any(t['tasks'] for t in counts):
                raise AssertionError(row)
        report = {
            'shape': list(value.shape), 'dtype': str(value.dtype), 'mesh': 'Single', 'fused_pes': 8,
            'cpu_fallback_enabled': sdk.config.get_cpu_fallback(), 'warm_repetitions': repetitions,
            'timings': evidence,
            'packed_boundary': 'packed returns a single projection-major tensor; packed_views includes unpacking on NPU',
            'packed_views_probe_error': view_probe_error,
        }
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repetitions', type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    value = torch.load(args.fixture, weights_only=True, mmap=True)
    assert value.ndim == 5 and value.shape[2:] == (3, 16, 64)
    assert value.is_contiguous() and value.dtype == torch.float32
    with torch.inference_mode():
        if args.phase == 'prepare':
            prepare(value, args.output)
        else:
            run(value, args.output, args.repetitions)


if __name__ == '__main__':
    main()
