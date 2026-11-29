"""NPU gate for tcl_region Softmax / LayerNorm / RMSNorm, compared with the SDK whole-graph route.

For each case: emit_region -> furiosa-tcc EDF -> one-step execution plan -> NPU, against a CPU
reference; the same operation as a torch module through direct_runtime.prepare_model (SDK) is timed
too, so FuryCharm can pick the faster correct lowering. First call and 3 warmups are excluded.
usage: probe_region_rows.py OUTPUT_DIR [CASE ...]
"""
import json
import statistics
import sys
import tempfile
import time
from math import prod
from pathlib import Path

import torch


def spec(shape, dtype='bfloat16'):
    return {'shape': list(shape), 'dtype': dtype, 'stride': [prod(shape[i + 1:]) for i in range(len(shape))]}


def cases():
    """name -> (region, inputs, reference fn, torch module for the SDK route)."""
    g = torch.Generator().manual_seed(0)
    rnd = lambda *s: (torch.randn(*s, generator=g) * 2).bfloat16()
    out = {}
    x = rnd(8, 128, 128)
    out['softmax'] = ({'tensors': {'x': spec(x.shape), 'y': spec(x.shape)}, 'inputs': ['x'], 'outputs': ['y'],
                       'nodes': [{'op': 'softmax', 'inputs': ['x'], 'output': 'y'}]},
                      (x,), lambda x: torch.softmax(x.float(), -1).bfloat16(), lambda: Softmax())
    x, w, b = rnd(4, 145, 384), rnd(384), rnd(384)
    out['layer_norm'] = ({'tensors': {'x': spec(x.shape), 'w': spec([384]), 'b': spec([384]), 'y': spec(x.shape)},
                          'inputs': ['x', 'w', 'b'], 'outputs': ['y'],
                          'nodes': [{'op': 'layer_norm', 'inputs': ['x', 'w', 'b'], 'output': 'y', 'attrs': {'eps': 1e-6}}]},
                         (x, w, b), lambda x, w, b: torch.nn.functional.layer_norm(x.float(), [384], w.float(), b.float(), 1e-6).bfloat16(),
                         lambda w=w, b=b: LayerNorm(w, b))
    x, w = rnd(1, 128, 2048), rnd(2048)
    out['rms_norm'] = ({'tensors': {'x': spec(x.shape), 'w': spec([2048]), 'y': spec(x.shape)},
                        'inputs': ['x', 'w'], 'outputs': ['y'],
                        'nodes': [{'op': 'rms_norm', 'inputs': ['x', 'w'], 'output': 'y', 'attrs': {'eps': 1e-6}}]},
                       (x, w), lambda x, w: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16(),
                       lambda w=w: RMSNorm(w))
    # the decomposed LayerNorm pieces the planner sees: row means, row broadcasts and a scalar
    x = rnd(4, 145, 384)
    sh = list(x.shape); row = sh[:-1] + [1]
    out['decomposed_norm'] = ({'tensors': {'x': spec(sh), 'm': spec(row), 'c': spec(sh), 'q': spec(sh), 'v': spec(row),
                                           'e': spec(row), 'r': spec(row), 'y': spec(sh)},
                               'inputs': ['x'], 'outputs': ['y'], 'nodes': [
                                   {'op': 'row_mean', 'inputs': ['x'], 'output': 'm'},
                                   {'op': 'sub', 'inputs': ['x', 'm'], 'output': 'c'},
                                   {'op': 'square', 'inputs': ['c'], 'output': 'q'},
                                   {'op': 'row_mean', 'inputs': ['q'], 'output': 'v'},
                                   {'op': 'add', 'inputs': ['v'], 'output': 'e', 'attrs': {'scalar': 1e-6}},
                                   {'op': 'rsqrt', 'inputs': ['e'], 'output': 'r'},
                                   {'op': 'mul', 'inputs': ['c', 'r'], 'output': 'y'}]},
                              (x,), lambda x: torch.nn.functional.layer_norm(x.float(), [384], eps=1e-6).bfloat16(),
                              lambda: LayerNorm(None, None))
    return out


class Softmax(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


class LayerNorm(torch.nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.n = torch.nn.LayerNorm(384, eps=1e-6, elementwise_affine=w is not None).bfloat16()
        if w is not None:
            with torch.no_grad():
                self.n.weight.copy_(w); self.n.bias.copy_(b)

    def forward(self, x, *_):
        return self.n(x)


class RMSNorm(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = torch.nn.Parameter(w.clone(), requires_grad=False)

    def forward(self, x, *_):
        h = x.float()
        return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w.float()).bfloat16()


def timed(call, n=200):
    call(); [call() for _ in range(3)]
    samples = []
    for _ in range(n):
        t = time.perf_counter(); call(); samples.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(samples), 4)


def region_route(name, region, inputs, root):
    from fxbx import ExecutionFXB
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_region import emit_region
    program = emit_region(region)
    (root / f'{name}.tc').write_text(program.dsl)
    ins = [dict(spec(region['tensors'][k]['shape']), name=f'p{i}', kind='user_input', user_index=i)
           for i, k in enumerate(region['inputs'])]
    outs = [dict(spec(region['tensors'][k]['shape']), name=f'y{i}') for i, k in enumerate(region['outputs'])]
    t = time.perf_counter()
    record = compile_source(program.dsl, {'inputs': ins, 'outputs': outs,
                                          'source_identity': {'kind': 'tcl-region-probe', 'case': name}},
                            artifact_root=root / 'artifacts').contract
    compile_s = time.perf_counter() - t
    tensors = {s['name']: {k: s[k] for k in ('shape', 'stride', 'dtype')} | {'kind': 'user_input'} for s in ins}
    tensors.update({s['name']: {k: s[k] for k in ('shape', 'stride', 'dtype')} | {'kind': 'intermediate'} for s in outs})
    plan = {'schema': 'tclmachine.execution-plan.v1', 'source_metadata': {'architecture': 'RegionProbe'},
            'source_identity': record['source_identity'], 'compatibility': record['compatibility'],
            'compiler_identity': record['compiler_identity'], 'device_config': {'fusion': 8, 'mesh': 'single'},
            'tensors': tensors,
            'kernels': {'k': {key: record[key] for key in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}},
            'entries': {'forward': {'inputs': [s['name'] for s in ins], 'outputs': [s['name'] for s in outs],
                                    'state_updates': {}, 'steps': [{'kernel': 'k', 'inputs': [s['name'] for s in ins],
                                                                    'outputs': [s['name'] for s in outs]}]}}}
    export_execution_plan(plan, root / f'{name}.fxb')
    with ExecutionFXB(root / f'{name}.fxb') as runner:
        y = runner.predict(tuple(inputs))[0]
        ms = timed(lambda: runner.predict(tuple(inputs)))
    return y, ms, compile_s


def sdk_route(module, inputs, root):
    from tplmachine.direct_runtime import prepare_model
    t = time.perf_counter()
    prepared = prepare_model(module.eval(), tuple(inputs), artifact_root=tempfile.mkdtemp(dir=root))
    compile_s = time.perf_counter() - t
    with torch.no_grad():
        y = prepared(*inputs)[0]
        ms = timed(lambda: prepared(*inputs))
    prepared.close()
    return y, ms, compile_s


def main():
    import furiosa.torch as sdk
    sdk.config.set_cpu_fallback(False); sdk.set_fusion(8); sdk.set_mesh_kind(sdk.MeshKind.Single())
    root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
    chosen = sys.argv[2:] or list(cases())
    for name, (region, inputs, reference, module) in cases().items():
        if name not in chosen:
            continue
        ref = reference(*inputs).float()
        row = {'case': name}
        for route, run in (('tcl_region', lambda: region_route(name, region, inputs, root)),
                           ('sdk_direct', lambda: sdk_route(module(), inputs, root))):
            try:
                y, ms, cs = run()
                err = (y.float() - ref).abs()
                row[route] = {'median_ms': ms, 'compile_s': round(cs, 1), 'max_abs': float(err.max()),
                              'rel_l2': float((y.float() - ref).norm() / ref.norm()), 'finite': bool(torch.isfinite(y).all())}
            except Exception as exc:  # one route failing must not hide the other
                row[route] = {'error': f'{type(exc).__name__}: {str(exc)[-400:]}'}
        print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
