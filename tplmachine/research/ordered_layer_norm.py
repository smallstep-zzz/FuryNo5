"""Opt-in RNGD experiment for ordered FP32 LayerNorm on verified finite inputs.

Compensated arithmetic is qualified by fixtures, not for arbitrary floats.
The execution-plan exporter does not select this research route.
"""
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import time

from ..sam_fp32_norm_reference import _layer_norm_stages


def signature(name, shape, **attrs):
    return {'name': name, 'shape': [shape], 'stride': [1], 'dtype': 'float32', **attrs}


def prepare_ordered_layer_norm(root, rows, width):
    if rows < 32 or width < 8 or width % 8 or rows * width * 4 > 64 << 20:
        raise ValueError("expected at least 32 rows, width aligned to 8 and at most 64 MiB")
    from tplmachine.accurate_layer_norm import precision_probe_source
    from tplmachine.tcl_compiler import compile_source

    root.mkdir(parents=True, exist_ok=False)
    paths = {}
    started = time.perf_counter()
    fma_shapes = {rows, rows * 8, rows * width}
    if width % 128 == 0:
        fma_shapes.add(rows * width // 16)
    candidates = [(str(n), 'compensated', n) for n in sorted(fma_shapes)]
    mean_size = rows * (width // 16 if width % 128 == 0 else 8)
    candidates.append(('chunk_mean', 'compensated_odd', mean_size))
    for key, kind, n in candidates:
        src = precision_probe_source(kind, n)
        inputs = [signature(f'p{i}', n, kind='user_input', user_index=i) for i in range(3)]
        result = compile_source(src, {'inputs': inputs, 'outputs': [signature('y', n)],
                                'source_identity': {'kind': 'research-ordered-fp32-norm-fma'}},
                                artifact_root=root/'artifacts')
        paths[key] = result.contract['edf_path']
    source = f"""def norm_scale<N={rows}>(x: [N]/f32) -> [N]/f32:
    assert N == {rows}
    y: [N]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = ve.exec(sqrt %0)
        write.to([N]/f32)
    )
    return y
"""
    result = compile_source(source, {'inputs': [signature('x', rows, kind='user_input', user_index=0)],
                            'outputs': [signature('y', rows)],
                            'source_identity': {'kind': 'research-ordered-fp32-norm-rstd'}},
                            artifact_root=root/'artifacts')
    paths['rstd'] = result.contract['edf_path']
    (root/'prepared.json').write_text(json.dumps({
        'rows': rows, 'width': width, 'paths': paths, 'seconds': time.perf_counter()-started,
    }))


class OrderedLayerNorm:
    """Reuse prepared EDFs and constants for one static row count and width."""

    def __init__(self, root, *, trace=False):
        import torch
        import furiosa.torch as sdk
        from furiosa.torch.profiler import RecordFunction

        if sdk.config.get_cpu_fallback():
            raise ValueError("ordered LayerNorm requires disabled CPU fallback")
        self.torch = torch
        self.device = torch.device('furiosa:0')
        self.record = RecordFunction if trace else None
        self.counts = Counter()
        self.constants = {}
        prepared = json.loads((Path(root)/'prepared.json').read_text())
        self.rows, self.width = prepared['rows'], prepared['width']
        self.kernels = {
            key: sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(Path(path).read_bytes())).to(self.device)
            for key, path in prepared['paths'].items()
        }

    def _span(self, site):
        return self.record(f'ordered_ln::{site}', propagate=True) if self.record else nullcontext()

    def _scalar(self, value):
        if value not in self.constants:
            self.constants[value] = self.torch.tensor(value, dtype=self.torch.float32).to(self.device)
        return self.constants[value]

    def _fma(self, site, addend, left, right):
        with self._span(site):
            values = self.torch.broadcast_tensors(left, right, addend)
            shape = values[0].shape
            args = tuple(value.contiguous().reshape(-1) for value in values)
            key = site if site in self.kernels else str(args[0].numel())
            result, = self.kernels[key](*args)
            self.counts[site] += 1
            return result.reshape(shape)

    def _rsqrt(self, value):
        with self._span('rstd'):
            flat = value.reshape(-1).contiguous()
            root, = self.kernels['rstd'](flat)
            residual = self._fma('sqrt_residual', flat, -root, root)
            rounded_root = root + residual / (root * 2)
            return (self.torch.ones_like(root) / rounded_root).reshape(value.shape)

    def __call__(self, x, weight, bias, eps=1e-5):
        if any(value.device.type != 'furiosa' or value.dtype != self.torch.float32
               for value in (x, weight, bias)):
            raise ValueError('ordered LayerNorm expects resident FP32 tensors')
        if (x.ndim < 2 or x.shape[-1] != self.width or x.numel() != self.rows * self.width
                or weight.shape != (self.width,) or bias.shape != weight.shape):
            raise ValueError('input differs from the prepared affine FP32 row shape')
        return _layer_norm_stages(x, weight, bias, eps, self._fma, self._rsqrt, self._scalar)
