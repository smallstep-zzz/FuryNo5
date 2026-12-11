"""Bounded equal-batch BF16 matmul in public TCL, specialized by metadata.

Each batch axis remains independent; no flattening, broadcasting or implicit
casts. DPE contracts BF16 operands with FP32 accumulation before a BF16 write.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


@dataclass(frozen=True)
class BatchedMatmulProgram:
    dsl: str
    shape: tuple
    dtype: str = 'bfloat16'


def build_batched_matmul(specs, attrs=None):
    """Build rank 4/5 matmul for two positive static, dense BF16 inputs.

    ``specs`` use shape/dtype/stride dictionaries; binding metadata is ignored.
    Admission bounds the logical input/output plus FP32 accumulator footprint
    to 128 MiB and the contraction to 2**32 multiply-accumulates. These are
    compile-admission limits, not measurements of physical storage or latency.
    """
    if attrs is not None and (not isinstance(attrs, dict) or attrs):
        raise ValueError('batched matmul has no qualified attributes')
    if not isinstance(specs, (list, tuple)) or len(specs) != 2:
        raise ValueError('batched matmul requires two tensor specifications')
    shapes = []
    for spec in specs:
        if not isinstance(spec, dict) or not {'shape', 'dtype', 'stride'} <= spec.keys():
            raise ValueError('batched matmul tensors require shape, dtype and stride')
        shape, stride = spec['shape'], spec['stride']
        if (not isinstance(shape, (list, tuple)) or len(shape) not in (4, 5)
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError('batched matmul requires positive static rank 4/5 dimensions')
        if (spec['dtype'] != 'bfloat16' or not isinstance(stride, (list, tuple))
                or any(type(n) is not int for n in stride)
                or any(n != 1 and actual != dense
                       for n, actual, dense in zip(shape, stride, _strides(shape)))
                or len(stride) != len(shape)):
            raise ValueError('batched matmul requires dense contiguous BF16 inputs without casts')
        shapes.append(tuple(shape))
    left, right = shapes
    if len(left) != len(right) or left[:-2] != right[:-2] or left[-1] != right[-2]:
        raise ValueError('batched matmul requires equal batch prefixes and matching contraction dimensions; no broadcasting')
    output = left[:-1] + (right[-1],)
    if 2 * sum(map(prod, shapes)) + 6 * prod(output) > 128 << 20:
        raise ValueError('batched matmul working-set budget exceeds 128 MiB')
    if prod(output) * left[-1] > 1 << 32:
        raise ValueError('batched matmul contraction budget exceeds 2**32 multiply-accumulates')

    batch = [f'B{i}' for i in range(len(left)-2)]
    sizes = dict(zip(batch, left[:-2])) | {'M': left[-2], 'K': left[-1], 'N': right[-1]}
    lhs, rhs, target = batch + ['M', 'K'], batch + ['K', 'N'], batch + ['M', 'N']

    def typed(axes):
        return '[' + ', '.join(axes) + ']/bf16'

    bindings = ', '.join(f'{axis}={size}' for axis, size in sizes.items())
    source = (f'def batched_matmul<{bindings}>(\n'
              f'    p0: {typed(lhs)},\n    p1: {typed(rhs)}\n) -> {typed(target)}:\n')
    source += ''.join(f'    assert {axis} == {size}\n' for axis, size in sizes.items())
    source += (f'    y: {typed(target)} = tk.EinsumByDpe(\n'
               '        %0 = read(p0)\n        %1 = read(p1)\n'
               f'        %2 = dpe.exec(%0,%1 -> [{", ".join(target)}])\n'
               f'        write.to({typed(target)})\n    )\n    return y\n')
    return BatchedMatmulProgram(source, output)


def compile_batched_matmul(specs, attrs=None, *, artifact_root=None):
    """Compile a metadata-specialized family member and return its EDF contract."""
    from .tcl_compiler import compile_source
    program = build_batched_matmul(specs, attrs)
    base = {
        'inputs': [dict(spec, shape=list(spec['shape']), stride=list(spec['stride']),
                        name=f'p{i}', kind='user_input', user_index=i)
                   for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'public-batched-matmul-family', 'operation': 'matmul',
                            'accumulator_dtype': 'float32'},
        'tcl_rule': 'bf16_equal_batch_matmul_rank4_5_v1',
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
