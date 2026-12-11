"""Candidate BF16 batch linear: flatten dense rows around a 2D public DPE.

This alternative is opt-in. It retains FP32 contraction and bias addition before
the BF16 write; no existing qualified shader or execution-plan route is changed.
"""
from dataclasses import dataclass
from math import prod

from ..tcl_layout import _strides


@dataclass(frozen=True)
class BatchedLinearProgram:
    dsl: str
    shape: tuple
    dtype: str = 'bfloat16'


def build_batched_linear(specs, attrs=None):
    """Build dense ``[B,M,K] @ [N,K].T (+ [N])`` without intermediate rounding.

    Logical input/output plus FP32 accumulation is bounded to 128 MiB, and the
    contraction to 2**32 multiply-accumulates. Layouts are value-only; aliasing
    and physical copy behavior are not part of this candidate's contract.
    """
    if attrs is not None and (not isinstance(attrs, dict) or attrs):
        raise ValueError('batched linear has no qualified attributes')
    if not isinstance(specs, (list, tuple)) or len(specs) not in (2, 3):
        raise ValueError('batched linear requires activation, weight and optional bias')
    shapes = []
    for i, spec in enumerate(specs):
        if not isinstance(spec, dict) or not {'shape', 'dtype', 'stride'} <= spec.keys():
            raise ValueError('batched linear tensors require shape, dtype and stride')
        shape, stride = spec['shape'], spec['stride']
        if (not isinstance(shape, (list, tuple)) or len(shape) != (3, 2, 1)[i]
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError('batched linear requires positive static activation/weight/bias ranks 3/2/1')
        if (spec['dtype'] != 'bfloat16' or not isinstance(stride, (list, tuple))
                or any(type(n) is not int for n in stride) or tuple(stride) != _strides(shape)):
            raise ValueError('batched linear requires dense contiguous BF16 inputs without casts')
        shapes.append(tuple(shape))
    (b, m, k), (n, other_k) = shapes[:2]
    if k != other_k or (len(shapes) == 3 and shapes[2] != (n,)):
        raise ValueError('batched linear weight/bias dimensions disagree')
    output = (b, m, n)
    if 2 * sum(map(prod, shapes)) + 6 * prod(output) > 128 << 20:
        raise ValueError('batched linear working-set budget exceeds 128 MiB')
    if prod(output) * k > 1 << 32:
        raise ValueError('batched linear contraction budget exceeds 2**32 multiply-accumulates')
    sizes = {'B': b, 'M': m, 'K': k, 'N': n, 'Rows': b*m}
    parameters = ['    p0: [B, M, K]/bf16', '    p1: [N, K]/bf16']
    if len(shapes) == 3:
        parameters.append('    p2: [N]/bf16')
    parameters.append('    Rows: Axis')
    bindings = ', '.join(f'{axis}={size}' for axis, size in sizes.items())
    source = f'def batched_linear_flattened<{bindings}>(\n' + ',\n'.join(parameters) + '\n) -> [B, M, N]/bf16:\n'
    source += ''.join(f'    assert {axis} == {size}\n' for axis, size in sizes.items())
    source += ('    rows: [Rows, K]/bf16 = reshape(p0)\n'
               '    projected: [Rows, N]/bf16 = tk.EinsumByDpe(\n'
               '        %0 = read(rows)\n        %1 = read(p1)\n')
    if len(shapes) == 3:
        source += ('        %2 = read(p2)\n'
                   '        %3 = dpe.exec(%0,%1 -> [Rows, N])\n'
                   '        %4 = ve.exec(%3 + %2)\n')
    else:
        source += '        %2 = dpe.exec(%0,%1 -> [Rows, N])\n'
    source += ('        write.to([Rows, N]/bf16)\n    )\n'
               '    y: [B, M, N]/bf16 = reshape(projected)\n    return y\n')
    return BatchedLinearProgram(source, output)


def compile_batched_linear(specs, attrs=None, *, artifact_root=None):
    """Compile the opt-in flattened candidate and return its retained EDF contract."""
    from ..tcl_compiler import compile_source
    program = build_batched_linear(specs, attrs)
    base = {'inputs': [dict(spec, shape=list(spec['shape']), stride=list(spec['stride']),
                            name=f'p{i}', kind='user_input', user_index=i)
                       for i, spec in enumerate(specs)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-flattened-batched-linear', 'operation': 'linear',
                                'accumulator_dtype': 'float32', 'bias_addition_dtype': 'float32'},
            'tcl_rule': 'bf16_flattened_batch_linear_candidate_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
