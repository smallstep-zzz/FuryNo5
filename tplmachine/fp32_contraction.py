"""Bounded FP32 contraction using public vector arithmetic, without downcasts.

The existing BF16/DPE route remains separate. This generator keeps both operands,
products and reduction in FP32; hardware/accuracy acceptance is a separate gate.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


@dataclass(frozen=True)
class ContractionProgram:
    dsl: str
    shape: tuple
    dtype: str = 'float32'
    strategy: str = 'fused'


def _fused_body(typed, target):
    return (f'    y: {typed(target)} = tk.EinsumByVe(\n'
            '        %0 = read(p0)\n        %1 = read(p1)\n'
            '        %2 = ve.exec(%0 * %1)\n'
            '        %3 = ve.exec(+ t[K] %2)\n'
            f'        write.to({typed(target)})\n    )\n    return y\n')


def _materialized_body(typed, batch, target):
    """Keep small irregular geometry out of the SDK fused adder-tree planner."""
    expanded=target+['K'];transposed=batch+['N','K']
    return (f'    right: {typed(transposed)} = tk.TensorOperation(\n'
            f'        %0 = read(p1)\n        write.to({typed(transposed)})\n    )\n'
            f'    left_full: {typed(expanded)} = tk.TensorOperation(\n'
            f'        %0 = read(p0, broadcast_to=[{", ".join(expanded)}])\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    right_full: {typed(expanded)} = tk.TensorOperation(\n'
            f'        %0 = read(right, broadcast_to=[{", ".join(expanded)}])\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    products: {typed(expanded)} = tk.Elementwise(\n'
            '        %0 = read(left_full)\n        %1 = read(right_full)\n'
            '        %2 = ve.exec(%0 * %1)\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    y: {typed(target)} = tk.ReduceByVe(\n'
            '        %0 = read(products)\n        %1 = ve.exec(+ t[K] %0)\n'
            f'        write.to({typed(target)})\n    )\n    return y\n')


def build_fp32_contraction(specs, attrs=None):
    attrs={} if attrs is None else attrs
    if not isinstance(attrs,dict) or set(attrs)-{'strategy'} or attrs.get('strategy','auto') not in ('auto','fused','materialized'):
        raise ValueError('FP32 vector contraction requires a qualified strategy')
    if not isinstance(specs, (list, tuple)) or len(specs) != 2:
        raise ValueError('FP32 contraction requires two tensor specifications')
    shapes = []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError('FP32 contraction requires tensor metadata dictionaries')
        shape, stride = spec.get('shape', ()), spec.get('stride', ())
        if (spec.get('dtype') != 'float32' or not isinstance(shape,(list,tuple)) or not 2 <= len(shape) <= 5
                or any(type(n) is not int or n < 1 for n in shape)
                or not isinstance(stride,(list,tuple)) or len(stride) != len(shape) or any(type(n) is not int for n in stride)
                or any(n != 1 and s != dense for n, s, dense in zip(shape, stride, _strides(shape)))):
            raise ValueError('FP32 vector contraction requires positive dense rank2..5 FP32 inputs')
        shapes.append(tuple(shape))
    left, right = shapes
    if left[:-2] != right[:-2] or left[-1] != right[-2]:
        raise ValueError('FP32 vector contraction requires equal batch prefixes and matching K')
    output = left[:-1] + (right[-1],)
    products = prod(output) * left[-1]
    strategy=attrs.get('strategy','auto')
    if strategy=='auto':strategy='fused' if all(n%8==0 for n in (left[-2],left[-1],right[-1])) else 'materialized'
    working=4*(sum(map(prod,shapes))+prod(output))
    working+=4*products if strategy=='fused' else 4*prod(right)+12*products
    if working > 128 << 20:
        raise ValueError('FP32 vector contraction virtual working-set budget exceeds128MiB')
    if products > 1 << 26:
        raise ValueError('FP32 vector contraction budget exceeds2**26 products')
    batch = [f'B{i}' for i in range(len(left) - 2)]
    sizes = dict(zip(batch, left[:-2])) | {'M': left[-2], 'K': left[-1], 'N': right[-1]}
    lhs, rhs, target = batch + ['M', 'K'], batch + ['K', 'N'], batch + ['M', 'N']
    typed = lambda axes: '[' + ', '.join(axes) + ']/f32'
    source = 'def vector_contract<' + ', '.join(f'{a}={n}' for a, n in sizes.items()) + '>(\n'
    source += f'    p0: {typed(lhs)},\n    p1: {typed(rhs)}\n) -> {typed(target)}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    source+=_fused_body(typed,target) if strategy=='fused' else _materialized_body(typed,batch,target)
    return ContractionProgram(source, output, strategy=strategy)


def compile_fp32_contraction(specs, attrs=None, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_fp32_contraction(specs, attrs)
    base = {'inputs': [dict(s, name=f'p{i}', kind='user_input', user_index=i) for i, s in enumerate(specs)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-fp32-vector-contraction', 'operation': 'matmul',
                                'input_dtype': 'float32', 'accumulator_dtype': 'float32',
                                'compute_engine': 'vector','strategy':program.strategy},
            'tcl_rule': 'fp32_equal_batch_vector_contraction_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
