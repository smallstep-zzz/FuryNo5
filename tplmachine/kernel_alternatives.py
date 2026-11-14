"""Propose local rewrites for an existing FuryNo5 kernel recipe.

Recipes contain the original planner's kind, specs and attrs. Candidates
retain the input order and output ABI. They still require measurement.
"""
from math import prod

from .fp32_contraction import build_fp32_contraction
from .pointwise_rules import build_pointwise
from .tcl_layout import _strides, build_layout


_BINARY_SYMBOLS = {'add': '+', 'sub': '-', 'mul': '*'}
_LAYOUT_COPIES = {'clone', 'contiguous', 'expand', 'permute', 'repeat_interleave', 'tile'}


def _simplify_layout(operations):
    simplified = []
    for step in operations:
        if step['op'] == 'alias':
            continue
        if step['op'] == 'permute' and simplified and simplified[-1]['op'] == 'permute':
            previous = simplified.pop()['dims']
            dims = [previous[axis] % len(previous) for axis in step['dims']]
            if dims != list(range(len(dims))):
                simplified.append({'op': 'permute', 'dims': dims})
        else:
            simplified.append(step)
    # The preceding materializing op already wrote dense storage. Later views
    # may depend on logical strides, so only remove a terminal copy.
    while (len(simplified) > 1 and simplified[-1]['op'] in ('clone', 'contiguous')
           and simplified[-2]['op'] in _LAYOUT_COPIES):
        simplified.pop()
    return simplified


def alternatives(recipe):
    """Return bounded equivalent proposals without running the SDK."""
    kind, specs, attrs = (recipe[key] for key in ('kind', 'specs', 'attrs'))
    if kind == 'fp32_contraction':
        original = build_fp32_contraction(specs, attrs)
        strategy = 'materialized' if original.strategy == 'fused' else 'fused'
        candidate = {'strategy': strategy}
        try:
            build_fp32_contraction(specs, candidate)
        except ValueError:
            return ()
        return ({'label': f'fp32_{strategy}', 'attrs': candidate},)
    if kind == 'layout' and len(specs) == 1:
        operations = attrs['operations']
        shape, dtype = (specs[0][key] for key in ('shape', 'dtype'))
        original = build_layout(shape, dtype, operations)
        simplified = _simplify_layout(operations)
        if simplified == operations:
            return ()
        try:
            candidate = build_layout(shape, dtype, simplified)
        except ValueError:
            return ()
        if ((original.output_shape, original.output_stride, original.dtype)
                != (candidate.output_shape, candidate.output_stride, candidate.dtype)
                or original.dsl == candidate.dsl):
            return ()
        return ({'label': 'simplified_layout', 'attrs': {'operations': simplified}},)
    if kind == 'pointwise':
        operation = attrs['operation']
        options = attrs.get('attributes', {})
        if operation not in _BINARY_SYMBOLS or options not in ({}, {'alpha': 1}) or len(specs) != 2:
            return ()
        shape = tuple(specs[0]['shape'])
        if (not 2 <= len(shape) <= 5 or prod(shape) < 256
                or any(spec['dtype'] != 'float32' or tuple(spec['shape']) != shape
                       or tuple(spec['stride']) != _strides(shape) for spec in specs)):
            return ()
        build_pointwise(operation, specs, options)
        return ({'label': 'flat_fp32_pointwise', 'attrs': dict(attrs)},)
    return ()


def reference(recipe, inputs):
    """Evaluate the original kernel math on CPU for the isolated comparison."""
    import torch

    kind, attrs = recipe['kind'], recipe['attrs']
    if kind == 'fp32_contraction':
        return torch.matmul(*inputs).contiguous()
    if kind == 'pointwise':
        operations = {'add': torch.add, 'sub': torch.sub, 'mul': torch.mul}
        return operations[attrs['operation']](*inputs).contiguous()
    if kind != 'layout':
        raise ValueError(f'No reference for {kind}')
    value, = inputs
    for step in attrs['operations']:
        op = step['op']
        if op == 'slice':
            index = [slice(None)] * value.ndim
            index[step.get('dim', 0)] = slice(step.get('start'), step.get('end'), step.get('step', 1))
            value = value[tuple(index)]
        elif op in ('select', 'unsqueeze'):
            args = (step['dim'], step['index']) if op == 'select' else (step['dim'],)
            value = getattr(value, op)(*args)
        elif op in ('reshape', 'view', 'expand'):
            value = getattr(value, op)(tuple(step['shape']))
        elif op == 'permute':
            value = value.permute(tuple(step['dims']))
        elif op == 'tile':
            value = value.tile(tuple(step['repeats']))
        elif op == 'repeat_interleave':
            value = value.repeat_interleave(step['repeats'], dim=step['dim'])
        elif op in ('clone', 'contiguous'):
            value = getattr(value, op)()
        elif op != 'alias':
            raise ValueError(f'No layout reference for {op}')
    return value.contiguous().reshape(-1).reshape(value.shape)


def _compile_flat_pointwise(specs, attrs, artifact_root):
    from .tcl_compiler import compile_source

    shape = tuple(specs[0]['shape'])
    axes = [f'A{i}' for i in range(len(shape))]
    bindings = dict(zip(axes, shape)) | {'N': prod(shape)}
    typed = '[' + ', '.join(axes) + ']/f32'
    template = ', '.join(f'{name}={size}' for name, size in bindings.items())
    assertions = ''.join(f'    assert {name} == {size}\n' for name, size in bindings.items())
    symbol = _BINARY_SYMBOLS[attrs['operation']]
    source = f"""def flat_pointwise<{template}>(
    p0: {typed},
    p1: {typed},
    N: Axis
) -> {typed}:
{assertions}    left: [N]/f32 = reshape(p0)
    right: [N]/f32 = reshape(p1)
    flat: [N]/f32 = tk.Elementwise(
        %0 = read(left)
        %1 = read(right)
        %2 = ve.exec(%0 {symbol} %1)
        write.to([N]/f32)
    )
    y: {typed} = reshape(flat)
    return y
"""
    contract = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i)
                   for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(shape), 'dtype': 'float32',
                     'stride': list(_strides(shape))}],
        'source_identity': {'kind': 'flat-dense-pointwise', 'operation': attrs['operation']},
        'tcl_rule': 'same_shape_fp32_pointwise_flattened_v1',
    }
    return compile_source(source, contract, artifact_root=artifact_root).contract


def compile_alternative(recipe, proposal, *, artifact_root):
    """Compile or load only the requested kernel with its original tensor ABI."""
    if proposal not in alternatives(recipe):
        raise ValueError('proposal is not supported by the original recipe')
    kind, specs, attrs = recipe['kind'], recipe['specs'], proposal['attrs']
    if kind == 'pointwise':
        return _compile_flat_pointwise(specs, attrs, artifact_root)
    from .execution_plan import _compile_group

    return _compile_group((kind, specs, str(artifact_root), attrs))
