"""FP32 trig for bounded phases; arbitrary runtime trig is excluded.

Proof values come from collect_static_values, extended only by bounded static
expression evaluation. Frozen dependencies must become the existing runtime
frozen_buffer_guards; carrying this metadata alone does not activate guards.
"""
from dataclasses import dataclass
from math import isfinite, prod

from .io import digest
from .static_values import collect_static_values, static_tensor_sha256
from .tcl_layout import _strides

TARGETS = {'aten.sin.default': 'sin', 'aten.cos.default': 'cos'}
BOUND = 10000.
_METHOD = 'static-values-and-bounded-expressions.v1'
_SIGMOID_METHOD = 'sigmoid-layout-static-affine.v1'
_MAX_BYTES = 64 << 10
_MAX_DYNAMIC_BYTES = 128 << 10
_MAX_TOTAL = 1 << 20
_MAX_VALUES = 256
_LAYOUTS = frozenset('aten.' + op for op in (
    'slice.Tensor', 'select.int', 'unsqueeze.default', 'squeeze.default', 'squeeze.dim',
    'squeeze.dims', 'expand.default', 'view.default', 'reshape.default', 'permute.default',
    'transpose.int', 't.default', 'clone.default', 'contiguous.default', 'detach.default',
    'alias.default', 'repeat.default'))
_CASTS = frozenset(('aten._to_copy.default', 'aten.to.dtype'))
_MATMULS = frozenset(('aten.mm.default', 'aten.bmm.default', 'aten.matmul.default'))
_ALLOWED = _LAYOUTS | _CASTS | _MATMULS | {'aten.mul.Tensor', 'aten.mul.Scalar', 'aten.cat.default'}


@dataclass(frozen=True)
class BoundedTrigProgram:
    dsl: str
    shape: tuple
    dtype: str = 'float32'


def _guards(dependencies):
    if not isinstance(dependencies, list):raise ValueError('static buffer provenance is required')
    guards = {}
    for dependency in dependencies:
        if not isinstance(dependency, dict) or not {'target', 'shape', 'dtype', 'sha256'} <= set(dependency):
            raise ValueError('incomplete frozen buffer provenance')
        guard = {key: dependency[key] for key in ('target', 'shape', 'dtype', 'sha256')}
        if (not isinstance(guard['target'], str) or not guard['target']
                or not isinstance(guard['shape'], list) or any(type(n) is not int or n < 1 for n in guard['shape'])
                or not isinstance(guard['dtype'], str) or not guard['dtype']
                or not isinstance(guard['sha256'], str) or len(guard['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in guard['sha256'])):
            raise ValueError('invalid frozen buffer provenance')
        old = guards.setdefault(guard['target'], guard)
        if old != guard:raise ValueError('conflicting frozen buffer provenance')
    return [guards[target] for target in sorted(guards)]


def _metadata(value, torch, limit=_MAX_BYTES):
    return (isinstance(value, torch.Tensor) and value.layout == torch.strided
            and value.device.type == 'cpu' and not value.requires_grad and value.ndim <= 5
            and all(type(n) is int and n > 0 for n in value.shape)
            and 0 < value.numel()*value.element_size() <= limit)


def _value_matches(value, expected, torch):
    return (type(value) is torch.Tensor and _metadata(value, torch) and _metadata(expected, torch)
            and value.dtype == expected.dtype and tuple(value.shape) == tuple(expected.shape)
            and not value.is_conj() and not value.is_neg() and bool(torch.isfinite(value).all()))


def _round_bound(value, dtype):
    precision = {'torch.float32': 2**-23, 'torch.bfloat16': 2**-7,
                 'torch.float16': 2**-10, 'torch.float64': 2**-52}.get(str(dtype), 0.)
    return value * (1 + precision)


def collect_bounded_trig(ep, binding, *, static_values=None, static_provenance=None):
    """Return node -> operands/attributes/required frozen guards for inference.

    Optional maps must be the unchanged result of collect_static_values(...,
    with_provenance=True). They never authorize sampling runtime arguments.
    No ancestors are consumed: the original phase still executes on its normal
    graph route. The caller must enforce every returned frozen-buffer guard.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.export.graph_signature import InputKind, OutputKind
    nodes = list(ep.graph.nodes)
    if (any(spec.kind != OutputKind.USER_OUTPUT for spec in ep.graph_signature.output_specs)
            or any(node.op == 'call_function' and getattr(getattr(node.target, '_schema', None), 'is_mutable', False) for node in nodes)):
        return {}
    if (static_values is None) != (static_provenance is None):
        raise ValueError('static values and provenance must be supplied together')
    if static_values is None:
        static_values, static_provenance = collect_static_values(
            ep, binding, with_provenance=True, include_buffer_leaves=True)
    buffer_targets = {spec.arg.name: spec.target for spec in ep.graph_signature.input_specs
                      if spec.kind == InputKind.BUFFER}
    known = {}; proofs = {}; bounds = {}; total = 0
    for node in nodes:
        value = static_values.get(node.name); provenance = static_provenance.get(node.name)
        if (node.op != 'call_function' and node.name not in buffer_targets
                or not isinstance(provenance, dict)
                or provenance.get('operator') != str(node.target)
                or not _value_matches(value, node.meta.get('val'), torch)):
            continue
        try:guards = _guards(provenance['buffer_dependencies'])
        except (KeyError, TypeError, ValueError):continue
        if node.op == 'placeholder' and guards != [{
                'target': buffer_targets[node.name], 'shape': list(value.shape),
                'dtype': str(value.dtype).removeprefix('torch.'),
                'sha256': static_tensor_sha256(value),
        }]:
            continue
        size = value.numel()*value.element_size()
        if total + size > _MAX_TOTAL or len(known) >= _MAX_VALUES:continue
        known[node.name] = value
        bounds[node.name] = float(value.double().abs().max())
        proofs[node.name] = {'guards': guards, 'seeds': {node.name}, 'expressions': set()}
        total += size
    candidates = [node for node in nodes if node.op == 'call_function' and str(node.target) in TARGETS
                  and len(node.args) == 1 and isinstance(node.args[0], torch.fx.Node) and not node.kwargs]
    needed = set()
    for node in candidates:
        todo = [node.args[0]]; ancestors = set()
        while todo and len(ancestors) <= _MAX_VALUES:
            parent = todo.pop()
            if parent.name in known or parent in ancestors:continue
            ancestors.add(parent);todo.extend(parent.all_input_nodes)
        if not todo:needed.update(ancestors)
    mode = FakeTensorMode()
    for node in nodes:
        expected = node.meta.get('val'); operation = str(node.target)
        if (node not in needed or node.name in known or node.op != 'call_function'
                or not isinstance(node.target, torch._ops.OpOverload) or operation not in _ALLOWED
                or not _metadata(expected, torch) or len(known) >= _MAX_VALUES):continue
        size = expected.numel()*expected.element_size()
        if total + size > _MAX_TOTAL:continue
        used = []
        def resolve(value):
            if isinstance(value, torch.fx.Node):
                used.append(value.name);return known[value.name]
            if isinstance(value, (list, tuple)):return type(value)(resolve(item) for item in value)
            if value is None or type(value) in (bool, int, str) or type(value) is float and isfinite(value):return value
            if isinstance(value, (torch.dtype, torch.layout, torch.memory_format)):return value
            if isinstance(value, torch.device) and value.type == 'cpu':return value
            raise ValueError('nonstatic phase argument')
        try:
            args = resolve(node.args); kwargs = {key: resolve(value) for key, value in node.kwargs.items()}
            if kwargs.get('device') is not None and str(kwargs['device']) != 'cpu':continue
            if kwargs.get('pin_memory') not in (None, False) or kwargs.get('non_blocking', False) is not False:continue
            refs = [known[name] for name in set(used)]
            if not refs:continue
            if expected.dtype != torch.float32:continue
            if operation in _MATMULS:
                left, right = args[:2]
                if (left.dtype != torch.float32 or right.dtype != torch.float32
                        or not 2 <= left.ndim <= 5 or left.ndim != right.ndim
                        or left.shape[:-2] != right.shape[:-2] or left.shape[-1] != right.shape[-2]):continue
                k = left.shape[-1]; error = 2*k*2**-24
                if k > 4096 or error >= 1 or expected.numel()*k > 1 << 20:continue
                bound = bounds[node.args[0].name]*bounds[node.args[1].name]*k/(1-error)
                bound = _round_bound(bound, expected.dtype)
            elif operation.startswith('aten.mul.'):
                if any(value.dtype != torch.float32 for value in refs):continue
                factors = [bounds[arg.name] if isinstance(arg, torch.fx.Node) else abs(arg) for arg in node.args[:2]]
                bound = _round_bound(factors[0]*factors[1], expected.dtype)
            else:
                if operation not in _CASTS and any(value.dtype != torch.float32 for value in refs):continue
                bound = max(bounds[name] for name in used)
                if operation in _CASTS:bound = _round_bound(bound, expected.dtype)
            if not isfinite(bound):continue
            def fake(value):
                if type(value) is torch.Tensor:return mode.from_tensor(value, static_shapes=True)
                if isinstance(value, (list, tuple)):return type(value)(fake(item) for item in value)
                return value
            with mode:predicted = node.target(*fake(args), **kwargs)
            if not _metadata(predicted, torch) or predicted.dtype != expected.dtype or tuple(predicted.shape) != tuple(expected.shape):continue
            with torch.no_grad():value = node.target(*args, **kwargs)
            if not _value_matches(value, expected, torch):continue
            guards = _guards([guard for name in set(used) for guard in proofs[name]['guards']])
            known[node.name] = value.detach().clone(memory_format=torch.contiguous_format)
            bounds[node.name] = max(bound, float(value.double().abs().max()))
            proofs[node.name] = {'guards': guards,
                'seeds': set().union(*(proofs[name]['seeds'] for name in set(used))),
                'expressions': {node.name}.union(*(proofs[name]['expressions'] for name in set(used)))}
            total += size
        except (KeyError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):continue
    # Values originating at sigmoid have finite magnitude <= 1, or are NaN.
    # A nonzero constant divisor and value-only layouts preserve that property.
    symbolic = {}
    for node in nodes:
        expected = node.meta.get('val')
        if node not in needed or not _metadata(expected, torch, _MAX_TOTAL) or expected.dtype != torch.float32:
            continue
        target = str(node.target)
        if target == 'aten.sigmoid.default' and len(node.args) == 1 and not node.kwargs:
            symbolic[node] = (1., [node.name], [])
            continue
        first = node.args[0] if node.args else None
        if not isinstance(first, torch.fx.Node) or first not in symbolic:
            continue
        magnitude, lineage, guards = symbolic[first]
        if target in _LAYOUTS:
            symbolic[node] = (magnitude, [*lineage, node.name], guards)
        elif target in ('aten.mul.Tensor', 'aten.mul.Scalar', 'aten.div.Tensor', 'aten.div.Scalar') and len(node.args) == 2 and not node.kwargs:
            second = node.args[1]
            if isinstance(second, torch.fx.Node):
                constant = static_values.get(second.name)
                if (not isinstance(constant, torch.Tensor) or constant.dtype != torch.float32
                        or not constant.numel() or not bool(torch.isfinite(constant).all())):
                    continue
                factor = float((constant.abs().min() if '.div.' in target else constant.abs().max()))
                guards = _guards([*guards, *static_provenance[second.name]['buffer_dependencies']])
            elif type(second) in (float, int) and isfinite(second) and abs(second) <= torch.finfo(torch.float32).max:
                factor = abs(float(torch.tensor(second, dtype=torch.float32)))
            else:
                continue
            if '.div.' in target:
                if factor < torch.finfo(torch.float32).tiny:
                    continue
                factor = 1. / factor
            bound = _round_bound(magnitude * factor, expected.dtype)
            if isfinite(bound) and bound <= BOUND:
                symbolic[node] = (bound, [*lineage, node.name], guards)

    records = {}
    for node in candidates:
        phase = node.args[0]; value = known.get(phase.name); bound = bounds.get(phase.name)
        if value is None and phase in symbolic:
            bound, lineage, guards = symbolic[phase]
            metadata = phase.meta['val']
            output = node.meta.get('val')
            if not _metadata(output, torch, _MAX_DYNAMIC_BYTES) or output.dtype != torch.float32 or output.shape != metadata.shape:
                continue
            proof = {'method': _SIGMOID_METHOD, 'input_node': phase.name,
                     'shape': list(metadata.shape), 'dtype': 'float32',
                     'max_abs_bound': bound, 'expression_nodes': lineage,
                     'buffer_dependencies': guards}
            records[node] = {'operands': [phase], 'attributes': {'operation': TARGETS[str(node.target)], 'proof': proof},
                             'frozen_buffer_guards': guards}
            continue
        if value is None or value.dtype != torch.float32 or not value.ndim or bound is None or bound > BOUND:continue
        if not _metadata(node.meta.get('val'), torch) or node.meta['val'].dtype != torch.float32 or tuple(node.meta['val'].shape) != tuple(value.shape):continue
        proof = {'method': _METHOD, 'input_node': phase.name, 'shape': list(value.shape), 'dtype': 'float32',
                 'max_abs_bound': bound, 'value_sha256': static_tensor_sha256(value),
                 'seed_nodes': sorted(proofs[phase.name]['seeds']),
                 'expression_nodes': sorted(proofs[phase.name]['expressions']),
                 'buffer_dependencies': proofs[phase.name]['guards']}
        records[node] = {'operands': [phase], 'attributes': {'operation': TARGETS[str(node.target)], 'proof': proof},
                         'frozen_buffer_guards': proof['buffer_dependencies']}
    return records


def build_bounded_trig(specs, attrs):
    if (not isinstance(specs, (list, tuple)) or len(specs) != 1 or not isinstance(attrs, dict)
            or set(attrs) != {'operation', 'proof'} or attrs['operation'] not in ('sin', 'cos')):
        raise ValueError('bounded trig requires one proved FP32 phase and sin/cos operation')
    spec = specs[0]; proof = attrs['proof']
    runtime_phase = isinstance(proof, dict) and proof.get('method') == _SIGMOID_METHOD
    shape = spec.get('shape', ())
    if (not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n <= 0 for n in shape) or spec.get('dtype') != 'float32'
            or not isinstance(spec.get('stride'), (list, tuple)) or len(spec['stride']) != len(shape)
            or any(type(s) is not int or s < 0 for s in spec['stride'])
            or any(n != 1 and s != expected for n, s, expected in zip(shape, spec['stride'], _strides(shape)))
            or prod(shape)*4 > (_MAX_DYNAMIC_BYTES if runtime_phase else _MAX_BYTES)):
        raise ValueError('bounded trig needs a positive dense rank1..5 FP32 phase within its byte budget')
    if (not isinstance(proof, dict) or proof.get('method') not in (_METHOD, _SIGMOID_METHOD) or proof.get('dtype') != 'float32'
            or proof.get('shape') != list(shape) or not isinstance(proof.get('input_node'), str)
            or not proof['input_node'] or type(proof.get('max_abs_bound')) not in (int, float)
            or not isfinite(proof['max_abs_bound']) or not 0 <= proof['max_abs_bound'] <= BOUND
            or proof.get('method') == _METHOD and
            (not isinstance(proof.get('value_sha256'), str) or len(proof['value_sha256']) != 64
             or any(c not in '0123456789abcdef' for c in proof['value_sha256']))
            or proof.get('method') == _SIGMOID_METHOD and
            (not isinstance(proof.get('expression_nodes'), list) or not proof['expression_nodes']
             or proof['expression_nodes'][-1] != proof['input_node'])):
        raise ValueError('bounded trig requires a complete |phase|<=10000 proof')
    _guards(proof.get('buffer_dependencies'))
    axes = [f'A{i}' for i in range(len(shape))]
    typed = '['+', '.join(axes)+']/f32'
    source = 'def bounded_trig<'+', '.join(f'{a}={n}' for a,n in zip(axes,shape))+f', M={prod(shape)}>(\n'
    source += f'    p0: {typed},\n    M: Axis\n) -> {typed}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a,n in zip(axes,shape))+f'    assert M == {prod(shape)}\n'
    if runtime_phase:
        source += '''    original: [M]/f32 = reshape(p0)
    x: [M]/f32 = tk.Elementwise(
        %0 = read(original)
        %1 = ve.exec(if %0 > f-10001.0 { %0 } else { f0.0 })
        write.to([M]/f32)
    )
'''
    else:
        source += '    x: [M]/f32 = reshape(p0)\n'
    source += '''    q: [M]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = ve.exec(%0 * f0.15915494309189535)
        %2 = ve.exec(%1 to_i31)
        %3 = ve.exec(%2 to_f31)
        write.to([M]/f32)
    )
    high: [M]/f32 = tk.Interleaving(
        %0 = read(q)
        %1 = read(x)
        %2 = ve.exec(%0 * f6.28125)
        %3 = ve.exec(%1 - %2)
        write.to([M]/f32)
    )
    low: [M]/f32 = tk.Interleaving(
        %0 = read(q)
        %1 = read(high)
        %2 = ve.exec(%0 * f0.0019353071795864768)
        %3 = ve.exec(%1 - %2)
        write.to([M]/f32)
    )
    upper: [M]/f32 = tk.Elementwise(
        %0 = read(low)
        %2 = ve.exec(if %0 > f3.141592653589793 { %0 - f6.283185307179586 } else { %0 })
        write.to([M]/f32)
    )
    reduced: [M]/f32 = tk.Elementwise(
        %0 = read(upper)
        %2 = ve.exec(if %0 < f-3.141592653589793 { %0 + f6.283185307179586 } else { %0 })
        write.to([M]/f32)
    )
    _t0: [M]/f32 = tk.Elementwise(
        %0 = read(reduced)
'''
    source += f"        %1 = ve.exec({attrs['operation']} %0)\n        write.to([M]/f32)\n    )\n"
    result = '_t0'
    if runtime_phase:
        source += '''    checked: [M]/f32 = tk.Elementwise(
        %0 = read(original)
        %1 = read(_t0)
        %2 = ve.exec(if %0 > f-10001.0 { %1 } else { %0 })
        write.to([M]/f32)
    )
'''
        result = 'checked'
    source += f'    y: {typed} = reshape({result})\n    return y\n'
    return BoundedTrigProgram(source, tuple(shape))


def compile_bounded_trig(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_bounded_trig(specs, attrs)
    guards = _guards(attrs['proof']['buffer_dependencies'])
    domain = {'finite': True, 'max_abs': BOUND}
    if attrs['proof']['method'] == _SIGMOID_METHOD:
        domain.update(finite=False, allows_nan=True)
    base = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-bounded-cody-waite-trig', 'operation': attrs['operation'],
                                'input_domain': domain,
                                'proof': attrs['proof'], 'proof_sha256': digest(attrs['proof'])},
            'required_frozen_buffer_guards': guards,
            'numerical_contract': {'atol': 3e-6, 'rtol': 3e-6, 'inference_only': True},
            'tcl_rule': 'proved_fp32_cody_waite_trig_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
