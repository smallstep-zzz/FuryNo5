"""FP32 trig for small phases proved bounded from the public graph.

Proof values come from collect_static_values, extended only by bounded static
expression evaluation or a composed sigmoid, scale and layout bound. Frozen
dependencies must become the existing runtime frozen_buffer_guards.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, prod

from .io import digest
from .static_values import collect_static_values, static_tensor_sha256
from .tcl_layout import _strides

TARGETS = {'aten.sin.default': 'sin', 'aten.cos.default': 'cos'}
BOUND = 10000.
_MAX_RUNTIME_BYTES = 128 << 10
_METHOD = 'static-values-and-bounded-expressions.v1'
_RUNTIME_METHOD = 'bounded-sigmoid-phase-expression.v1'
_MAX_BYTES = 64 << 10
_MAX_TOTAL = 1 << 20
_MAX_VALUES = 256
_LAYOUTS = frozenset('aten.' + op for op in (
    'slice.Tensor', 'select.int', 'unsqueeze.default', 'squeeze.default', 'squeeze.dim',
    'squeeze.dims', 'expand.default', 'view.default', '_unsafe_view.default', 'reshape.default', 'permute.default',
    'transpose.int', 't.default', 'clone.default', 'contiguous.default', 'detach.default',
    'alias.default', 'repeat.default'))
_CASTS = frozenset(('aten._to_copy.default', 'aten.to.dtype'))
_MATMULS = frozenset(('aten.mm.default', 'aten.bmm.default', 'aten.matmul.default'))
_ALLOWED = _LAYOUTS | _CASTS | _MATMULS | {'aten.mul.Tensor', 'aten.mul.Scalar', 'aten.cat.default'}
_SCALE_OPS = {'aten.mul.Tensor', 'aten.mul.Scalar', 'aten.div.Tensor', 'aten.div.Scalar'}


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


def _metadata(value, torch, *, max_bytes=_MAX_BYTES):
    return (isinstance(value, torch.Tensor) and value.layout == torch.strided
            and value.device.type == 'cpu' and not value.requires_grad and value.ndim <= 5
            and all(type(n) is int and n > 0 for n in value.shape)
            and 0 < value.numel()*value.element_size() <= max_bytes)


def _value_matches(value, expected, torch):
    return (type(value) is torch.Tensor and _metadata(value, torch) and _metadata(expected, torch)
            and value.dtype == expected.dtype and tuple(value.shape) == tuple(expected.shape)
            and not value.is_conj() and not value.is_neg() and bool(torch.isfinite(value).all()))


def _round_bound(value, dtype):
    precision = {'torch.float32': 2**-23, 'torch.bfloat16': 2**-7,
                 'torch.float16': 2**-10, 'torch.float64': 2**-52}.get(str(dtype), 0.)
    return value * (1 + precision)


def _runtime_phase_bounds(torch, known, proofs):
    """Use only graph structure and byte-guarded constants to bound runtime phases."""
    f32 = torch.finfo(torch.float32)

    @lru_cache(maxsize=256)
    def visit(node, depth):
        if not isinstance(node, torch.fx.Node):
            if type(node) in (int, float) and abs(node) <= f32.max:
                upper = _round_bound(abs(node), torch.float32)
                lower = abs(node) * (1 - 2**-23)
                return upper, lower, {**empty, 'runtime': False}
            return None
        if node.name in known and known[node.name].dtype == torch.float32:
            magnitude = known[node.name].abs()
            return float(magnitude.max()), float(magnitude.min()), {
                **proofs[node.name], 'runtime': False}
        value = node.meta.get('val')
        if (depth == 0 or node.op != 'call_function' or not node.args
                or not _metadata(value, torch, max_bytes=128 << 20) or value.dtype != torch.float32):
            return None
        operation = str(node.target)
        if operation == 'aten.sigmoid.default' and len(node.args) == 1 and not node.kwargs:
            return 1., 0., {**empty, 'runtime': True, 'expressions': {node.name}}
        if operation == 'aten.cat.default':
            parts = node.args[0]
            if (not isinstance(parts, (list, tuple)) or not 1 <= len(parts) <= 8
                    or not all(isinstance(part, torch.fx.Node) for part in parts)):
                return None
            bounds = [visit(part, depth - 1) for part in parts]
            if any(item is None for item in bounds):
                return None
            dependencies = [item[2] for item in bounds]
            return max(item[0] for item in bounds), min(item[1] for item in bounds), {
                'runtime': any(p['runtime'] for p in dependencies),
                'seeds': set().union(*(p['seeds'] for p in dependencies)),
                'expressions': {node.name}.union(*(p['expressions'] for p in dependencies)),
                'guards': _guards([guard for p in dependencies for guard in p['guards']]),
            }
        if operation not in _LAYOUTS | _SCALE_OPS or not isinstance(node.args[0], torch.fx.Node):
            return None
        left = visit(node.args[0], depth - 1)
        if left is None:
            return None
        upper, lower, proof = left
        if operation in _LAYOUTS:
            return upper, lower, {**proof, 'expressions': proof['expressions'] | {node.name}}
        if len(node.args) != 2 or node.kwargs or not isinstance(node.args[1], (torch.fx.Node, int, float)):
            return None
        right = visit(node.args[1], depth - 1)
        if right is None:
            return None
        right_max, right_min, right_proof = right
        if operation.startswith('aten.div.'):
            if right_proof['runtime'] or right_min < f32.tiny:
                return None
            new_upper = upper / right_min
        else:
            new_upper = upper * right_max
        new_upper = _round_bound(new_upper, torch.float32)
        if new_upper > f32.max or not isfinite(new_upper):
            return None
        return new_upper, 0., {
            'runtime': proof['runtime'] or right_proof['runtime'],
            'seeds': proof['seeds'] | right_proof['seeds'],
            'expressions': proof['expressions'] | right_proof['expressions'] | {node.name},
            'guards': _guards(proof['guards'] + right_proof['guards']),
        }

    empty = {'guards': [], 'seeds': set(), 'expressions': set()}
    return lambda phase: visit(phase, 64)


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
    runtime_bound = _runtime_phase_bounds(torch, known, proofs)
    records = {}
    for node in candidates:
        phase = node.args[0]
        phase_meta, output = phase.meta.get('val'), node.meta.get('val')
        if (not _metadata(phase_meta, torch, max_bytes=_MAX_RUNTIME_BYTES) or not phase_meta.ndim or phase_meta.dtype != torch.float32
                or not _metadata(output, torch, max_bytes=_MAX_RUNTIME_BYTES) or output.dtype != torch.float32
                or output.shape != phase_meta.shape):
            continue
        value, bound = known.get(phase.name), bounds.get(phase.name)
        if value is not None and bound <= BOUND:
            domain = {'method': _METHOD, 'value_sha256': static_tensor_sha256(value)}
            provenance = proofs[phase.name]
        else:
            result = runtime_bound(phase)
            if result is None:
                continue
            bound, _, provenance = result
            if not provenance['runtime'] or bound > BOUND:
                continue
            domain = {'method': _RUNTIME_METHOD}
        proof = {**domain, 'input_node': phase.name, 'shape': list(phase_meta.shape), 'dtype': 'float32',
                 'max_abs_bound': bound, 'seed_nodes': sorted(provenance['seeds']),
                 'expression_nodes': sorted(provenance['expressions']),
                 'buffer_dependencies': provenance['guards']}
        records[node] = {'operands': [phase], 'attributes': {'operation': TARGETS[str(node.target)], 'proof': proof},
                         'frozen_buffer_guards': proof['buffer_dependencies']}
    return records


def build_bounded_trig(specs, attrs):
    if (not isinstance(specs, (list, tuple)) or len(specs) != 1 or not isinstance(attrs, dict)
            or set(attrs) != {'operation', 'proof'} or attrs['operation'] not in ('sin', 'cos')):
        raise ValueError('bounded trig requires one proved FP32 phase and sin/cos operation')
    spec = specs[0]; proof = attrs['proof']
    runtime = isinstance(proof, dict) and proof.get('method') == _RUNTIME_METHOD
    shape = spec.get('shape', ())
    if (not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n <= 0 for n in shape) or spec.get('dtype') != 'float32'
            or not isinstance(spec.get('stride'), (list, tuple)) or len(spec['stride']) != len(shape)
            or any(type(s) is not int or s < 0 for s in spec['stride'])
            or any(n != 1 and s != expected for n, s, expected in zip(shape, spec['stride'], _strides(shape)))
            or prod(shape)*4 > (_MAX_RUNTIME_BYTES if runtime else _MAX_BYTES)):
        raise ValueError('bounded trig needs a positive dense rank1..5 FP32 phase within its byte budget')
    if (not isinstance(proof, dict) or proof.get('method') not in (_METHOD, _RUNTIME_METHOD)
            or proof.get('dtype') != 'float32'
            or proof.get('shape') != list(shape) or not isinstance(proof.get('input_node'), str)
            or not proof['input_node'] or type(proof.get('max_abs_bound')) not in (int, float)
            or not isfinite(proof['max_abs_bound']) or not 0 <= proof['max_abs_bound'] <= BOUND):
        raise ValueError('bounded trig requires a proof that finite phases satisfy |phase|<=10000')
    runtime = proof['method'] == _RUNTIME_METHOD
    if runtime:
        expressions = proof.get('expression_nodes')
        if (not isinstance(expressions, list) or proof['input_node'] not in expressions
                or any(not isinstance(name, str) or not name for name in expressions)):
            raise ValueError('runtime trig proof requires a graph-derived phase expression')
    else:
        value_hash = proof.get('value_sha256')
        if (not isinstance(value_hash, str) or len(value_hash) != 64
                or any(c not in '0123456789abcdef' for c in value_hash)):
            raise ValueError('static trig proof requires a frozen phase hash')
    _guards(proof.get('buffer_dependencies'))
    axes = [f'A{i}' for i in range(len(shape))]
    typed = '['+', '.join(axes)+']/f32'
    source = 'def bounded_trig<'+', '.join(f'{a}={n}' for a,n in zip(axes,shape))+f', M={prod(shape)}>(\n'
    source += f'    p0: {typed},\n    M: Axis\n) -> {typed}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a,n in zip(axes,shape))+f'    assert M == {prod(shape)}\n'
    source += '    x: [M]/f32 = reshape(p0)\n'
    phase = 'x'
    if runtime:
        # Keep NaNs out of the integer range reduction and restore them after trig.
        source += '''    finite_phase: [M]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = ve.exec(if %0 > f-10001.0 { %0 } else { f0.0 })
        write.to([M]/f32)
    )
'''
        phase = 'finite_phase'
    source += f'''    q: [M]/f32 = tk.Elementwise(
        %0 = read({phase})
        %1 = ve.exec(%0 * f0.15915494309189535)
        %2 = ve.exec(%1 to_i31)
        %3 = ve.exec(%2 to_f31)
        write.to([M]/f32)
    )
    high: [M]/f32 = tk.Interleaving(
        %0 = read(q)
        %1 = read({phase})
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
'''
    source += '''    upper: [M]/f32 = tk.Elementwise(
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
    if runtime:
        source += '''    restored: [M]/f32 = tk.Interleaving(
        %0 = read(x)
        %1 = read(_t0)
        %2 = ve.exec(if %0 > f-10001.0 { %1 } else { %0 })
        write.to([M]/f32)
    )
'''
        result = 'restored'
    source += f'    y: {typed} = reshape({result})\n    return y\n'
    return BoundedTrigProgram(source, tuple(shape))


def compile_bounded_trig(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_bounded_trig(specs, attrs)
    guards = _guards(attrs['proof']['buffer_dependencies'])
    base = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-bounded-cody-waite-trig', 'operation': attrs['operation'],
                                'input_domain': {'finite': attrs['proof']['method'] == _METHOD, 'max_abs': BOUND},
                                'proof': attrs['proof'], 'proof_sha256': digest(attrs['proof'])},
            'required_frozen_buffer_guards': guards,
            'numerical_contract': {'atol': 3e-6, 'rtol': 3e-6, 'inference_only': True},
            'tcl_rule': 'proved_fp32_cody_waite_trig_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
