"""Bounded compile-time preparation of static indices, layouts and predicates.

Only frozen buffer values and literal constructors enter this evaluator. Runtime
inputs and parameters are never read; ``new_*`` may use reference metadata only.
Buffer-derived values require the caller to enforce the returned hash invariants.
"""
from hashlib import sha256
import json
from math import isfinite, prod

_MAX_TENSOR_BYTES = 64 << 10
_MAX_TOTAL_BYTES = 1 << 20
_MAX_VALUES = 256


def _size(value, torch):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
              torch.int64, torch.bfloat16, torch.float16, torch.float32, torch.float64)
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.device.type != 'cpu' or value.requires_grad or value.dtype not in dtypes
            or len(value.shape) > 8 or any(type(n) is not int or n < 0 for n in value.shape)):
        return None
    size = prod(value.shape) * value.element_size()
    return size if size <= _MAX_TENSOR_BYTES else None


def static_tensor_sha256(value):
    """Hash normalized dtype, shape and bounded dense CPU tensor bytes."""
    import torch
    if type(value) is not torch.Tensor or _size(value, torch) is None:
        raise ValueError('static tensor hash requires a bounded frozen CPU tensor')
    raw = value.contiguous().reshape(-1).view(torch.uint8)
    dtype = str(value.dtype).removeprefix('torch.').encode('ascii')
    shape = json.dumps(list(value.shape), separators=(',', ':')).encode('ascii')
    return sha256(dtype + b'\n' + shape + b'\n' + bytes(raw.tolist())).hexdigest()


def collect_static_values(ep, binding, *, with_provenance=False, include_buffer_leaves=False):
    """Return ``node_name -> real CPU tensor`` without executing model math.

    With ``with_provenance=True``, return ``(values, provenance)``. Each provenance
    record includes all buffer value dependencies and their byte hashes. Callers
    must guard those buffers at independent runtime, or use only records with no
    buffer dependencies. Scalar tensors retain rank zero and their source dtype.
    Include buffer leaves when a caller needs seeds for a guarded proof.
    Unsupported nodes are boundaries. No graph or supplied tensor is modified.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.export.graph_signature import InputKind, OutputKind

    if not isinstance(ep, torch.export.ExportedProgram):
        raise TypeError('static values require a torch.export.ExportedProgram')
    values, provenance, known, dependencies = {}, {}, {}, {}
    answer = lambda: (values, provenance) if with_provenance else values
    nodes = list(ep.graph.nodes)
    if (any(s.kind != OutputKind.USER_OUTPUT for s in ep.graph_signature.output_specs)
            or any(n.op == 'call_function' and getattr(getattr(n.target, '_schema', None), 'is_mutable', False)
                   for n in nodes)):
        return answer()
    placeholders = [n for n in nodes if n.op == 'placeholder']
    specs, args = binding.contract['inputs'], binding.runtime_args
    signature = ep.graph_signature.input_specs
    if not len(placeholders) == len(specs) == len(args) == len(signature):
        raise ValueError('static values require complete ordered input bindings')
    excluded_storage = {value.untyped_storage().data_ptr()
                        for value, captured in zip(args, signature)
                        if captured.kind != InputKind.BUFFER and isinstance(value, torch.Tensor)
                        and value.device.type == 'cpu' and value.numel()}
    total = 0
    for node, spec, value, captured in zip(placeholders, specs, args, signature):
        if node.name != spec.get('name') or node.name != getattr(captured.arg, 'name', None):
            raise ValueError('static value input binding names disagree')
        if captured.kind != InputKind.BUFFER or spec.get('kind') != 'buffer':
            continue
        if spec.get('target') != captured.target:
            raise ValueError('static buffer binding target disagrees')
        size = _size(value, torch)
        metadata = node.meta.get('val')
        if (type(value) is not torch.Tensor or size is None or total + size > _MAX_TOTAL_BYTES
                or not isinstance(metadata, torch.Tensor) or value.dtype != metadata.dtype
                or tuple(value.shape) != tuple(metadata.shape) or len(known) >= _MAX_VALUES
                or (value.numel() and value.untyped_storage().data_ptr() in excluded_storage)
                or not torch.isfinite(value).all().item()):
            continue
        frozen = value.detach().clone(memory_format=torch.contiguous_format)
        known[node.name] = frozen
        dependencies[node.name] = {node.name: {
            'name': node.name, 'target': spec.get('target'),
            'sha256': static_tensor_sha256(frozen),
            'shape': list(frozen.shape), 'dtype': str(frozen.dtype).removeprefix('torch.')}}
        if include_buffer_leaves:
            values[node.name] = frozen
            provenance[node.name] = {
                'operator': str(node.target), 'source_nodes': [],
                'shape': list(frozen.shape), 'dtype': str(frozen.dtype).removeprefix('torch.'),
                'buffer_dependencies': list(dependencies[node.name].values()),
            }
        total += size

    names = {
        'arange': ('default', 'start', 'start_step'),
        'zeros': ('default',), 'ones': ('default',), 'full': ('default',),
        'scalar_tensor': ('default',),
        'new_zeros': ('default',), 'new_ones': ('default',), 'new_full': ('default',),
        'slice': ('Tensor',), 'select': ('int',), 'unsqueeze': ('default',),
        'squeeze': ('default', 'dim', 'dims'), 'expand': ('default',),
        'view': ('default',), 'reshape': ('default',), 'permute': ('default',),
        'transpose': ('int',), 't': ('default',), 'clone': ('default',),
        'contiguous': ('default',), 'detach': ('default',),
        'alias': ('default',), 'repeat': ('default',),
        'sub': ('Tensor', 'Scalar'), 'diff': ('default',), 'cumsum': ('default',),
        'gather': ('default',), 'index_select': ('default',), 'index': ('Tensor',),
        '_to_copy': ('default',), 'to': ('dtype',),
        'ge': ('Scalar', 'Tensor'), 'gt': ('Scalar', 'Tensor'),
        'le': ('Scalar', 'Tensor'), 'lt': ('Scalar', 'Tensor'),
        'eq': ('Scalar', 'Tensor'), 'ne': ('Scalar', 'Tensor'),
        '__and__': ('Scalar', 'Tensor'), '__or__': ('Scalar', 'Tensor'),
        '__xor__': ('Scalar', 'Tensor'),
        'logical_and': ('default',), 'logical_or': ('default',),
        'logical_xor': ('default',), 'logical_not': ('default',),
        'where': ('self', 'ScalarOther', 'ScalarSelf', 'Scalar'),
    }
    allowed = {getattr(getattr(torch.ops.aten, name), overload)
               for name, overloads in names.items() for overload in overloads}
    new_ops = {torch.ops.aten.new_zeros.default, torch.ops.aten.new_ones.default,
               torch.ops.aten.new_full.default}
    mode = FakeTensorMode()
    for node in nodes:
        expected = node.meta.get('val')
        size = _size(expected, torch)
        if (node.op != 'call_function' or not isinstance(node.target, torch._ops.OpOverload)
                or node.target not in allowed or size is None
                or total + size > _MAX_TOTAL_BYTES or len(known) >= _MAX_VALUES):
            continue
        used = []

        def resolve(value):
            if isinstance(value, torch.fx.Node):
                used.append(value.name)
                return known[value.name]
            if isinstance(value, (list, tuple)):
                return type(value)(resolve(x) for x in value)
            if (value is None or type(value) in (bool, int)
                    or (type(value) is float and isfinite(value))
                    or isinstance(value, (torch.dtype, torch.layout, torch.memory_format))):
                return value
            if isinstance(value, torch.device) and value.type == 'cpu':
                return value
            raise ValueError('nonstatic argument')

        try:
            arguments = node.args
            if node.target in new_ops:
                if not arguments or not isinstance(arguments[0], torch.fx.Node):
                    continue
                reference = arguments[0].meta.get('val')
                if (not isinstance(reference, torch.Tensor) or reference.layout != torch.strided
                        or reference.device.type != 'cpu'):
                    continue
                # new_* never reads self data. A scalar preserves its dtype/device.
                stub = torch.empty((), dtype=reference.dtype, device='cpu')
                arguments = (stub,) + arguments[1:]
                real_args = (stub,) + tuple(resolve(x) for x in arguments[1:])
            else:
                real_args = tuple(resolve(x) for x in arguments)
            kwargs = {key: resolve(value) for key, value in node.kwargs.items()}
            if str(node.target) in ('aten.sub.Tensor','aten.sub.Scalar','aten.diff.default','aten.cumsum.default'):
                if any(isinstance(x,torch.Tensor) and x.dtype not in
                       (torch.bool,torch.int32,torch.int64) for x in real_args):
                    continue
            if kwargs.get('pin_memory') not in (None, False):
                continue
            # Prove the actual operation's shape before any real allocation.
            def fake(value):
                if type(value) is torch.Tensor:
                    return mode.from_tensor(value, static_shapes=True)
                if isinstance(value, (list, tuple)):
                    return type(value)(fake(x) for x in value)
                return value
            with mode:
                predicted = node.target(*fake(real_args), **kwargs)
            if (_size(predicted, torch) != size or predicted.dtype != expected.dtype
                    or tuple(predicted.shape) != tuple(expected.shape)):
                continue
            with torch.no_grad():
                result = node.target(*real_args, **kwargs)
            if (type(result) is not torch.Tensor or _size(result, torch) != size
                    or result.dtype != expected.dtype or tuple(result.shape) != tuple(expected.shape)
                    or not torch.isfinite(result).all().item()):
                continue
            result = result.detach().clone(memory_format=torch.contiguous_format)
        except (KeyError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):
            continue
        roots = {key: record for name in used for key, record in dependencies[name].items()}
        known[node.name] = values[node.name] = result
        dependencies[node.name] = roots
        provenance[node.name] = {
            'operator': str(node.target), 'source_nodes': sorted(set(used)),
            'shape': list(result.shape), 'dtype': str(result.dtype).removeprefix('torch.'),
            'buffer_dependencies': [roots[key] for key in sorted(roots)]}
        total += size
    return answer()
