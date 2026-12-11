"""Bounded compile-time preparation of static indices, layouts and predicates.

Only frozen buffer values and literal constructors enter this evaluator. Runtime
inputs and parameters are never read; ``new_*`` may use reference metadata only.
Buffer-derived values require the caller to enforce the returned hash invariants.
"""
from hashlib import sha256
import json
from math import copysign, isfinite, prod
from operator import getitem

_MAX_TENSOR_BYTES = 64 << 10
_MAX_TOTAL_BYTES = 1 << 20
_MAX_VALUES = 256
_UNIFORM_FACTORIES = {'aten.zeros.default': 0, 'aten.ones.default': 1, 'aten.full.default': None}
_UNIFORM_LAYOUTS = frozenset('aten.' + name for name in (
    'slice.Tensor', 'select.int', 'unsqueeze.default', 'squeeze.default', 'squeeze.dim',
    'squeeze.dims', 'expand.default', 'view.default', 'reshape.default', 'permute.default',
    'transpose.int', 't.default', 'clone.default', 'contiguous.default', 'detach.default',
    'alias.default', 'repeat.default', 'upsample_nearest2d.vec', 'upsample_nearest2d.default'))
_UNIFORM_CASTS = frozenset(('aten._to_copy.default', 'aten.to.dtype'))
_UNIFORM_BOOL = frozenset(('aten.logical_not.default', 'aten.bitwise_not.default', 'aten.all.dim',
                           'aten.any.dim', 'aten.sum.dim_IntList'))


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


def _literal_uniform(node, uniform, resolve, mode, torch):
    """Prove one scalar across a literal mask chain without reading tensor storage."""
    target = str(node.target)
    expected = node.meta.get('val')
    if (not isinstance(expected, torch.Tensor) or expected.device.type != 'cpu'
            or expected.layout != torch.strided or expected.requires_grad or expected.ndim > 8
            or any(type(n) is not int or n < 1 for n in expected.shape)
            or expected.dtype not in (torch.bool, torch.int32, torch.int64,
                                      torch.float32, torch.bfloat16)):
        raise ValueError('unqualified literal mask metadata')
    if target in _UNIFORM_FACTORIES:
        args = tuple(resolve(x) for x in node.args)
        kwargs = {key: resolve(value) for key, value in node.kwargs.items()}
        scalar = _UNIFORM_FACTORIES[target]
        if scalar is None:
            scalar = args[1] if len(args) == 2 else kwargs.get('fill_value')
        if type(scalar) not in (int, float, bool) or scalar not in (0, 1):
            raise ValueError('literal mask constructor needs zero or one')
        if type(scalar) is float and scalar == 0.0 and copysign(1.0, scalar) < 0:
            raise ValueError('literal mask constructor requires positive zero')
        used = []
    else:
        if target not in _UNIFORM_LAYOUTS | _UNIFORM_CASTS | _UNIFORM_BOOL:
            raise ValueError('unsupported uniform operation')
        if not node.args or not isinstance(node.args[0], torch.fx.Node):
            raise ValueError('uniform input requires a proven tensor')
        source = node.args[0]
        scalar = uniform[source.name]
        metadata = source.meta['val']
        with mode:
            fake_source = torch.empty_strided(metadata.shape, metadata.stride(), dtype=metadata.dtype)
        args = (fake_source,) + tuple(resolve(x) for x in node.args[1:])
        kwargs = {key: resolve(value) for key, value in node.kwargs.items()}
        if target in _UNIFORM_BOOL:
            if metadata.dtype != torch.bool:
                raise ValueError('boolean propagation requires an actual bool tensor')
            if target in ('aten.bitwise_not.default', 'aten.logical_not.default'):
                scalar = not scalar
            elif target == 'aten.sum.dim_IntList':
                dims = args[1] if len(args) >= 2 else kwargs.get('dim')
                if (expected.dtype not in (torch.int32, torch.int64)
                        or not isinstance(dims, (tuple, list))
                        or any(type(d) is not int or not -metadata.ndim <= d < metadata.ndim for d in dims)):
                    raise ValueError('uniform mask sum requires static axes and integer accumulation')
                axes = {d % metadata.ndim for d in dims} if dims else set(range(metadata.ndim))
                if dims and len(axes) != len(dims):
                    raise ValueError('uniform mask sum requires distinct axes')
                scalar = int(scalar) * prod(metadata.shape[d] for d in axes)
                if scalar >= 1 << (31 if expected.dtype == torch.int32 else 63):
                    raise ValueError('uniform mask sum exceeds its accumulation width')
        used = [source.name]
    if kwargs.get('pin_memory') not in (None, False):
        raise ValueError('uniform constants require unpinned tensors')
    with mode:
        predicted = node.target(*args, **kwargs)
    if (predicted.device != expected.device or predicted.dtype != expected.dtype
            or tuple(predicted.shape) != tuple(expected.shape)):
        raise ValueError('uniform literal differs from captured metadata')
    # Path values originate from 0/1 and boolean counts. Use Torch for casts.
    return torch.scalar_tensor(scalar, dtype=expected.dtype, device='cpu').item(), used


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
    values, provenance, known, dependencies, uniform = {}, {}, {}, {}, {}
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
        'linspace': ('default',),
        'meshgrid': ('indexing',),
        'zeros': ('default',), 'ones': ('default',), 'full': ('default',),
        'scalar_tensor': ('default',),
        'new_zeros': ('default',), 'new_ones': ('default',), 'new_full': ('default',),
        'slice': ('Tensor',), 'select': ('int',), 'unsqueeze': ('default',),
        'squeeze': ('default', 'dim', 'dims'), 'expand': ('default',), 'expand_copy': ('default',),
        'view': ('default',), 'reshape': ('default',), 'permute': ('default',),
        'transpose': ('int',), 't': ('default',), 'clone': ('default',),
        'contiguous': ('default',), 'detach': ('default',),
        'alias': ('default',), 'repeat': ('default',),
        'cat': ('default',), 'stack': ('default',),
        'add': ('Tensor', 'Scalar'),
        'sub': ('Tensor', 'Scalar'), 'diff': ('default',), 'cumsum': ('default',),
        'mul': ('Tensor', 'Scalar'), 'floor': ('default',),
        'div': ('Tensor', 'Scalar', 'Tensor_mode', 'Scalar_mode'),
        'pow': ('Scalar', 'Tensor_Scalar'),
        'gather': ('default',), 'index_select': ('default',), 'index': ('Tensor',),
        '_to_copy': ('default',), 'to': ('dtype',),
        'ge': ('Scalar', 'Tensor'), 'gt': ('Scalar', 'Tensor'),
        'le': ('Scalar', 'Tensor'), 'lt': ('Scalar', 'Tensor'),
        'eq': ('Scalar', 'Tensor'), 'ne': ('Scalar', 'Tensor'),
        '__and__': ('Scalar', 'Tensor'), '__or__': ('Scalar', 'Tensor'),
        '__xor__': ('Scalar', 'Tensor'),
        'logical_and': ('default',), 'logical_or': ('default',),
        'logical_xor': ('default',), 'logical_not': ('default',),
        'bitwise_not': ('default',), 'all': ('dim',), 'sum': ('dim_IntList',),
        'upsample_nearest2d': ('vec',),
        'where': ('self', 'ScalarOther', 'ScalarSelf', 'Scalar'),
    }
    allowed = {getattr(getattr(torch.ops.aten, name), overload)
               for name, overloads in names.items() for overload in overloads}
    new_ops = {torch.ops.aten.new_zeros.default, torch.ops.aten.new_ones.default,
               torch.ops.aten.new_full.default}
    grid_op = torch.ops.aten.meshgrid.indexing
    grids = set()

    def result_size(value, *, grid):
        if not grid:
            return _size(value, torch)
        if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= 3:
            return None
        sizes = [_size(part, torch) for part in value]
        return sum(sizes) if all(size is not None for size in sizes) and sum(sizes) <= _MAX_TENSOR_BYTES else None

    def same_contract(actual, expected, *, grid):
        if grid:
            return (isinstance(actual, (tuple, list)) and len(actual) == len(expected)
                    and all(same_contract(a, b, grid=False) for a, b in zip(actual, expected)))
        return (isinstance(actual, torch.Tensor) and actual.dtype == expected.dtype
                and tuple(actual.shape) == tuple(expected.shape))

    mode = FakeTensorMode(allow_fallback_kernels=False)
    for node in nodes:
        is_grid = node.target is grid_op
        is_projection = (node.target is getitem and len(node.args) == 2 and not node.kwargs
                         and isinstance(node.args[0], torch.fx.Node) and node.args[0] in grids
                         and type(node.args[1]) is int)
        if node.op != 'call_function' or len(dependencies) >= _MAX_VALUES:
            continue
        expected = node.meta.get('val')
        size = result_size(expected, grid=is_grid)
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
            if type(value) is str and (
                    is_grid and value in ('ij', 'xy')
                    or node.target in (torch.ops.aten.div.Tensor_mode, torch.ops.aten.div.Scalar_mode)
                    and value in ('floor', 'trunc')):
                return value
            raise ValueError('nonstatic argument')

        target = str(node.target)
        if target in _UNIFORM_FACTORIES.keys() | _UNIFORM_LAYOUTS | _UNIFORM_CASTS | _UNIFORM_BOOL:
            def literal(value):
                if isinstance(value, torch.fx.Node):
                    raise ValueError('literal mask arguments cannot read tensors')
                if isinstance(value, (list, tuple)):
                    return type(value)(literal(part) for part in value)
                return resolve(value)

            try:
                scalar, source_names = _literal_uniform(node, uniform, literal, mode, torch)
            except (KeyError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):
                pass
            else:
                uniform[node.name] = scalar
                dependencies[node.name] = {}
                provenance[node.name] = {'operator': target, 'source_nodes': source_names,
                                         'shape': list(expected.shape),
                                         'dtype': str(expected.dtype).removeprefix('torch.'),
                                         'buffer_dependencies': []}
                if expected.dtype is torch.bool:
                    provenance[node.name]['literal_bool'] = scalar
                if size is not None and total + size <= _MAX_TOTAL_BYTES:
                    value = torch.full(tuple(expected.shape), scalar, dtype=expected.dtype, device='cpu')
                    known[node.name] = values[node.name] = value
                    total += size
                continue
        if ((node.target not in allowed and not is_projection) or size is None
                or total + size > _MAX_TOTAL_BYTES):
            continue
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
            # Coordinate math can fold literal tables without authorizing new
            # specialization of caller-supplied state.
            if target in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.mul.Tensor', 'aten.mul.Scalar',
                          'aten.floor.default') and any(
                    dependencies[name] for name in used):
                continue
            if str(node.target) in ('aten.sub.Tensor','aten.sub.Scalar','aten.diff.default','aten.cumsum.default'):
                if any(isinstance(x,torch.Tensor) and x.dtype not in
                       (torch.bool,torch.int32,torch.int64) for x in real_args):
                    continue
            if node.target is torch.ops.aten.sum.dim_IntList and (
                    not real_args or not isinstance(real_args[0], torch.Tensor)
                    or real_args[0].dtype != torch.bool):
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
            if result_size(predicted, grid=is_grid) != size or not same_contract(predicted, expected, grid=is_grid):
                continue
            with torch.no_grad():
                result = node.target(*real_args, **kwargs)
            if result_size(result, grid=is_grid) != size or not same_contract(result, expected, grid=is_grid):
                continue
            parts = result if is_grid else (result,)
            if any(type(part) is not torch.Tensor or not torch.isfinite(part).all().item() for part in parts):
                continue
            parts = tuple(part.detach().clone(memory_format=torch.contiguous_format) for part in parts)
        except (KeyError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):
            continue
        roots = {key: record for name in used for key, record in dependencies[name].items()}
        dependencies[node.name] = roots
        total += size
        if is_grid:
            # Tuple nodes are proof inputs only, never standalone EDF bindings.
            grids.add(node)
            known[node.name] = parts
            provenance[node.name] = {
                'operator': str(node.target), 'source_nodes': sorted(set(used)),
                'buffer_dependencies': [roots[key] for key in sorted(roots)]}
            continue
        result = known[node.name] = values[node.name] = parts[0]
        provenance[node.name] = {
            'operator': str(node.target), 'source_nodes': sorted(set(used)),
            'shape': list(result.shape), 'dtype': str(result.dtype).removeprefix('torch.'),
            'buffer_dependencies': [roots[key] for key in sorted(roots)]}
        # A computed boolean that is constant (e.g. arange >= 0) continues as a literal, so
        # broadcasts too large to hold as values (an [S, S] keep mask) stay provable.
        if (result.dtype is torch.bool and not roots and result.numel()
                and bool(result.all().item()) == bool(result.any().item())):
            uniform[node.name] = bool(result.flatten()[0].item())
            provenance[node.name]['literal_bool'] = uniform[node.name]
    return answer()
