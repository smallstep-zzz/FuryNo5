"""Collect closed, static unary layout regions without promising Torch aliases.

The surrounding capture must already reject observable mutations. These regions
preserve tensor values; dense TCL outputs do not preserve view aliasing.
"""
from math import prod
from .edf_export import EDFExportError, _tensor
from .tcl_layout import _dim, _strides, build_layout


# Dense transport can carry a large source to a small tile without expanding it.
_MAX_LAYOUT_VALUE_BYTES = 64 << 20
_MAX_LAYOUT_TRANSPORT_BYTES = 128 << 20
_TRANSPORT_OPS = {'slice', 'select', 'permute', 'transpose', 't', 'view', 'reshape', 'unsqueeze', 'clone', 'contiguous', 'alias'}


def align_atan2_slabs(exported):
    """Keep small odd-sized angle kernels out of the SDK's masked tile search."""
    import torch

    aten=torch.ops.aten
    graph=exported.graph
    changed=0
    for node in tuple(graph.nodes):
        if node.target!=aten.atan2.default or len(node.args)!=2 or node.kwargs:
            continue
        values=[arg.meta.get('val') if isinstance(arg,torch.fx.Node) else None for arg in node.args]
        if any(not isinstance(x,torch.Tensor) or not x.is_contiguous() or x.ndim<1
               or x.dtype not in (torch.float32,torch.bfloat16) or any(type(s) is not int for s in x.shape)
               for x in values):
            continue
        if values[0].shape!=values[1].shape or values[0].dtype!=values[1].dtype:continue
        shape=tuple(values[0].shape);count=prod(shape)
        if not 1<=count<32:continue

        def emit(target,*args):
            result=graph.call_function(target,args)
            result.meta['val']=target(*(arg.meta['val'] if isinstance(arg,torch.fx.Node) else arg for arg in args))
            return result

        with graph.inserting_before(node):
            packed=[]
            for operand in node.args:
                flat=emit(aten.reshape.default,operand,[count])
                padded=emit(aten.constant_pad_nd.default,flat,[0,32-count],0.)
                packed.append(emit(aten.reshape.default,padded,[4,8]))
            tile=emit(aten.atan2.default,*packed)
            flat=emit(aten.reshape.default,tile,[32])
            sliced=emit(aten.slice.Tensor,flat,0,0,count,1)
        node.target=aten.reshape.default
        node.args=(sliced,list(shape))
        node.meta['val']=aten.reshape.default(sliced.meta['val'],list(shape))
        changed+=1
    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def _operation(node, torch):
    """Read only the qualified ATen overloads and their static attributes."""
    aten = torch.ops.aten
    signatures = {
        aten.unsqueeze.default: ('unsqueeze', ('dim',), {}),
        aten.squeeze.default: ('squeeze', (), {}),
        aten.squeeze.dim: ('squeeze', ('dim',), {}),
        aten.squeeze.dims: ('squeeze', ('dim',), {}),
        aten.expand.default: ('expand', ('size', 'implicit'), {'implicit': False}),
        aten.expand_copy.default: ('expand', ('size', 'implicit'), {'implicit': False}),
        aten.tile.default: ('tile', ('dims',), {}),
        aten.repeat.default: ('tile', ('repeats',), {}),
        aten.repeat_interleave.self_int: ('repeat_interleave', ('repeats', 'dim'), {'dim': None, 'output_size': None}),
        aten.slice.Tensor: ('slice', ('dim', 'start', 'end', 'step'),
                            {'dim': 0, 'start': None, 'end': None, 'step': 1}),
        aten.flip.default: ('flip', ('dims',), {}),
        aten.diagonal.default: ('diagonal', ('offset', 'dim1', 'dim2'),
                                {'offset': 0, 'dim1': 0, 'dim2': 1}),
        aten.as_strided.default: ('as_strided', ('size', 'stride', 'storage_offset'), {'storage_offset': None}),
        aten.reflection_pad1d.default: ('reflect_pad', ('padding',), {}),
        aten.reflection_pad2d.default: ('reflect_pad', ('padding',), {}),
        aten.reflection_pad3d.default: ('reflect_pad', ('padding',), {}),
        aten.replication_pad1d.default: ('replicate_pad', ('padding',), {}),
        aten.replication_pad2d.default: ('replicate_pad', ('padding',), {}),
        aten.replication_pad3d.default: ('replicate_pad', ('padding',), {}),
        aten.select.int: ('select', ('dim', 'index'), {}),
        aten.permute.default: ('permute', ('dims',), {}),
        aten.transpose.int: ('transpose', ('dim0','dim1'), {}),
        aten.t.default: ('t', (), {}),
        aten.numpy_T.default: ('t', (), {}),
        aten.view.default: ('view', ('size',), {}),
        aten._unsafe_view.default: ('view', ('size',), {}),
        aten.reshape.default: ('reshape', ('shape',), {}),
        aten.alias.default: ('alias', (), {}),
        aten.clone.default: ('clone', (), {'memory_format': None}),
        aten.contiguous.default: ('contiguous', (), {'memory_format': torch.contiguous_format}),
    }
    if node.op != 'call_function' or node.target not in signatures:
        return None
    op, positional, defaults = signatures[node.target]
    if not node.args or not isinstance(node.args[0], torch.fx.Node):
        raise ValueError(f'{op} requires one tensor node as its first argument')
    if len(node.args) - 1 > len(positional):
        raise ValueError(f'unqualified {op} positional attributes')
    attrs = dict(defaults)
    supplied = dict(zip(positional, node.args[1:]))
    if set(node.kwargs) - set(positional) - set(defaults) or set(node.kwargs) & set(supplied):
        raise ValueError(f'unqualified {op} attributes')
    attrs.update(supplied)
    attrs.update(node.kwargs)
    if set(positional) - set(attrs):
        raise ValueError(f'missing {op} attributes')
    if op in ('flip', 'diagonal', 'as_strided'):
        return _affine_operation(node, op, attrs, torch)
    if op in ('reflect_pad', 'replicate_pad'):
        rank = int(node.target._schema.name[-2])
        source = node.args[0].meta.get('val')
        if (not isinstance(source, torch.Tensor) or source.ndim not in (rank+1, rank+2)
                or not isinstance(attrs['padding'], (tuple, list))
                or len(attrs['padding']) != rank*2 or any(type(n) is not int for n in attrs['padding'])):
            raise ValueError('padding requires static spatial extents')
        return {'op': 'border_pad', 'mode': op, 'padding': list(attrs['padding'])}
    if op == 'squeeze':
        shape = list(node.args[0].meta['val'].shape)
        rank = len(shape)
        dims = attrs.get('dim', tuple(range(rank)))
        if type(dims) is int:
            dims = (dims,)
        if not isinstance(dims, (tuple, list)) or any(type(d) is not int or not -rank <= d < rank for d in dims):
            raise ValueError('squeeze requires static in-range dimensions')
        axes = {dim % rank for dim in dims}
        if len(axes) != len(dims) or any(type(shape[dim]) is not int for dim in axes):
            raise ValueError('squeeze requires distinct dimensions and static shape')
        op = 'reshape'
        attrs = {'shape': [size for dim, size in enumerate(shape) if dim not in axes or size != 1]}
    elif op == 't':
        rank=len(node.args[0].meta['val'].shape)
        if rank == 0 or (node.target == aten.t.default and rank not in (1,2)):
            raise ValueError('t requires a non-scalar input and supports rank one or two')
        op='permute';attrs={'dims':list(reversed(range(rank)))}
    elif op == 'transpose':
        rank = len(node.args[0].meta['val'].shape)
        if any(type(attrs[k]) is not int or not -rank <= attrs[k] < rank for k in ('dim0','dim1')):
            raise ValueError('transpose requires static in-range dimensions')
        dims=list(range(rank));a,b=attrs['dim0']%rank,attrs['dim1']%rank
        dims[a],dims[b]=dims[b],dims[a];op='permute';attrs={'dims':dims}
    if op == 'expand':
        if attrs.pop('implicit') is not False:
            raise ValueError('implicit expand is not qualified')
        attrs['shape'] = attrs.pop('size')
        if node.target == aten.expand_copy.default:
            op = 'expand_copy'
    elif op == 'tile':
        attrs = {'repeats': next(iter(attrs.values()))}
    elif op == 'repeat_interleave':
        source = node.args[0].meta.get('val')
        dim, repeats = attrs['dim'], attrs['repeats']
        if (not isinstance(source, torch.Tensor)
                or type(dim) is not int or not -source.ndim <= dim < source.ndim
                or type(repeats) is not int or repeats < 1
                or type(source.shape[dim]) is not int
                or attrs['output_size'] is not None
                and (type(attrs['output_size']) is not int or attrs['output_size'] != source.shape[dim]*repeats)):
            raise ValueError('repeat_interleave needs static positive repeats and an explicit axis')
        attrs.pop('output_size')
    elif op == 'view':
        attrs['shape'] = attrs.pop('size')
    elif op in ('clone', 'contiguous'):
        memory_format = attrs.pop('memory_format')
        if memory_format is torch.contiguous_format:
            op = 'contiguous'
        elif op != 'clone' or (memory_format is not None and memory_format is not torch.preserve_format):
            raise ValueError(f'unqualified {op} memory_format')
    for name, value in attrs.items():
        if name in ('shape', 'dims') or name == 'repeats' and op == 'tile':
            if not isinstance(value, (tuple, list)) or not value or any(type(x) is not int for x in value):
                raise ValueError(f'{op} requires static integer {name}')
        elif value is not None and type(value) is not int:
            raise ValueError(f'{op} requires static integer {name}')
    if op == 'view':
        source, result = node.args[0].meta.get('val'), node.meta.get('val')
        if (isinstance(source, torch.Tensor) and isinstance(result, torch.Tensor)
                and source.layout == result.layout == torch.strided
                and source.device.type == result.device.type == 'cpu'
                and source.dtype == result.dtype and not source.is_contiguous()
                and all(type(x) is int and x > 0 for x in (*source.shape, *result.shape))
                and all(type(x) is int and x >= 0 for x in (*source.stride(), *result.stride(),
                                                                          source.storage_offset(), result.storage_offset()))):
            try:
                # A legal strided view has reshape's value order. Prove the
                # captured contract on metadata, without reading values.
                viewed = torch.empty_strided(source.shape, source.stride(),
                                             dtype=source.dtype, device='meta').view(attrs['shape'])
            except (RuntimeError, ValueError):
                pass
            else:
                if (tuple(result.shape) == tuple(viewed.shape)
                        # Singleton strides do not affect addressed elements.
                        and all(size == 1 or actual == expected for size, actual, expected
                                in zip(viewed.shape, result.stride(), viewed.stride()))
                        and result.storage_offset() == source.storage_offset()):
                    op = 'reshape'
    return {'op': op, **attrs}


def _affine_operation(node, op, attrs, torch):
    source, output = node.args[0].meta.get('val'), node.meta.get('val')
    if op == 'as_strided' and isinstance(source, torch.Tensor) and not source.is_contiguous():
        return None
    if (not isinstance(source, torch.Tensor) or not isinstance(output, torch.Tensor)
            or not source.is_contiguous() or not source.ndim or not output.ndim
            or any(type(n) is not int or n <= 0 for n in (*source.shape, *output.shape))):
        raise ValueError('affine layout needs positive static dimensions and dense input')
    strides = _strides(source.shape)
    if op == 'flip':
        dims = attrs['dims']
        if not isinstance(dims, (list, tuple)):
            raise ValueError('flip needs explicit static dimensions')
        dims = [_dim(d, source.ndim) for d in dims]
        if len(set(dims)) != len(dims):
            raise ValueError('flip dimensions must be distinct')
        if not any(source.shape[i] > 1 for i in dims):
            return {'op': 'clone'}
        offset = sum((source.shape[d]-1)*strides[d] for d in dims)
        strides = [(-s if i in dims else s) for i, s in enumerate(strides)]
    elif op == 'diagonal':
        first, second = (_dim(attrs[key], source.ndim) for key in ('dim1', 'dim2'))
        shift = attrs['offset']
        if first == second or type(shift) is not int:
            raise ValueError('diagonal needs distinct axes and a static offset')
        offset = max(0, -shift)*strides[first] + max(0, shift)*strides[second]
        strides = [s for i, s in enumerate(strides) if i not in (first, second)] + [strides[first]+strides[second]]
    else:
        if (source.storage_offset() != 0 or attrs['storage_offset'] is not None
                and type(attrs['storage_offset']) is not int
                or not isinstance(attrs['stride'], (list, tuple))
                or any(type(s) is not int or s < 0 for s in attrs['stride'])):
            raise ValueError('as_strided needs a zero-offset source and static nonnegative strides')
        offset = 0 if attrs['storage_offset'] is None else attrs['storage_offset']
        strides = attrs['stride']
    return {'op': 'affine', 'shape': list(output.shape), 'strides': list(strides),
            'offset': offset, 'copy': op == 'flip'}


def layout_boundary_reason(node):
    """Return a rejection tag, or prove a static layout using public metadata."""
    import torch
    try:
        operation = _operation(node, torch)
    except (ValueError, KeyError, TypeError):
        return 'layout_attributes'
    if operation is None:
        return 'not_layout'
    source, result = node.args[0].meta.get('val'), node.meta.get('val')
    if (not isinstance(source, torch.Tensor) or not isinstance(result, torch.Tensor)
            or source.layout != torch.strided or result.layout != torch.strided
            or source.device.type != 'cpu' or result.device.type != 'cpu'
            or source.dtype != result.dtype or source.requires_grad or result.requires_grad
            or any(type(x) is not int or x <= 0 for x in (*source.shape, *result.shape))
            or any(type(x) is not int or x < 0 for x in (*source.stride(), *result.stride(),
                                                       source.storage_offset(), result.storage_offset()))):
        return 'layout_metadata'
    try:
        program = build_layout(source.shape, str(source.dtype).removeprefix('torch.'), [operation])
        if tuple(result.shape) != program.output_shape:
            return 'layout_metadata'
        limit = (_MAX_LAYOUT_TRANSPORT_BYTES if operation['op'] in _TRANSPORT_OPS
                 else _MAX_LAYOUT_VALUE_BYTES)
        if max(prod(source.shape), prod(result.shape)) * source.element_size() > limit:
            return 'layout_value_limit'
        replay_input = torch.empty_strided(source.shape, source.stride(), dtype=source.dtype, device='meta')
        replay = node.target(replay_input, *node.args[1:], **node.kwargs)
        offset = result.storage_offset()
        # Only a view keeps the source offset; a materializing op (repeat_interleave,
        # reshape of a non-viewable slice) starts fresh storage at 0.
        if operation['op'] != 'repeat_interleave' and replay._is_view():
            offset -= source.storage_offset()
        if (tuple(replay.shape) != tuple(result.shape) or replay.dtype != result.dtype
                or any(size != 1 and actual != expected for size, actual, expected
                       in zip(replay.shape, result.stride(), replay.stride()))
                or replay.storage_offset() != offset):
            return 'layout_metadata'
    except (ValueError, RuntimeError, KeyError, TypeError):
        return 'layout_attributes'
    return None


def layout_frontier_reason(node, value_consumer_reason):
    """Prove all uses reach value consumers through bounded static layouts.

    Outputs, mutations and unknown/stride-sensitive consumers retain their guard
    tags. A shared frontier can then use one dense packing operation.
    """
    pending = [(node, user) for user in node.users]
    seen = set()
    reached_value = False
    while pending:
        source, user = pending.pop()
        reason = value_consumer_reason(user)
        if reason is None:
            reached_value = True
            continue
        if not user.args or user.args[0] is not source:
            return reason
        if user in seen:
            continue
        if len(seen) >= 64:
            return 'layout_frontier_limit'
        seen.add(user)
        proof = layout_boundary_reason(user)
        if proof is not None:
            return reason if proof == 'not_layout' else proof
        if not user.users:
            return 'unconsumed_layout'
        pending.extend((user, following) for following in user.users)
    return None if reached_value else 'no_value_frontier'


def collect_layout(node, *, max_ops=8, max_value_bytes=None):
    """Return the furthest qualified dense prefix, or ``None`` at an unsafe edge.

    Internal nodes must have exactly one user, as that user's first tensor input.
    Noncontiguous intermediate views are allowed, never escaping/consumed tails.
    Known unsupported first-operation attributes raise ``ValueError``; a later
    unsupported operation is a boundary and remains for the caller to handle.
    """
    import torch
    if type(max_ops) is not int or max_ops <= 0:
        raise ValueError('max_ops must be a positive static integer')
    if max_value_bytes is not None and (type(max_value_bytes) is not int or max_value_bytes <= 0):
        raise ValueError('max_value_bytes must be a positive static integer')
    if not isinstance(node, torch.fx.Node):
        return None
    first = _operation(node, torch)
    if first is None:
        return None
    input_node = node.args[0]
    try:
        input_spec = _tensor(input_node.meta.get('val'), input_node.name)
    except EDFExportError:
        return None
    if not input_spec['shape'] or input_spec['dtype'] not in ('bfloat16', 'float32', 'int32', 'int64'):
        return None
    element_bytes = {'bfloat16':2,'float32':4,'int32':4,'int64':8}[input_spec['dtype']]
    expected_dtype = {'bfloat16': 'bf16', 'float32': 'f32', 'int32': 'i32', 'int64': 'i64'}[input_spec['dtype']]
    transport_limit = _MAX_LAYOUT_TRANSPORT_BYTES if max_value_bytes is None else max_value_bytes
    max_value_bytes = _MAX_LAYOUT_VALUE_BYTES if max_value_bytes is None else max_value_bytes
    input_bytes = prod(input_spec['shape']) * element_bytes
    operations, consumed, best = [], [], None
    current, operation = node, first
    while len(consumed) < max_ops:
        try:
            program = build_layout(input_spec['shape'], input_spec['dtype'], operations + [operation])
        except ValueError:
            if not consumed:
                raise
            break
        # An expanded intermediate can materialize before a later tiny slice.
        limit = (transport_limit if operation['op'] in _TRANSPORT_OPS
                 and all(item['op'] in _TRANSPORT_OPS for item in operations) else max_value_bytes)
        if (program.dtype != expected_dtype
                or max(input_bytes, prod(program.output_shape) * element_bytes) > limit):
            break
        value = current.meta.get('val')
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.device.type != 'cpu' or any(type(x) is not int or x <= 0 for x in value.shape)
                or tuple(value.shape) != program.output_shape
                or str(value.dtype).removeprefix('torch.') != input_spec['dtype']):
            break
        consumed.append(current)
        operations.append(operation)
        try:
            output_spec = _tensor(value, current.name)
        except EDFExportError:
            output_spec = None
        if output_spec is not None:
            # _tensor already proves contiguity. Size-one-axis strides do not
            # affect addresses; this value-only region promises dense storage.
            output_spec['stride']=list(program.output_stride)
            best = {'last': current, 'consumed': tuple(consumed), 'input': input_node,
                    'operations': list(operations), 'input_spec': input_spec, 'output_spec': output_spec}
        if len(current.users) != 1:
            break
        following = next(iter(current.users))
        if not following.args or following.args[0] is not current:
            break
        try:
            operation = _operation(following, torch)
        except ValueError:
            break
        if operation is None:
            break
        current = following
    return best
