"""Prove closed numeric padding/causal masks without a boolean tensor ABI."""
from math import isfinite, prod

from .edf_export import EDFExportError, _tensor


def collect_attention_masks(graph, *, max_elements=1048576):
    """Recognize only ``where(mask != 0, 0, value)`` broadcast over queries.

    Integer coordinate labels prove indexing/broadcast semantics without reading
    model inputs or buffers. Constant evaluation accepts literal-only operations.
    A causal guard must match the exact lower triangle of the query/key grid.
    Escaping boolean intermediates remain ordinary graph nodes.
    """
    import torch

    static = {}
    records = {}
    static_ops = {
        'aten.arange.default', 'aten.arange.start', 'aten.arange.start_step',
        'aten.zeros.default', 'aten.ones.default', 'aten.unsqueeze.default',
        'aten.view.default', 'aten.reshape.default', 'aten.expand.default',
        'aten.ge.Scalar', 'aten.ge.Tensor', 'aten.le.Tensor', 'aten.__and__.Tensor',
        'aten.add.Scalar', 'aten.sub.Scalar', 'aten.add.Tensor', 'aten.sub.Tensor',
    }
    layouts = {'aten.unsqueeze.default', 'aten.view.default',
               'aten.reshape.default', 'aten.expand.default'}

    def bounded(node):
        value = node.meta.get('val')
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or any(type(n) is not int or n < 0 for n in value.shape)
                or not 0 < value.numel() <= max_elements):
            raise ValueError('mask proof needs bounded static tensor metadata')
        return value

    def constant(node):
        if node in static:
            return static[node]
        value = bounded(node)
        target = str(node.target)
        if node.op != 'call_function':
            raise ValueError('external tensor values are not compile-time constants')
        deps = {node}
        if target == 'aten.new_ones.default':
            if (len(node.args) != 2 or not isinstance(node.args[0], torch.fx.Node)
                    or not isinstance(node.args[1], (tuple, list))
                    or any(type(n) is not int or n < 0 for n in node.args[1])
                    or tuple(node.args[1]) != tuple(value.shape)
                    or set(node.kwargs) - {'dtype', 'device', 'layout', 'pin_memory'}
                    or node.kwargs.get('pin_memory') not in (None, False)
                    or torch.device(node.kwargs.get('device', 'cpu')).type != 'cpu'
                    or node.kwargs.get('layout', torch.strided) != torch.strided):
                raise ValueError('unqualified metadata-only ones')
            # new_ones depends on the source metadata, never its tensor values.
            source = bounded(node.args[0])
            if node.kwargs.get('dtype', source.dtype) != value.dtype:
                raise ValueError('ones dtype differs from capture')
            result = torch.ones(tuple(value.shape), dtype=value.dtype)
        else:
            if target not in static_ops:
                raise ValueError('unqualified static mask operation')

            def resolve(arg):
                result, used = constant(arg)
                deps.update(used)
                return result

            args = torch.fx.map_arg(node.args, resolve)
            kwargs = torch.fx.map_arg(node.kwargs, resolve)
            result = node.target(*args, **kwargs)
        if (not isinstance(result, torch.Tensor) or result.shape != value.shape
                or result.dtype != value.dtype):
            raise ValueError('static mask result differs from capture')
        static[node] = result, deps
        return static[node]

    def expression(node):
        value = bounded(node)
        if value.dtype != torch.bool or node.op != 'call_function':
            raise ValueError('padding condition must be boolean')
        target = str(node.target)
        if target in ('aten._to_copy.default','aten.to.dtype'):
            from .pointwise_rules import pointwise_request
            operands,attrs=pointwise_request(node)
            if (attrs.pop('dtype',None)!='bool'
                    or attrs.pop('device',None) not in (None,torch.device('cpu')) or attrs):
                raise ValueError('unqualified numeric-to-bool cast')
            source = operands[0]
            spec = _tensor(source.meta.get('val'), source.name)
            if spec['dtype'] != 'int32' or len(spec['shape']) != 2:
                raise ValueError('padding mask ABI requires dense int32[B,K]')
            labels = torch.arange(prod(spec['shape'])).reshape(spec['shape'])
            return source, labels, {node}, set()
        if target == 'aten.index.Tensor' and len(node.args) == 2 and not node.kwargs:
            source, labels, dynamic, constants = expression(node.args[0])
            indices = node.args[1]
            if not isinstance(indices, (tuple, list)) or len(indices) != labels.ndim:
                raise ValueError('unqualified padding mask indexing')
            resolved = []
            for index in indices:
                if not isinstance(index, torch.fx.Node):
                    raise ValueError('indexing requires proven static integer tensors')
                actual, deps = constant(index)
                if actual.dtype not in (torch.int32, torch.int64):
                    raise ValueError('padding indices must be exact integers')
                resolved.append(actual)
                constants.update(deps)
            labels = labels[tuple(resolved)]
        elif target in layouts and node.args and not node.kwargs:
            source, labels, dynamic, constants = expression(node.args[0])
            if any(isinstance(x, torch.fx.Node) for x in node.args[1:]):
                raise ValueError('layout dimensions must be static')
            labels = node.target(labels, *node.args[1:])
        elif target == 'aten.__and__.Tensor' and len(node.args) == 2 and not node.kwargs:
            for dynamic_arg, static_arg in (node.args, tuple(reversed(node.args))):
                try:
                    source, labels, dynamic, constants = expression(dynamic_arg)
                    other, deps = constant(static_arg)
                    if other.dtype != torch.bool:
                        raise ValueError('AND side must be a static predicate')
                    labels = labels.expand(torch.broadcast_shapes(labels.shape, other.shape))
                    labels = torch.where(other, labels, -1)
                    constants.update(deps)
                    break
                except (ValueError, KeyError, IndexError, TypeError, RuntimeError, EDFExportError):
                    continue
            else:
                raise ValueError('AND does not preserve the padding condition')
        else:
            raise ValueError('unknown dynamic padding condition')
        if tuple(labels.shape) != tuple(value.shape):
            raise ValueError('condition metadata differs from coordinate proof')
        return source, labels, dynamic | {node}, constants

    for root in graph.nodes:
        if (root.op != 'call_function' or str(root.target) != 'aten.where.ScalarOther'
                or len(root.args) != 3 or root.kwargs):
            continue
        try:
            condition, zero, masked = root.args
            if (type(masked) not in (int, float) or not isfinite(masked)
                    or not -3.4028234663852886e38 <= masked < 0):
                continue
            actual_zero, zero_deps = constant(zero)
            if actual_zero.ndim != 0 or actual_zero.item() != 0:
                continue
            source, labels, dynamic, constants = expression(condition)
            spec = _tensor(source.meta['val'], source.name)
            result = _tensor(bounded(root), root.name)
            shape = result['shape']
            b, k = spec['shape']
            if (len(shape) != 4 or shape[0] != b or shape[1] != 1 or shape[3] != k
                    or result['dtype'] not in ('bfloat16', 'float32')
                    or actual_zero.dtype != root.meta['val'].dtype
                    or tuple(labels.shape) != tuple(shape)):
                continue
            expected = torch.arange(b*k).reshape(b, 1, 1, k).expand(shape)
            causal = False
            if not torch.equal(labels, expected):
                lower = torch.arange(shape[2]).reshape(1, 1, -1, 1) >= torch.arange(k)
                if not torch.equal(labels, torch.where(lower, expected, -1)) or shape[2] > 1024:
                    continue
                causal = True
            constants.update(zero_deps)
            core = dynamic | constants | {root}
            if any(set(n.users) - core for n in dynamic):
                continue
            records[root] = {'operands': [source], 'specs': [spec],
                             'output_spec': result, 'core': core,
                             'dynamic': dynamic, 'constants': constants,
                             'attributes': {'queries': shape[2], 'dtype': result['dtype'],
                                            'masked_value': float(masked)}}
            if causal:
                records[root]['attributes']['causal'] = True
        except (ValueError, KeyError, IndexError, TypeError, RuntimeError, EDFExportError):
            continue
    consumed = set().union(*(r['dynamic'] for r in records.values())) if records else set()
    candidates = set().union(*(r['constants'] for r in records.values())) if records else set()
    for node in reversed(list(graph.nodes)):
        if node in candidates and set(node.users) <= consumed | set(records):
            consumed.add(node)
    return records, consumed


def is_causal_keep_mask(value, queries, keys):
    """Prove a bounded, exact upper-left Boolean mask without reading inputs."""
    import torch
    if (value.device.type != 'cpu' or value.dtype != torch.bool
            or tuple(value.shape) not in ((queries, keys), (1, 1, queries, keys))
            or not 0 < queries * keys <= 16384 or max(queries, keys) > 1024):
        return False
    expected = torch.arange(queries)[:, None] >= torch.arange(keys)
    return torch.equal(value.reshape(queries, keys), expected)


def causal_template(queries, keys, bindings):
    """Emit an upper-left causal predicate as a static integer TCL tensor."""
    bindings['Row'] = 1
    lines, rows = [], []
    for i in range(min(queries, keys - 1)):
        bindings[f'Keep{i}'], bindings[f'Hide{i}'] = i + 1, keys - i - 1
        lines += [f'    keep{i}: [Row, Keep{i}]/i32 = full(1)',
                  f'    hide{i}: [Row, Hide{i}]/i32 = full(0)',
                  f'    row{i}: [Row, K]/i32 = concat([keep{i}, hide{i}])']
        rows.append(f'row{i}')
    if queries >= keys:
        bindings['Tail'] = queries - keys + 1
        lines.append('    tail: [Tail, K]/i32 = full(1)')
        rows.append('tail')
    operation = 'reshape(' + rows[0] + ')' if len(rows) == 1 else 'concat([' + ', '.join(rows) + '])'
    return lines + ['    causal: [Q, K]/i32 = ' + operation]


def build_attention_mask(specs, attrs):
    """One integer comparison and floating select; no boolean tensor ABI."""
    from .tcl_layout import _strides
    if (len(specs) != 1 or specs[0]['dtype'] != 'int32'
            or len(specs[0]['shape']) != 2
            or tuple(specs[0]['stride']) != _strides(specs[0]['shape'])
            or any(type(n) is not int or n < 1 for n in specs[0]['shape'])
            or set(attrs) - {'causal'} != {'queries', 'dtype', 'masked_value'}
            or type(attrs.get('causal', False)) is not bool
            or type(attrs['queries']) is not int or attrs['queries'] < 1
            or attrs['dtype'] not in ('bfloat16', 'float32')
            or type(attrs['masked_value']) not in (int, float)
            or not isfinite(attrs['masked_value'])
            or not -3.4028234663852886e38 <= attrs['masked_value'] < 0):
        raise ValueError('padding mask requires dense int32[B,K] and explicit floating output')
    b, k = specs[0]['shape']; q = attrs['queries']
    if b*q*k > 1048576:
        raise ValueError('padding mask exceeds bounded output budget')
    if attrs.get('causal') and q > 1024:
        raise ValueError('causal mask exceeds bounded query template')
    dtype = {'bfloat16': 'bf16', 'float32': 'f32'}[attrs['dtype']]
    masked = repr(float(attrs['masked_value']))
    bindings = {'B': b, 'K': k, 'Q': q, 'H': 1}
    template = []
    if attrs.get('causal'):
        template = causal_template(q, k, bindings)
    source = ('def padding_mask<' + ', '.join(f'{a}={n}' for a, n in bindings.items()) + '>(\n'
            '    p0: [B, K]/i32, ' + ', '.join(f'{a}: Axis' for a in bindings if a not in ('B', 'K')) +
            f'\n) -> [B, H, Q, K]/{dtype}:\n'
            + ''.join(f'    assert {a} == {n}\n' for a, n in bindings.items()) +
            # The public VE select needs a floating mainstream and integer substream.
            '    zero: [B, H, Q, K]/f32 = full(0.0)\n'
            f'    y: [B, H, Q, K]/{dtype} = tk.Elementwise(\n'
            '        %0 = read(zero)\n'
            '        %1 = read(p0)\n'
            f'        %2 = ve.exec(if %1 != i0 {{ %0 }} else {{ f{masked} }})\n'
            f'        write.to([B, H, Q, K]/{dtype})\n    )\n')
    if template:
        source += '\n'.join(template) + '\n'
        source += (f'    result: [B, H, Q, K]/{dtype} = tk.Elementwise(\n'
                   '        %0 = read(y)\n        %1 = read(causal)\n'
                   f'        %2 = ve.exec(if %1 != i0 {{ %0 }} else {{ f{masked} }})\n'
                   f'        write.to([B, H, Q, K]/{dtype})\n    )\n    return result\n')
    else:
        source += '    return y\n'
    return source


def compile_attention_mask(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source
    from .tcl_layout import _strides
    source = build_attention_mask(specs, attrs)
    b, k = specs[0]['shape']; shape = [b, 1, attrs['queries'], k]
    contract = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
                'outputs': [{'name': 'y', 'shape': shape, 'dtype': attrs['dtype'],
                             'stride': list(_strides(shape))}],
                'source_identity': {'kind': 'public-padding-mask', 'operation': 'attention_mask'},
                'tcl_rule': 'integer_padding_mask_v1'}
    return compile_source(source, contract, artifact_root=artifact_root).contract
