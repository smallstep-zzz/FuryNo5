"""Lower frozen FP32 GroupNorm via the existing reduction and pointwise rules."""
from math import prod
from operator import getitem

from .concat_rules import join_tiles
from .tcl_layout import _strides

_MAX_VALUE_BYTES = 128 << 20
_MAX_SLABS = 256


def lower_group_norm(exported, *, native_only=False):
    """Keep each complete group reduction, splitting only batch/group rows.

    Centered two-pass moments approximate PyTorch's native moments. Preserve
    the FP32 dtype and channel affine order, and qualify the result numerically
    before publishing a package.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx import Node
    from torch.fx.node import map_arg

    aten = torch.ops.aten
    graph = exported.graph
    changes = []

    def dense(value):
        if isinstance(value, Node):
            value = value.meta.get('val')
        if (not isinstance(value, FakeTensor) or value.device.type != 'cpu'
                or value.layout != torch.strided or value.dtype != torch.float32
                or value.requires_grad or any(type(n) is not int or n <= 0 for n in value.shape)
                or tuple(value.stride()) != _strides(value.shape) or value.storage_offset() != 0):
            raise ValueError('GroupNorm lowering requires canonical dense FP32 metadata')
        return value

    def request(node):
        native = node.target == aten.native_group_norm.default
        keys = (('input', 'weight', 'bias', 'N', 'C', 'HxW', 'group', 'eps') if native else
                ('input', 'num_groups', 'weight', 'bias', 'eps', 'cudnn_enabled'))
        if len(node.args) > len(keys) or set(node.kwargs) - set(keys):
            raise ValueError('unqualified GroupNorm arguments')
        options = dict(zip(keys, node.args))
        if options.keys() & node.kwargs.keys():
            raise ValueError('duplicate GroupNorm arguments')
        options.update(node.kwargs)
        required = keys if native else keys[:2]
        if any(key not in options for key in required):
            raise ValueError('missing GroupNorm arguments')
        source, weight, bias = (options.get(key) for key in ('input', 'weight', 'bias'))
        if not isinstance(source, Node) or any(v is not None and not isinstance(v, Node) for v in (weight, bias)):
            raise ValueError('GroupNorm operands must be graph-bound')
        shape = tuple(dense(source).shape)
        if not 2 <= len(shape) <= 5 or prod(shape) * 4 > _MAX_VALUE_BYTES:
            raise ValueError('GroupNorm tensor exceeds the static transport bound')
        n, channels = shape[:2]
        spatial = prod(shape[2:])
        groups = options['group' if native else 'num_groups']
        eps = options.get('eps', 1e-5)
        if (type(groups) is not int or groups <= 0 or channels % groups
                or type(eps) not in (int, float) or not 2 ** -126 <= eps <= 3.4028234663852886e38
                or type(options.get('cudnn_enabled', True)) is not bool):
            raise ValueError('unqualified GroupNorm geometry or epsilon')
        if any(tuple(dense(v).shape) != (channels,) for v in (weight, bias) if v is not None):
            raise ValueError('GroupNorm affine operands must carry one value per channel')
        aliases = {node: 0}
        if native:
            expected = (n, channels, spatial)
            actual = tuple(options[key] for key in ('N', 'C', 'HxW'))
            if any(type(v) is not int for v in actual) or actual != expected:
                raise ValueError('native GroupNorm dimensions disagree with the input')
            outputs = node.meta.get('val')
            if (not isinstance(outputs, (tuple, list))
                    or tuple(tuple(dense(v).shape) for v in outputs) != (shape, (n, groups), (n, groups))):
                raise ValueError('native GroupNorm result contract differs')
            aliases = {}
            for user in node.users:
                if (user.target != getitem or len(user.args) != 2 or user.args[0] is not node
                        or user.kwargs or type(user.args[1]) is not int or not -3 <= user.args[1] < 3):
                    raise ValueError('native GroupNorm needs explicit static result indices')
                aliases[user] = user.args[1] % 3
            if not aliases:
                raise ValueError('native GroupNorm has no live results')
        elif tuple(dense(node).shape) != shape:
            raise ValueError('GroupNorm output contract differs')
        return source, weight, bias, shape, groups, eps, aliases

    targets = (aten.native_group_norm.default,) if native_only else (aten.group_norm.default, aten.native_group_norm.default)
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in targets:
            continue
        try:
            source, weight, bias, shape, groups, eps, aliases = request(node)
        except ValueError:
            continue
        n, channels = shape[:2]
        spatial = prod(shape[2:])
        per_group = channels // groups
        width = per_group * spatial
        # Pointwise centering needs the source, output and one mean per row.
        # Affine coefficients remain bounded by one additional channel vector.
        slab_groups = min(groups, _MAX_VALUE_BYTES // (4 * (2 * width + per_group + 1)))
        if not slab_groups or n * ((groups + slab_groups - 1) // slab_groups) > _MAX_SLABS:
            continue
        wanted = set(aliases.values())
        inserted = []

        def emit(target, *args):
            value = target(*map_arg(args, lambda arg: arg.meta['val']))
            fresh = graph.call_function(target, args)
            fresh.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            fresh.meta['val'] = value
            inserted.append(fresh)
            return fresh

        def slice_rows(value, start, stop):
            return (value if start == 0 and stop == value.meta['val'].shape[0]
                    else emit(aten.slice.Tensor, value, 0, start, stop))

        pieces = {index: [] for index in wanted}
        try:
            with graph.inserting_before(node):
                rows = emit(aten.view.default, source, [n * groups, width])
                for batch in range(n):
                    for start in range(0, groups, slab_groups):
                        stop = min(start + slab_groups, groups)
                        count = stop - start
                        x = slice_rows(rows, batch * groups + start, batch * groups + stop)
                        mean = emit(aten.mean.dim, x, [1], True)
                        if 1 in wanted:
                            pieces[1].append(mean)
                        if not wanted & {0, 2}:
                            continue
                        centered = emit(aten.sub.Tensor, x, mean)
                        square = emit(aten.pow.Tensor_Scalar, centered, 2)
                        variance = emit(aten.mean.dim, square, [1], True)
                        rstd = emit(aten.rsqrt.default, emit(aten.add.Scalar, variance, eps))
                        if 2 in wanted:
                            pieces[2].append(rstd)
                        if 0 not in wanted:
                            continue
                        if weight is None and bias is None:
                            y = emit(aten.mul.Tensor, centered, rstd)
                        else:
                            y = emit(aten.view.default, x, [count, per_group, spatial])
                            mean = emit(aten.view.default, mean, [count, 1, 1])
                            scale = emit(aten.view.default, rstd, [count, 1, 1])
                            if weight is not None:
                                gamma = slice_rows(weight, start * per_group, stop * per_group)
                                gamma = emit(aten.view.default, gamma, [count, per_group, 1])
                                scale = emit(aten.mul.Tensor, scale, gamma)
                            shift = emit(aten.mul.Tensor, emit(aten.neg.default, scale), mean)
                            if bias is not None:
                                beta = slice_rows(bias, start * per_group, stop * per_group)
                                beta = emit(aten.view.default, beta, [count, per_group, 1])
                                shift = emit(aten.add.Tensor, shift, beta)
                            y = emit(aten.add.Tensor, emit(aten.mul.Tensor, y, scale), shift)
                            y = emit(aten.view.default, y, [count, width])
                        pieces[0].append(y)
                output_shapes = {0: shape, 1: (n, groups), 2: (n, groups)}
                results = {}
                for index, parts in pieces.items():
                    joined = join_tiles(parts, lambda chunk: emit(aten.cat.default, chunk, 0))
                    value = emit(aten.view.default, joined, list(output_shapes[index]))
                    dense(value)
                    results[index] = value
        except (RuntimeError, TypeError, ValueError):
            for fresh in reversed(inserted):
                graph.erase_node(fresh)
            continue

        if node in aliases:
            value = results[0]
            node.target, node.args, node.kwargs = value.target, value.args, value.kwargs
            graph.erase_node(value)
        else:
            for alias, index in aliases.items():
                alias.target = aten.alias.default
                alias.args = (results[index],)
                alias.kwargs = {}
            graph.erase_node(node)
        changes.append({'node': node.name, 'shape': list(shape), 'groups': groups,
                        'groups_per_slab': slab_groups, 'result_indices': sorted(wanted)})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
