"""Recognize normalized entropy and top-two score features by their ATen graph."""
from operator import getitem

from .edf_export import _tensor


def collect_confidence_features(graph):
    """Find closed feature tails whose probabilities come from last-axis softmax."""
    import torch
    from torch.fx import Node

    def take(node, targets, count=None, *, kwargs=None):
        if isinstance(targets, str):
            targets = (targets,)
        if (not isinstance(node, Node) or node.op != 'call_function'
                or str(node.target) not in targets or (count is not None and len(node.args) != count)
                or dict(node.kwargs) != (kwargs or {})):
            raise ValueError('different confidence operator or options')
        visited.add(node)
        return node.args

    def exact(a, b):
        if type(a) is not type(b) or a != b:
            raise ValueError('different confidence argument')

    def last_axis_sum(node):
        source, axes = take(node, 'aten.sum.dim_IntList', 2)
        if tuple(axes) not in ((-1,), (1,)):
            raise ValueError('expected last-axis sum')
        return source

    def cast(node, dtype):
        if isinstance(node, Node) and str(node.target) == 'aten._to_copy.default':
            source, = take(node, 'aten._to_copy.default', 1, kwargs={'dtype': dtype})
        else:
            source, declared = take(node, 'aten.to.dtype', 2)
            if declared != dtype:
                raise ValueError('different confidence cast')
        return source

    records, consumed = {}, set()
    for root in graph.nodes:
        if str(root.target) != 'aten.stack.default':
            continue
        visited = set()
        try:
            features, axis = take(root, 'aten.stack.default', 2)
            if axis not in (-1, 1) or len(features) != 4:
                continue
            first, difference, entropy, fraction = features
            count, divisor = take(fraction, ('aten.div.Tensor', 'aten.div.Scalar'), 2)
            if type(divisor) not in (float, int) or divisor != 255:
                continue
            clamped = cast(count, torch.float32)
            if str(clamped.target) == 'aten.clamp.default' and not clamped.kwargs:
                summed, bound = take(clamped, 'aten.clamp.default', 2)
            elif str(clamped.target) == 'aten.clamp.default':
                summed, = take(clamped, 'aten.clamp.default', 1, kwargs={'min': 2})
                bound = 2
            else:
                summed, bound = take(clamped, 'aten.clamp_min.default', 2)
            exact(bound, 2)
            keep = cast(last_axis_sum(summed), torch.bool)

            negative, log_count = take(entropy, 'aten.div.Tensor', 2)
            exact(take(log_count, 'aten.log.default', 1)[0], count)
            product = last_axis_sum(take(negative, 'aten.neg.default', 1)[0])
            p, log_p = take(product, 'aten.mul.Tensor', 2)
            positive, lower = take(take(log_p, 'aten.log.default', 1)[0],
                                   'aten.clamp_min.default', 2)
            exact(positive, p)
            exact(lower, 1e-9)
            if (not isinstance(p, Node) or str(p.target) not in ('aten.softmax.int', 'aten._softmax.default')
                    or len(p.args) < 2 or p.args[1] not in (-1, 1)):
                continue

            p_spec, keep_spec, output = (_tensor(n.meta.get('val'), n.name) for n in (p, keep, root))
            batch, choices = p_spec['shape']
            if (p_spec['dtype'] != 'float32' or keep_spec['dtype'] != 'int32'
                    or p_spec['shape'] != keep_spec['shape'] or output['shape'] != [batch, 4]
                    or output['dtype'] != 'float32'):
                continue

            def select(node, index):
                if isinstance(node, Node) and str(node.target) == 'aten.clone.default':
                    node, = take(node, 'aten.clone.default', 1,
                                 kwargs={'memory_format': torch.contiguous_format})
                values, dim, position = take(node, 'aten.select.int', 3)
                if dim not in (-1, 1) or type(position) is not int or position != index:
                    raise ValueError('different score selection')
                return values

            left, second = take(difference, 'aten.sub.Tensor', 2)
            values = select(first, 0)
            exact(select(left, 0), values)
            exact(select(second, 1), values)
            if choices == 1:
                items, dim = take(values, 'aten.cat.default', 2)
                if len(items) != 2 or dim not in (-1, 1):
                    continue
                values, zeros = items
                if dict(zeros.kwargs) not in ({}, {'pin_memory': False}):
                    continue
                exact(take(zeros, 'aten.zeros_like.default', 1, kwargs=dict(zeros.kwargs))[0], values)
            top, output_index = take(values, '<built-in function getitem>', 2)
            if values.target is not getitem or output_index != 0:
                continue
            options = list(take(top, 'aten.topk.default'))
            if (not 2 <= len(options) <= 5 or options[0] is not p
                    or type(options[1]) is not int or options[1] != min(2, choices)):
                continue
            defaults = [-1, True, True]
            dim, largest, sorted_values = options[2:] + defaults[len(options)-2:]
            if dim not in (-1, 1) or largest is not True or sorted_values is not True:
                continue
            # Export represents the unused indices projection even when values alone are live.
            for node in top.users:
                if node.target is getitem and node.args == (top, 1) and not node.users:
                    visited.add(node)
            escaped = {node for node in visited - {root} if set(node.users) - visited}
            if escaped - {summed.args[0]}:
                continue
            from .confidence_features import build_confidence_features
            specs = [{k: s[k] for k in ('shape', 'stride', 'dtype')} for s in (p_spec, keep_spec)]
            build_confidence_features(specs)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            continue
        records[root] = (p, keep), specs, output
        consumed.update(visited - escaped - {root})
    return records, consumed
