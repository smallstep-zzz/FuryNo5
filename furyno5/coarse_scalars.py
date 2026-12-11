"""Candidate metadata-only scalar layout normalization for coarse SDK graphs."""


def normalize_singleton_pointwise_scalars(exported):
    """View rank-positive FP32 singleton mul operands as 0-D tensors.

    This changes only internal layout representation, never scalar values or
    external bindings. SDK admission still requires separate hardware evidence.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    def eligible(value):
        return (isinstance(value, FakeTensor) and value.dtype == torch.float32
                and value.layout == torch.strided and value.device.type == 'cpu'
                and not value.requires_grad and not value.is_conj() and not value.is_neg()
                and all(type(size) is int and size > 0 for size in value.shape)
                and all(type(stride) is int and stride >= 0 for stride in value.stride()))

    graph, changed = exported.graph, 0
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target != torch.ops.aten.mul.Tensor
                or len(node.args) != 2 or node.kwargs
                or not all(isinstance(arg, torch.fx.Node) for arg in node.args)):
            continue
        operands = [arg.meta.get('val') for arg in node.args]
        original = node.meta.get('val')
        if not all(eligible(value) for value in (*operands, original)):
            continue
        scalar_indices = [i for i, value in enumerate(operands) if value.ndim > 0 and value.numel() == 1]
        if len(scalar_indices) != 1:
            continue
        index = scalar_indices[0]
        scalar, other = operands[index], operands[1-index]
        if (other.numel() <= 1 or tuple(other.shape) != tuple(original.shape)
                or any(value.fake_mode is not scalar.fake_mode for value in (*operands, original))):
            continue
        try:
            with scalar.fake_mode:
                viewed = torch.ops.aten.view.default(scalar, [])
                candidate_operands = list(operands)
                candidate_operands[index] = viewed
                candidate = torch.ops.aten.mul.Tensor(*candidate_operands)
        except (RuntimeError, TypeError, ValueError):
            continue
        if (tuple(candidate.shape) != tuple(original.shape) or candidate.dtype != original.dtype
                or tuple(candidate.stride()) != tuple(original.stride())):
            continue
        with graph.inserting_before(node):
            view = graph.call_function(torch.ops.aten.view.default, (node.args[index], []))
            view.meta['val'] = viewed
        arguments = list(node.args)
        arguments[index] = view
        node.args = tuple(arguments)
        changed += 1
    if changed:
        graph.lint()
        exported.graph_module.recompile()
        exported.validate()
    return changed


def build_coarse_scalar_pointwise(operation, specs, *, scalar_first=False):
    """Reuse public pointwise TCL; specs are ordered [tensor, scalar]."""
    from math import prod
    from .pointwise_rules import build_pointwise
    from .tcl_layout import _dense

    if operation not in ('mul', 'div') or type(scalar_first) is not bool or len(specs) != 2:
        raise ValueError('Coarse scalar mul requires tensor/scalar specs and an operand order')
    for spec in specs:
        shape, stride = spec.get('shape'), spec.get('stride')
        if (spec.get('dtype') != 'float32' or spec.get('requires_grad', False) is not False
                or not isinstance(shape, (list, tuple)) or not isinstance(stride, (list, tuple))
                or len(shape) != len(stride) or any(type(n) is not int or n < 1 for n in shape)
                or any(type(s) is not int or s < 0 for s in stride) or not _dense(shape, stride)):
            raise ValueError('Coarse scalar mul requires frozen contiguous static FP32 operands')
    shape, scalar_shape = specs[0]['shape'], specs[1]['shape']
    elements = prod(shape)
    if not 1 <= len(shape) <= 4 or elements <= 1 or prod(scalar_shape) != 1 or len(scalar_shape) > len(shape):
        raise ValueError('Coarse scalar mul requires rank1..4 non-scalar input and no rank expansion')
    scalar_spec = dict(shape=[1], stride=[1], dtype='float32')
    ordered = [scalar_spec, specs[0]] if scalar_first else [specs[0], scalar_spec]
    return build_pointwise(operation, ordered).dsl


def build_coarse_scalar_mul(specs, *, scalar_first=False):
    return build_coarse_scalar_pointwise('mul', specs, scalar_first=scalar_first)


def lower_coarse_scalar_pointwise(exported, inputs, decompositions, *, operations=('mul', 'div')):
    """Embed FP32 scalar operations, retaining division and operand order exactly."""
    from hashlib import sha256
    import operator
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from .tcl_layout import _dense

    def eligible(value):
        return (isinstance(value, FakeTensor) and value.dtype == torch.float32
                and value.layout == torch.strided and value.device.type == 'cpu'
                and not value.requires_grad and not value.is_conj() and not value.is_neg()
                and all(type(n) is int and n > 0 for n in value.shape)
                and len(value.shape) == len(value.stride())
                and all(type(s) is int and s >= 0 for s in value.stride())
                and _dense(value.shape, value.stride()))

    if not operations or any(op not in ('mul', 'div') for op in operations):
        raise ValueError('Coarse scalar operations must be mul/div')
    targets = {getattr(torch.ops.aten, op).Tensor: op for op in operations}
    module, candidates = exported.module(), []
    for node in list(module.graph.nodes):
        if (node.op != 'call_function' or node.target not in targets
                or len(node.args) != 2 or node.kwargs
                or not all(isinstance(arg, torch.fx.Node) for arg in node.args)):
            continue
        values = [arg.meta.get('val') for arg in node.args]
        output = node.meta.get('val')
        if not all(eligible(value) for value in (*values, output)):
            continue
        scalar_indices = [index for index, value in enumerate(values) if value.numel() == 1]
        if len(scalar_indices) != 1:
            continue
        index = scalar_indices[0]
        scalar, other = values[index], values[1-index]
        if (tuple(other.shape) != tuple(output.shape)
                or any(value.fake_mode is not scalar.fake_mode for value in (*values, output))):
            continue
        specs = [dict(shape=list(value.shape), stride=list(value.stride()), dtype='float32')
                 for value in (other, scalar)]
        try:
            operation = targets[node.target]
            source = build_coarse_scalar_pointwise(operation, specs, scalar_first=index == 0)
            with scalar.fake_mode:
                viewed = torch.ops.aten.view.default(scalar, [1])
                scalar0 = torch.ops.aten.view.default(viewed, [])
                candidate = (node.target(scalar0, other) if index == 0
                             else node.target(other, scalar0))
        except (RuntimeError, TypeError, ValueError):
            continue
        if (tuple(candidate.shape) != tuple(output.shape) or candidate.dtype != output.dtype
                or tuple(candidate.stride()) != tuple(output.stride())):
            continue
        candidates.append((node, index, viewed, source, operation))
    if not candidates:
        return exported, []
    import furiosa.torch as sdk

    changes = []
    for node, index, viewed, source, operation in candidates:
        name = f'_fury_scale_{len(changes)}'
        if hasattr(module, name):
            raise ValueError('Coarse scalar TCL module name conflict')
        module.add_module(name, sdk.TclModule(source))
        with module.graph.inserting_before(node):
            scalar_arg = node.args[index]
            view = module.graph.call_function(torch.ops.aten.view.default, (scalar_arg, [1]))
            view.meta = {key: value for key, value in scalar_arg.meta.items() if key not in ('val', 'tensor_meta')}
            view.meta['val'] = viewed
            arguments = (view, node.args[1-index]) if index == 0 else (node.args[1-index], view)
            packed = module.graph.call_module(name, arguments)
            result = module.graph.call_function(operator.getitem, (packed, 0))
            result.meta = dict(node.meta)
        changes.append(dict(node=node.name, module=name, operation=operation, scalar_first=index == 0,
                            original_scalar_shape=list(scalar_arg.meta['val'].shape),
                            output_shape=list(node.meta['val'].shape),
                            tcl_sha256=sha256(source.encode()).hexdigest()))
        node.replace_all_uses_with(result)
        module.graph.erase_node(node)
    module.graph.lint()
    module.recompile()
    graph = torch.export.export(module, tuple(inputs), strict=False).run_decompositions(decompositions)
    return graph, changes


def lower_coarse_scalar_muls(exported, inputs, decompositions):
    """Compatibility entry point: existing mul-only behavior and generated TCL."""
    return lower_coarse_scalar_pointwise(exported, inputs, decompositions, operations=('mul',))
