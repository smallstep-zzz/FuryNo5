"""Opt-in frozen BF16 pointwise normalization; no runtime route selection."""


def normalize_frozen_bf16_pointwise(source):
    """Return a graph copy sharing state, and a rewrite/skip summary.

    Each accepted add/mul has two explicit FP32 casts and an immediate BF16
    write. Tensor metadata (``meta['val']``) is required. Layouts that cannot
    be proven identical are left unchanged. NaN payloads are not guaranteed.
    """
    import copy
    import operator
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.export.graph_signature import OutputKind
    from torch.fx import Graph, GraphModule, Node
    from torch.fx.passes.shape_prop import _extract_tensor_metadata

    if isinstance(source, torch.export.ExportedProgram):
        if any(s.kind != OutputKind.USER_OUTPUT for s in source.graph_signature.output_specs):
            raise ValueError('Mutable exported graphs are unsupported')
        source = source.module()
    if not isinstance(source, GraphModule):
        raise TypeError('Expected an FX GraphModule or ExportedProgram')
    for value in list(source.parameters()) + list(source.buffers()):
        if value.requires_grad:
            raise ValueError('Frozen state required')
    for node in source.graph.nodes:
        value = node.meta.get('val')
        if ((isinstance(value, torch.Tensor) and value.requires_grad)
                or getattr(node.meta.get('tensor_meta'), 'requires_grad', False)):
            raise ValueError('Grad graphs are unsupported')
        if node.op == 'placeholder' and not isinstance(value, torch.Tensor):
            raise ValueError('Frozen tensor input metadata required')
        if node.op == 'get_attr':
            value = source
            for atom in str(node.target).split('.'):
                value = getattr(value, atom)
            if isinstance(value, torch.Tensor) and value.requires_grad:
                raise ValueError('Frozen constants required')
        elif node.op == 'call_function':
            schema = getattr(node.target, '_schema', None)
            if schema is None and node.target is not operator.getitem:
                raise ValueError('Only pure ATen graphs are supported')
            if (getattr(schema, 'is_mutable', False)
                    or any('nondeterministic' in str(tag) for tag in getattr(node.target, 'tags', ()))):
                raise ValueError('Mutable or stateful graphs are unsupported')
        elif node.op not in ('placeholder', 'output'):
            raise ValueError('Only pure ATen graphs are supported')

    graph, remap = Graph(), {}
    for node in source.graph.nodes:
        remap[node] = graph.node_copy(node, lambda arg: remap[arg])
        remap[node].meta = dict(node.meta)
    graph._codegen = copy.copy(source.graph._codegen)
    result = GraphModule(source, graph)
    for name in ('_in_spec', '_out_spec'):
        if hasattr(source, name):
            setattr(result, name, getattr(source, name))
    summary = {'rewritten': [], 'skipped': [], 'nan_payloads': 'not guaranteed'}
    aten = torch.ops.aten
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in (aten.add.Tensor, aten.mul.Tensor):
            continue
        args = node.args
        reason = None
        if (len(args) != 2 or not all(isinstance(a, Node) for a in args)
                or set(node.kwargs) - {'alpha'}
                or node.kwargs.get('alpha', 1) != 1
                or (node.target == aten.mul.Tensor and node.kwargs)):
            reason = 'non-tensor operands or unsupported options'
        values = [a.meta.get('val') for a in args] if reason is None else []
        expected = node.meta.get('val')
        if reason is None and not all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16
                                      and v.layout == torch.strided for v in values + [expected]):
            reason = 'requires BF16 tensor operand/output metadata'
        if reason is None:
            # Probe only metadata: no real input/state execution or weight copies.
            try:
                with FakeTensorMode(allow_non_fake_inputs=True) as mode:
                    inputs = [mode.from_tensor(v) for v in values]
                    promoted = [aten._to_copy.default(v, dtype=torch.float32) for v in inputs]
                    computed = node.target(*promoted, **node.kwargs)
                    written = aten._to_copy.default(computed, dtype=torch.bfloat16)
                if (tuple(written.shape) != tuple(expected.shape)
                        or tuple(written.stride()) != tuple(expected.stride())
                        or written.storage_offset() != expected.storage_offset()):
                    reason = 'output layout differs'
            except Exception as error:
                reason = 'layout not proven: ' + type(error).__name__
        if reason is not None:
            summary['skipped'].append({'node': node.name, 'reason': reason})
            continue
        with graph.inserting_before(node):
            operands = []
            for old, value in zip(args, promoted):
                cast = graph.call_function(aten._to_copy.default, (old,), {'dtype': torch.float32})
                cast.meta = dict(old.meta, val=value, tensor_meta=_extract_tensor_metadata(value))
                operands.append(cast)
            compute = graph.call_function(node.target, tuple(operands), dict(node.kwargs))
            compute.meta = dict(node.meta, val=computed, tensor_meta=_extract_tensor_metadata(computed))
            write = graph.call_function(aten._to_copy.default, (compute,), {'dtype': torch.bfloat16})
            write.meta = dict(node.meta)
        node.replace_all_uses_with(write)
        summary['rewritten'].append({'node': node.name, 'operator': str(node.target)})
        graph.erase_node(node)
    graph.lint()
    result.recompile()
    return result, summary
