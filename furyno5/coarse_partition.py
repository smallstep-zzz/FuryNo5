"""CPU preparation of a few macro partitions; not artifact/NPU acceptance."""


def partition_exported(exported, example_inputs, parts=2, *, cut_after=None, regions=None):
    """Return a dispatch-only FX root, ordered exports and actual CPU part args.

    Partitions balance operation counts unless explicit semantic cut IDs are given.
    Cuts are original operation names, not model-name rules or runtime estimates.
    Tensor state is shared; no weights are deep-copied or numerically rewritten.
    Exceptions retain completed preparation evidence in ``partition_metadata``.
    """
    metadata = dict(requested_parts=parts, phase='validation', operation_count=0,
                    call_order=[], partitions={}, completed_exports=[])

    def reject(message):
        error = ValueError(message)
        error.partition_metadata = metadata
        raise error

    if type(parts) is not int or parts < 2:
        reject('Coarse partitioning requires at least2 macro units')
    if parts > 4 and regions is None and cut_after is None:
        reject('More than4 units requires explicit semantic regions or cuts')
    import copy
    import inspect
    import operator
    from collections import OrderedDict
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
    from torch.fx.passes.split_module import split_module
    from torch.utils import _pytree

    def frozen(value):
        return (isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor)
                and value.device.type == 'cpu' and not value.requires_grad)

    def tensor_metadata(value):
        return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                    storage_offset=value.storage_offset())

    def outputs(value, context):
        tensors = (value,) if isinstance(value, torch.Tensor) else value
        if not isinstance(tensors, tuple) or not tensors or not all(frozen(t) for t in tensors):
            reject(f'{context} must return a Tensor or nonempty flat frozen Tensor tuple')
        return tensors

    try:
        if not isinstance(exported, torch.export.ExportedProgram):
            reject('Coarse partitioning requires an unlowered ExportedProgram')
        if (not isinstance(example_inputs, (tuple, list)) or not example_inputs
                or not all(frozen(value) for value in example_inputs)):
            reject('Coarse partitioning requires flat frozen CPU Tensor inputs')
        actual_spec = _pytree.tree_flatten((tuple(example_inputs), {}))[1]
        if actual_spec != exported.call_spec.in_spec:
            reject('Nested, keyword or non-Tensor user inputs are unsupported')
        user_specs = [s for s in exported.graph_signature.input_specs if s.kind == InputKind.USER_INPUT]
        if len(user_specs) != len(example_inputs) or any(not isinstance(s.arg, TensorArgument) for s in user_specs):
            reject('User input bindings must be a flat Tensor tuple')
        if any(s.kind != OutputKind.USER_OUTPUT for s in exported.graph_signature.output_specs):
            reject('State/input mutation or non-user output specifications are unsupported')
        options = {'check_guards': False} if 'check_guards' in inspect.signature(exported.module).parameters else {}
        source = exported.module(**options)
        for name, value in list(source.named_parameters()) + list(source.named_buffers()):
            if not frozen(value):
                reject(f'Tensor state {name} must be frozen on CPU')
        for node in source.graph.nodes:
            if node.op == 'get_attr':
                value = source
                for atom in str(node.target).split('.'):
                    value = getattr(value, atom)
                if isinstance(value, torch.Tensor) and not frozen(value):
                    reject(f'Tensor constant {node.target} must be frozen on CPU')
            elif node.op == 'call_function':
                schema = getattr(node.target, '_schema', None)
                if getattr(schema, 'is_mutable', False):
                    reject(f'Mutable operation {node.name}: {node.target}')
                if schema is None and node.target is not operator.getitem:
                    reject(f'Unknown non-ATen operation {node.name}: {node.target}')
                rng_tag = getattr(getattr(torch, 'Tag', None), 'nondeterministic_seeded', None)
                eval_dropout = (node.target is torch.ops.aten.dropout.default
                                and ((len(node.args) == 3 and node.args[2] is False and not node.kwargs)
                                     or len(node.args) == 2 and node.kwargs == {'train': False}))
                probability = node.args[4] if len(node.args) >= 5 else node.kwargs.get('dropout_p', 0.0)
                deterministic_attention = (node.target is torch.ops.aten.scaled_dot_product_attention.default
                                           and type(probability) in (int, float) and probability == 0)
                if (rng_tag is not None and rng_tag in getattr(node.target, 'tags', ())
                        and not (eval_dropout or deterministic_attention)):
                    reject(f'RNG state operation {node.name} is unsupported')
            elif node.op == 'call_method':
                method = str(node.target)
                if (method.endswith('_') and not method.endswith('__')
                        or method in ('__setitem__', 'backward', 'retain_grad', 'register_hook',
                                      'register_post_accumulate_grad_hook')):
                    reject(f'Mutable/stateful method {node.name}: {method}')
            elif node.op not in ('placeholder', 'output'):
                reject(f'Expected unlowered ATen graph, found {node.op}: {node.target}')
        operations = [n for n in source.graph.nodes if n.op in ('call_function', 'call_method')]
        metadata['operation_count'] = len(operations)
        if len(operations) < parts:
            reject('Fewer graph operations than requested macro partitions')
        cuts = None
        region_for = None
        if regions is not None:
            names = {node.name for node in operations}
            if (cut_after is not None or not isinstance(regions, (list, tuple)) or len(regions) != parts
                    or any(not isinstance(group, (list, tuple)) or not group for group in regions)):
                reject('Semantic regions require one nonempty operation list per part, without cuts')
            flattened = [name for group in regions for name in group]
            if (any(not isinstance(name, str) for name in flattened) or len(flattened) != len(names)
                    or len(set(flattened)) != len(flattened) or set(flattened) != names):
                reject('Semantic regions must cover every original operation exactly once')
            region_for = {name:index for index, group in enumerate(regions) for name in group}
            metadata['region_operations'] = [list(group) for group in regions]
        if cut_after is not None:
            positions = {node.name: index for index, node in enumerate(operations)}
            if (not isinstance(cut_after, (tuple, list)) or len(cut_after) != parts-1
                    or any(not isinstance(name, str) or name not in positions for name in cut_after)):
                reject('Semantic cuts require parts-1 existing operation names')
            cuts = [positions[name] for name in cut_after]
            if cuts != sorted(set(cuts)) or cuts[-1] == len(operations)-1:
                reject('Semantic cuts must be ordered and leave nonempty partitions')
            metadata['cut_after'] = list(cut_after)

        # split_module annotates nodes. Copy only graph structure, sharing state.
        graph, remap = torch.fx.Graph(), {}
        for node in source.graph.nodes:
            remap[node] = graph.node_copy(node, lambda argument: remap[argument])
        working = torch.fx.GraphModule(source, graph)
        copied_operations = [n for n in graph.nodes if n.op in ('call_function', 'call_method')]
        from bisect import bisect_left
        assignment = {node: (region_for[node.name] if region_for is not None else
                            index*parts//len(copied_operations) if cuts is None else bisect_left(cuts,index))
                      for index, node in enumerate(copied_operations)}
        split_options = {}
        parameters = inspect.signature(split_module).parameters
        for option in ('keep_original_order', 'keep_original_node_name'):
            if option in parameters:
                # A late region can contain an independent early mask/cast.
                # Its call still needs all live inputs from earlier regions.
                split_options[option] = not (option == 'keep_original_order' and regions is not None)
        metadata.update(phase='split', split_options=split_options,
                        operation_counts=[sum(part == i for part in assignment.values()) for i in range(parts)])
        root = split_module(working, working, lambda node: assignment[node], **split_options)
        root.graph._codegen = copy.copy(source.graph._codegen)
        for name in ('_in_spec', '_out_spec'):
            if hasattr(source, name):
                setattr(root, name, getattr(source, name))
        root.recompile()
        for node in root.graph.nodes:
            if node.op in ('placeholder', 'get_attr', 'call_module', 'output'):
                continue
            if node.op == 'call_function' and node.target is operator.getitem:
                continue
            reject(f'Uncompiled root math {node.name}: {node.op}/{node.target}')
        if sum(n.op == 'call_module' for n in root.graph.nodes) != parts:
            reject('Split root did not produce the requested number of macro calls')
        captured = OrderedDict()

        class Capture(torch.fx.Interpreter):
            def call_module(self, target, args, kwargs):
                if target in captured or kwargs or not all(frozen(value) for value in args):
                    reject(f'Partition {target} needs one invocation with flat frozen Tensor args')
                metadata['call_order'].append(target)
                child_graph = getattr(root.get_submodule(target), 'graph', None)
                metadata['partitions'][target] = dict(inputs=[tensor_metadata(value) for value in args],
                    original_nodes=[node.name for node in child_graph.nodes
                                    if node.op in ('call_function','call_method')] if child_graph is not None else [])
                captured[target] = tuple(args)
                value = super().call_module(target, args, kwargs)
                tensors = outputs(value, f'Partition {target}')
                metadata['partitions'][target]['outputs'] = [tensor_metadata(value) for value in tensors]
                return value

            def call_function(self, target, args, kwargs):
                if (target is not operator.getitem or kwargs or len(args) != 2
                        or not isinstance(args[0], (tuple, list)) or type(args[1]) is not int):
                    reject('Root getitem must be tuple/list extraction, never Tensor indexing')
                return super().call_function(target, args, kwargs)

        metadata['phase'] = 'capture'
        with torch.no_grad():
            expected = source(*tuple(example_inputs))
            flat = Capture(root).run(*tuple(example_inputs))
            actual = _pytree.tree_unflatten(_pytree.tree_flatten(flat)[0], exported.call_spec.out_spec)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
            for lhs, rhs in zip(_pytree.tree_flatten(actual)[0], _pytree.tree_flatten(expected)[0], strict=True):
                if not frozen(lhs) or not frozen(rhs):
                    reject('Root outputs must contain frozen CPU Tensors only')
                if not torch.equal(lhs.contiguous().reshape(-1).view(torch.uint8),
                                   rhs.contiguous().reshape(-1).view(torch.uint8)):
                    reject('CPU partition root differs bitwise from the original program')
            if len(captured) != parts:
                reject('Not every macro partition was captured exactly once')
            retained = [name for part in metadata['partitions'].values() for name in part['original_nodes']]
            if len(retained) != len(set(retained)) or set(retained) != {node.name for node in operations}:
                reject('Partition source operation identities were not retained exactly')
            exports = OrderedDict()
            metadata['phase'] = 'export'
            for name, arguments in captured.items():
                exports[name] = torch.export.export(root.get_submodule(name), arguments, strict=False)
                metadata['completed_exports'].append(name)
        metadata.update(phase='prepared', cpu_bitwise='passed', npu_execution='not_run',
                        scope='CPU macro-partition preparation; not public artifact acceptance')
        root.meta['coarse_partition'] = metadata
        return root, exports, captured
    except Exception as error:
        if not hasattr(error, 'partition_metadata'):
            error.partition_metadata = metadata
        raise
