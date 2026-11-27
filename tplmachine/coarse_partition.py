"""CPU preparation of a few macro partitions; not artifact/NPU acceptance."""


def dispatch_contract(root):
    """Serialize only tensor-free dispatch after static state binding."""
    import operator
    from torch.fx import Node

    def encode(value):
        if isinstance(value, Node):
            return {'ref': value.name}
        if isinstance(value, (tuple, list)):
            return {type(value).__name__: [encode(v) for v in value]}
        raise ValueError('Dispatch arguments must be tensor references or containers')

    rows, inputs = [], 0
    for node in root.graph.nodes:
        row = dict(name=node.name, op=node.op)
        if node.op == 'placeholder':
            row['index'] = inputs
            inputs += 1
        elif node.op == 'call_module' and not node.kwargs:
            row.update(target=str(node.target), args=encode(node.args))
        elif (node.op == 'call_function' and node.target is operator.getitem
              and len(node.args) == 2 and type(node.args[1]) is int and not node.kwargs):
            row.update(op='getitem', container=encode(node.args[0]), index=node.args[1])
        elif node.op == 'output':
            row['value'] = encode(node.args[0])
        else:
            raise ValueError('Unbound state or tensor computation in dispatch: ' + node.name)
        rows.append(row)
    return dict(schema='coarse-dispatch.v1', input_count=inputs, instructions=rows)


def execute_dispatch(contract, inputs, modules):
    """Execute a host-owned dispatch contract, never tensor math on the host."""
    if contract.get('schema') != 'coarse-dispatch.v1' or len(inputs) != contract['input_count']:
        raise ValueError('Dispatch input contract differs')
    values = {}

    def decode(value):
        if not isinstance(value, dict) or len(value) != 1:
            raise ValueError('Invalid dispatch reference')
        if 'ref' in value:
            return values[value['ref']]
        if 'tuple' in value:
            return tuple(decode(v) for v in value['tuple'])
        if 'list' in value:
            return [decode(v) for v in value['list']]
        raise ValueError('Unknown dispatch argument')

    for row in contract['instructions']:
        name, op = row['name'], row['op']
        if name in values:
            raise ValueError('Duplicate dispatch name')
        if op == 'placeholder':
            values[name] = inputs[row['index']]
        elif op == 'call_module':
            args = decode(row['args'])
            if not isinstance(args, tuple):
                raise ValueError('Dispatch call needs tuple arguments')
            values[name] = modules[row['target']](*args)
        elif op == 'getitem':
            container = decode(row['container'])
            if not isinstance(container, (list, tuple)) or type(row['index']) is not int:
                raise ValueError('Dispatch cannot index a Tensor')
            values[name] = container[row['index']]
        elif op == 'output':
            return decode(row['value'])
        else:
            raise ValueError('Unknown dispatch operation')
    raise ValueError('Missing dispatch output')


def semantic_block_regions(exported, blocks_per_region=4):
    """Group complete traced ModuleList blocks; gaps stay explicit ABI regions.

    Missing or interleaved block scopes fail closed. Unscoped operations inside
    a block's traced interval belong to that block, never a sampled constant.
    """
    import re
    if type(blocks_per_region) is not int or blocks_per_region < 1:
        raise ValueError('blocks_per_region must be a positive integer')
    operations = [n for n in exported.graph.nodes if n.op in ('call_function', 'call_method')]
    spans = {}
    for index, node in enumerate(operations):
        paths = [str(value[0]) for value in node.meta.get('nn_module_stack', {}).values()]
        matches = [re.match(r'^(.*(?:^|\.)(?:layers|blocks)\.\d+)(?:\.|$)', path)
                   for path in paths]
        keys = [match.group(1) for match in matches if match]
        if not keys:
            continue
        key = max(keys, key=len)
        span = spans.setdefault(key, [index, index])
        span[1] = index
    if not spans:
        raise ValueError('No complete traced layers/blocks scopes; provide explicit node regions')
    intervals = sorted((lo, hi, key) for key, (lo, hi) in spans.items())
    cursor, regions = 0, []
    previous_family, previous_index, block_count = None, None, 0
    for lo, hi, key in intervals:
        if lo < cursor:
            raise ValueError('Interleaved/nested block scopes need explicit semantic regions')
        if lo > cursor:
            regions.append(dict(blocks=[], node_ids=[n.name for n in operations[cursor:lo]]))
            previous_family, previous_index, block_count = None, None, 0
        family, ordinal = key.rsplit('.', 1)
        ordinal = int(ordinal)
        if (family == previous_family and ordinal == previous_index + 1
                and block_count < blocks_per_region):
            region = regions[-1]
            block_count += 1
        else:
            region = dict(blocks=[], node_ids=[])
            regions.append(region)
            block_count = 1
        region['blocks'].append(key)
        region['node_ids'].extend(n.name for n in operations[lo:hi + 1])
        previous_family, previous_index, cursor = family, ordinal, hi + 1
    if cursor < len(operations):
        regions.append(dict(blocks=[], node_ids=[n.name for n in operations[cursor:]]))
    return regions


def partition_exported(exported, example_inputs, parts=2, *, bind_static_state=False,
                       node_regions=None, cut_after=None, regions=None):
    """Return a dispatch-only FX root, ordered exports and actual CPU part args.

    Without explicit node_regions, balance topological operation counts.
    Explicit dense node_regions cover operations in topological order.
    Alternatively, regions lists or cut_after names preserve semantic boundaries.
    Select exactly one explicit boundary representation.
    Tensor state is shared; no weights are deep-copied or numerically rewritten.
    ``bind_static_state`` retains root get_attr tensors as exported state rather
    than exposing them as ordinary runtime inputs to the compiler.
    Exceptions retain completed preparation evidence in ``partition_metadata``.
    """
    metadata = dict(bind_static_state=bind_static_state, requested_parts=parts, phase='validation', operation_count=0,
                    call_order=[], partitions={}, completed_exports=[])

    def reject(message):
        error = ValueError(message)
        error.partition_metadata = metadata
        raise error

    if node_regions is not None and (regions is not None or cut_after is not None):
        reject('Choose only one of node_regions, regions or cut_after')
    if node_regions is not None:
        if (not isinstance(node_regions, dict) or not node_regions
                or any(not isinstance(k, str) or type(v) is not int for k, v in node_regions.items())):
            reject('Explicit regions require node-name to integer-region bindings')
        parts = len(set(node_regions.values()))
        metadata['requested_parts'] = parts
        if not 2 <= parts <= 256 or set(node_regions.values()) != set(range(parts)):
            reject('Explicit regions need 2..256 dense, nonempty macro units')
    else:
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
        if node_regions is not None:
            if set(node_regions) != {node.name for node in operations}:
                reject('Explicit regions must cover every operation exactly once')
            order = [node_regions[node.name] for node in operations]
            if order != sorted(order):
                reject('Explicit regions must follow topological order without reentry')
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
        assignment = {node: (node_regions[node.name] if node_regions is not None else
                             region_for[node.name] if region_for is not None else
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
            # Resolve source identities before Bound/re-export can rename leaf nodes.
            logical = {}

            def logical_tree(value, resolve):
                if isinstance(value, torch.fx.Node):
                    return resolve(value)
                if isinstance(value, (tuple, list)):
                    return type(value)(logical_tree(item, resolve) for item in value)
                reject('Partition provenance requires value nodes or tuple/list containers')

            for node in root.graph.nodes:
                if node.op == 'placeholder':
                    logical[node] = node.name
                elif node.op == 'get_attr':
                    logical[node] = dict(get_attr=str(node.target), node=node.name)
                elif node.op == 'call_module':
                    inputs = [logical_tree(arg, logical.__getitem__) for arg in node.args]
                    leaf = root.get_submodule(str(node.target))
                    placeholders = [n for n in leaf.graph.nodes if n.op == 'placeholder']
                    if len(placeholders) != len(inputs):
                        reject('Partition provenance input arity differs')
                    incoming = dict(zip(placeholders, inputs))
                    output = next(n for n in leaf.graph.nodes if n.op == 'output')
                    value = logical_tree(output.args[0],
                                         lambda n: incoming[n] if n in incoming else n.name)
                    logical[node] = value
                    metadata['partitions'][str(node.target)].update(
                        input_sources=inputs,
                        output_sources=list(value) if isinstance(value, (tuple, list)) else [value])
                elif node.op == 'call_function':
                    container = logical[node.args[0]]
                    if not isinstance(container, (tuple, list)):
                        reject('Partition provenance getitem requires a tuple/list output')
                    logical[node] = container[node.args[1]]
            if bind_static_state:
                # Preserve source get_attr roles instead of turning weights into runtime inputs.
                calls = {str(node.target): node for node in root.graph.nodes
                         if node.op == 'call_module'}

                class Bound(torch.nn.Module):
                    def __init__(self, inner, arguments, fixed):
                        super().__init__()
                        self.inner = inner
                        self.arity = len(arguments)
                        self.fixed = tuple(fixed)
                        for index, value in fixed.items():
                            if isinstance(value, torch.nn.Parameter):
                                self.register_parameter(f'fixed_{index}', value)
                            else:
                                self.register_buffer(f'fixed_{index}', value)

                    def forward(self, *values):
                        incoming = iter(values)
                        arguments = [getattr(self, f'fixed_{i}') if i in self.fixed
                                     else next(incoming) for i in range(self.arity)]
                        return self.inner(*arguments)

                for name, arguments in list(captured.items()):
                    call, fixed = calls[name], {}
                    for index, node in enumerate(call.args):
                        if not isinstance(node, torch.fx.Node) or node.op != 'get_attr':
                            continue
                        value = root
                        for atom in str(node.target).split('.'):
                            value = getattr(value, atom)
                        if not frozen(value):
                            reject(f'Non-frozen root state {node.target}')
                        fixed[index] = value
                    if fixed:
                        root.set_submodule(name, Bound(root.get_submodule(name), arguments, fixed))
                        call.args = tuple(node for index, node in enumerate(call.args) if index not in fixed)
                        captured[name] = tuple(value for index, value in enumerate(arguments) if index not in fixed)
                        metadata['partitions'][name]['bound_static_arguments'] = list(fixed)
                        metadata['partitions'][name]['inputs'] = [tensor_metadata(value) for value in captured[name]]
                        metadata['partitions'][name]['input_sources'] = [
                            value for index, value in enumerate(metadata['partitions'][name]['input_sources'])
                            if index not in fixed]
                root.graph.eliminate_dead_code()
                root.graph.lint()
                root.recompile()
                restored = root(*tuple(example_inputs))
                for lhs, rhs in zip(_pytree.tree_flatten(restored)[0], _pytree.tree_flatten(expected)[0], strict=True):
                    if not torch.equal(lhs.contiguous().reshape(-1).view(torch.uint8), rhs.contiguous().reshape(-1).view(torch.uint8)):
                        reject('Binding static root state changed CPU output bits')
                metadata['static_binding_cpu_bitwise'] = 'passed'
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
