"""Lower observed static returns to dense NPU tensor bases and metadata."""

from copy import deepcopy
from math import prod

from .graph_capture import _with_graph

_VIEW_OPS = frozenset(('alias.default','as_strided.default','diagonal.default','expand.default',
                      'permute.default','select.int','slice.Tensor','squeeze.default','squeeze.dim',
                      'squeeze.dims','t.default','transpose.int','unsqueeze.default','view.default',
                      'reshape.default','_unsafe_view.default'))
_ALLOCATIONS = frozenset(('empty.memory_format','empty_strided.default','new_empty.default','new_empty_strided.default'))
_EMPTY_VALUE_OPS = _ALLOCATIONS | {'repeat.default'}


def prepare_output_boundaries(exported):
    import torch
    from torch.export.graph_signature import ConstantArgument, OutputKind, OutputSpec, TensorArgument

    if (any(spec.kind != OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs)
            or any(node.op not in ('placeholder','call_function','output')
                   or getattr(getattr(node.target,'_schema',None),'is_mutable',False)
                   for node in exported.graph.nodes)):
        return exported, []
    outputs = next(node for node in exported.graph.nodes if node.op == 'output')
    slots = list(outputs.args[0])
    specs = exported.graph_signature.output_specs
    if len(slots) != len(specs):
        return exported, []

    def metadata(value):
        if (not isinstance(value,torch.Tensor) or value.layout != torch.strided
                or value.device.type != 'cpu' or value.requires_grad or value.is_conj() or value.is_neg()
                or value.ndim > 16 or any(type(n) is not int or not 0 <= n < 2**31
                                          for n in (*value.shape,*value.stride()))):
            return False
        return type(value.storage_offset()) is int

    def ancestor(node, value):
        base = node
        storage = value.untyped_storage()
        while (str(base.target).removeprefix('aten.') in _VIEW_OPS and base.args
               and isinstance(base.args[0],torch.fx.Node)):
            parent = base.args[0]
            candidate = parent.meta.get('val')
            if not metadata(candidate) or candidate.untyped_storage() is not storage:
                break
            base = parent
        return base

    returns = []
    transport = {}
    discard = []
    for value, spec in zip(slots,specs):
        if isinstance(spec.arg,ConstantArgument) and type(value) in (bool,int):
            returns.append({'kind':'scalar','value':value})
            continue
        if not isinstance(value,torch.fx.Node):
            return exported, []
        if value.target == torch.ops.aten._local_scalar_dense.default and len(value.args) == 1 and not value.kwargs:
            source = value.args[0]
            if not isinstance(source,torch.fx.Node) or not metadata(source.meta.get('val')) or source.meta['val'].numel() != 1:
                return exported, []
            returns.append({'kind':'item','source':source.name})
            transport[source.name] = source
            discard.append(value.name)
            continue
        if not isinstance(spec.arg,TensorArgument) or spec.arg.name != value.name:
            return exported, []
        fake = value.meta.get('val')
        if not metadata(fake):
            return exported, []
        op = str(value.target).removeprefix('aten.')
        if op in _ALLOCATIONS or op in _EMPTY_VALUE_OPS and fake.numel() == 0:
            strides = list(fake.stride())
            shape = list(fake.shape)
            span = 0 if fake.numel() == 0 else 1 + sum((n-1)*s for n,s in zip(shape,strides))
            if fake.storage_offset() or span * fake.element_size() > 16 << 20:
                return exported, []
            returns.append({'kind':'allocation','shape':shape,'stride':strides,
                            'dtype':str(fake.dtype).removeprefix('torch.')})
            discard.append(value.name)
            continue
        source = ancestor(value,fake) if op in _VIEW_OPS else value
        base = source.meta['val']
        if source is not value and (not fake.is_contiguous() or fake.storage_offset() != base.storage_offset()):
            offset = fake.storage_offset()-base.storage_offset()
            span = 0 if fake.numel() == 0 else 1 + sum((n-1)*s for n,s in zip(fake.shape,fake.stride()))
            if (not base.is_contiguous() or not base.numel()
                    or base.dtype != fake.dtype or offset < 0 or offset+span > prod(base.shape)):
                return exported, []
            returns.append({'kind':'view','source':source.name,'shape':list(fake.shape),
                            'stride':list(fake.stride()),'offset':offset})
            discard.append(value.name)
        else:
            source = value
            returns.append({'kind':'tensor','source':source.name})
        transport[source.name] = source
    if all(record['kind'] == 'tensor' for record in returns):
        return exported, []

    graph = deepcopy(exported.graph)
    signature = deepcopy(exported.graph_signature)
    nodes = {node.name:node for node in graph.nodes}
    nodes[outputs.name].args = (tuple(nodes[name] for name in transport),)
    signature.output_specs[:] = [OutputSpec(OutputKind.USER_OUTPUT, TensorArgument(name), None)
                                 for name in transport]
    # Only remove the boundary work whose semantics the return descriptor owns.
    pending = [nodes[name] for name in discard]
    removed = set()
    while pending:
        current = pending.pop()
        if current in removed or current.users:
            continue
        parents = current.all_input_nodes
        graph.erase_node(current)
        removed.add(current)
        pending.extend(parent for parent in parents if parent.op == 'call_function'
                       and str(parent.target).removeprefix('aten.') in _VIEW_OPS
                       and parent not in pending)
    for node in tuple(graph.nodes):
        if not node.users and str(node.target).startswith('aten.sym_is_contiguous.'):
            graph.erase_node(node)
    return _with_graph(exported,graph,signature),returns
