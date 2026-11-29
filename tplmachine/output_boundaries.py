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


def prepare_compact_indices(exported):
    """Turn a terminal nonzero into bounded coordinates and a scalar length."""
    import operator
    import torch
    from torch.export.graph_signature import OutputKind,OutputSpec,TensorArgument

    aten=torch.ops.aten
    signature=exported.graph_signature
    if len(signature.output_specs)!=1 or signature.output_specs[0].kind!=OutputKind.USER_OUTPUT:
        return exported,[]
    terminal=next(node for node in exported.graph.nodes if node.op=='output')
    result,=terminal.args[0]
    if (not isinstance(result,torch.fx.Node) or result.target!=aten.nonzero.default
            or len(result.args)!=1 or result.kwargs or not isinstance(result.args[0],torch.fx.Node)):
        return exported,[]
    value=result.args[0].meta.get('val')
    if (not isinstance(value,torch.Tensor) or not value.is_contiguous() or not 1<=value.ndim<=5
            or value.dtype not in (torch.float32,torch.bfloat16,torch.bool,torch.int32)
            or any(type(n) is not int or n<1 for n in value.shape) or value.numel()>128):
        return exported,[]
    capacity=value.numel()
    guards=set()
    # Keep arbitrary size uses and assertions. Only the capture-generated
    # tautologies 0 <= length <= numel can be replaced with this ABI bound.
    for user in result.users:
        if user is terminal:continue
        if user.target!=aten.sym_size.int or user.args!=(result,0) or user.kwargs:return exported,[]
        guards.add(user.name)
        for constraint in user.users:
            if (constraint.target==aten.sym_constrain_range_for_size.default and constraint.args==(user,)
                    and not constraint.kwargs and not constraint.users):
                guards.add(constraint.name)
                continue
            if not (constraint.target is operator.ge and constraint.args==(user,0)
                    or constraint.target is operator.le and constraint.args==(user,capacity)):
                return exported,[]
            guards.add(constraint.name)
            for check in constraint.users:
                if (check.target!=aten._assert_scalar.default or len(check.args)!=2 or check.args[0] is not constraint
                        or check.kwargs or check.users):
                    return exported,[]
                guards.add(check.name)
    graph=deepcopy(exported.graph)
    signature=deepcopy(signature)
    nodes={node.name:node for node in graph.nodes}
    source=nodes[result.args[0].name]
    with graph.inserting_before(nodes[terminal.name]):
        coords=graph.call_function(aten.nonzero_static.default,(source,),{'size':capacity})
        coords.meta['val']=value.new_empty((capacity,value.ndim),dtype=torch.int64)
        count=graph.call_function(aten.count_nonzero.default,(source,))
        count.meta['val']=value.new_empty((),dtype=torch.int64)
    nodes[terminal.name].args=((coords,count),)
    signature.output_specs[:]=[OutputSpec(OutputKind.USER_OUTPUT,TensorArgument(node.name),None)
                               for node in (coords,count)]
    for node in reversed(tuple(graph.nodes)):
        if node.name in guards or node.name==result.name:graph.erase_node(node)
    return _with_graph(exported,graph,signature),[{'kind':'compact_indices','source':coords.name,'count':count.name}]


def prepare_output_boundaries(exported,*,allow_writeback=False,allow_zeroed=False):
    import torch
    from torch.export.graph_signature import ConstantArgument, InputKind, OutputKind, OutputSpec, TensorArgument

    if any(node.op not in ('placeholder','call_function','output')
                   or getattr(getattr(node.target,'_schema',None),'is_mutable',False)
                   for node in exported.graph.nodes):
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
    writes=[(value,spec) for value,spec in zip(slots,specs) if spec.kind!=OutputKind.USER_OUTPUT]
    writeback=None
    if writes:
        if (not allow_writeback or len(writes)!=1 or len(slots)!=2
                or writes[0][1].kind!=OutputKind.USER_INPUT_MUTATION or slots[0] is not slots[1]):
            return exported,[]
        value,spec=writes[0]
        inputs={i.arg.name for i in exported.graph_signature.input_specs
                if i.kind==InputKind.USER_INPUT and isinstance(i.arg,TensorArgument)}
        out=next((n for n in exported.graph.nodes if n.op=='placeholder' and n.name==spec.target),None)
        if out is None or out.name not in inputs or not isinstance(value,torch.fx.Node) or value.op!='call_function':
            return exported,[]
        base,computed=out.meta.get('val'),value.meta.get('val')
        if (not metadata(base) or not metadata(computed) or not base.is_contiguous() or not base.numel()
                or (base.shape,base.dtype,base.stride())!=(computed.shape,computed.dtype,computed.stride())):
            return exported,[]
        writeback={'kind':'writeback','source':value.name,'target':out.name}
    for value, spec in zip(slots,specs):
        if spec.kind!=OutputKind.USER_OUTPUT:continue
        if writeback is not None:
            returns.append(writeback)
            transport[value.name]=value
            continue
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
        zeroed=allow_zeroed and op=='zeros.default' and fake.numel()<1024
        if zeroed or op in _ALLOCATIONS or op in _EMPTY_VALUE_OPS and fake.numel() == 0:
            strides = list(fake.stride())
            shape = list(fake.shape)
            span = 0 if fake.numel() == 0 else 1 + sum((n-1)*s for n,s in zip(shape,strides))
            if fake.storage_offset() or span * fake.element_size() > 16 << 20:
                return exported, []
            returns.append({'kind':'zero_tensor' if zeroed else 'allocation','shape':shape,'stride':strides,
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
