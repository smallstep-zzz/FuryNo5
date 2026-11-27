"""Materialize immutable captured state for the contiguous bundle transport ABI."""


def materialize_frozen_state(exported):
    import torch
    from torch.fx.passes.shape_prop import _extract_tensor_metadata
    if any(spec.kind.name != 'USER_OUTPUT' for spec in exported.graph_signature.output_specs):
        raise ValueError('State packing forbids persistent or input mutations')
    if any(getattr(getattr(n.target, '_schema', None), 'is_mutable', False)
           for n in exported.graph.nodes):
        raise ValueError('State packing requires a functional graph')
    changed = []
    targets = {}
    for name, value in list(exported.state_dict.items()):
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.layout != torch.strided or value.requires_grad):
            raise ValueError('State packing requires frozen strided CPU tensors')
        if value.is_contiguous() and value.storage_offset() == 0:
            continue
        packed = value.detach().clone(memory_format=torch.contiguous_format)
        if isinstance(value, torch.nn.Parameter):
            packed = torch.nn.Parameter(packed, requires_grad=False)
        assert torch.equal(value.contiguous().reshape(-1).view(torch.uint8), packed.reshape(-1).view(torch.uint8))
        exported.state_dict[name] = packed
        targets[name] = packed
        changed.append(dict(name=name,shape=list(value.shape),stride=list(value.stride()),
                            storage_offset=value.storage_offset(),packed_stride=list(packed.stride())))
    for spec in exported.graph_signature.input_specs:
        if spec.target not in targets:
            continue
        node = next(n for n in exported.graph.nodes if n.op == 'placeholder' and n.name == spec.arg.name)
        value = node.meta.get('val')
        if not isinstance(value, torch.Tensor):
            raise ValueError('State packing needs existing FakeTensor metadata')
        node.meta['val'] = value.clone(memory_format=torch.contiguous_format)
        if 'tensor_meta' in node.meta:
            node.meta['tensor_meta'] = _extract_tensor_metadata(node.meta['val'])
    return changed
