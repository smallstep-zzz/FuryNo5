"""Embed existing FP32 sampling TCL inside a complete public SDK graph."""
from hashlib import sha256


def lower_coarse_spatial_sampling(exported, inputs, decompositions):
    import operator
    import torch
    import furiosa.torch as sdk
    from .spatial_sampling import TARGETS, spatial_sampling_request, build_spatial_sampling
    from .tcl_layout import _strides

    module = exported.module()
    changes = []
    for node in list(module.graph.nodes):
        if node.op != 'call_function' or TARGETS.get(str(node.target)) != 'grid':
            continue
        operands, attrs = spatial_sampling_request(node)
        values = [value.meta.get('val') for value in operands]
        if not all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 for v in values):
            continue
        if any(v.device.type != 'cpu' or v.requires_grad or v.layout != torch.strided
               or any(type(n) is not int or n <= 0 for n in v.shape) for v in values):
            raise ValueError('Coarse sampling needs frozen static CPU metadata')
        specs = [dict(shape=list(v.shape), stride=list(_strides(v.shape)), dtype='float32') for v in values]
        program = build_spatial_sampling(specs, attrs)
        name = '_fury_coarse_sampling_'+str(len(changes))
        if hasattr(module, name):
            raise ValueError('Coarse sampling module name conflict')
        module.add_module(name, sdk.TclModule(program.dsl))
        packed = []
        with module.graph.inserting_before(node):
            for operand, value in zip(operands, values, strict=True):
                if not value.is_contiguous():
                    copy = module.graph.call_function(torch.ops.aten.clone.default, (operand,),
                                                     {'memory_format': torch.contiguous_format})
                    copy.meta = dict(operand.meta)
                    copy.meta['val'] = value.clone(memory_format=torch.contiguous_format)
                    operand = copy
                packed.append(operand)
            result = module.graph.call_module(name, tuple(packed))
            result = module.graph.call_function(operator.getitem, (result, 0))
        node.replace_all_uses_with(result)
        changes.append(dict(node=node.name, attributes=attrs, tcl_sha256=sha256(program.dsl.encode()).hexdigest(),
                            input_shapes=[s['shape'] for s in specs], explicit_packing=[not v.is_contiguous() for v in values]))
    if not changes:
        return exported, []
    module.graph.eliminate_dead_code()
    module.graph.lint()
    module.recompile()
    graph = torch.export.export(module, tuple(inputs), strict=False).run_decompositions(decompositions)
    return graph, changes
