"""One semantic lowering per unsupported public graph form, before SDK import."""
from dataclasses import replace
from ..io import InputError


def lower(model, args, contract, plan):
    import torch
    original = torch.export.export(model, args, strict=False)
    exported = original.run_decompositions()
    targets = {str(n.target) for n in exported.graph.nodes if n.op == 'call_function'}
    route = 'public_aten'
    if ('aten.addmm.default' in targets and contract['family'] == 'linear'
            and contract['attributes'].get('bias')
            and all(v['dtype'] == 'bfloat16' for v in contract['inputs'])
            and not plan.separate_bias):
        from .tcl_linear import build
        candidate = build(contract, plan)
        route = 'public_tcl_contract_fused_bias_v1'
    elif contract['family'] in ('layer_norm', 'batch_norm') and any(
            'native_layer_norm' in t or 'native_batch_norm' in t for t in targets):
        from .rules import build
        candidate = build(contract, replace(plan, decomposition=True))
        route = 'public_fp32_normalization_decomposition_v1'
    else:
        return original, exported, route
    with torch.no_grad():
        expected, actual = model(*args), candidate(*args)
    tolerance = contract.get('precision', {'atol': .02, 'rtol': .02})
    if not torch.allclose(expected.float(), actual.float(), atol=tolerance['atol'], rtol=tolerance['rtol']):
        raise InputError('SDK compatibility lowering changes immutable CPU semantics: '+route)
    exported = torch.export.export(candidate, args, strict=False).run_decompositions()
    return original, exported, route
