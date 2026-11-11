"""Evidence-aware ATen inventory. Missing rules are not hardware limitations."""
from collections import Counter
from .pointwise_rules import TARGETS,build_pointwise,pointwise_attributes,pointwise_request


def _contract(tensor):
    def dimensions(values):
        return [n if type(n) is int else str(n) for n in values]

    return {'shape': dimensions(tensor.shape),
            'dtype': str(tensor.dtype).removeprefix('torch.'),
            'stride': dimensions(tensor.stride())}


def classify(node):
    op=str(node.target)
    row={'operator':op,'node':node.name,'npu_execution':'unknown',
         'hardware_support':'not_established','implementation_target':True}
    # Exclusion is product scope, never an assertion that RNGD cannot train.
    if 'backward' in op:
        return row|{'status':'excluded_from_inference_scope','implementation_target':False,
                    'reason':'backward/training API; not a hardware impossibility claim'}
    if getattr(getattr(node.target,'_schema',None),'is_mutable',False):
        return row|{'status':'requires_functionalization','reason':'mutation/state contract must be explicit'}
    inputs=[]
    for v in node.args:
        if hasattr(v,'meta') and hasattr(v.meta.get('val'),'shape'):
            t=v.meta['val']
            try:inputs.append(_contract(t))
            except (TypeError,RuntimeError):pass
    row['inputs']=inputs
    value=node.meta.get('val')
    if hasattr(value,'shape'):
        try:row['output']=_contract(value)
        except (TypeError,RuntimeError):pass
    if node.meta.get('tclmachine_layout_boundary'):
        row['layout_boundary']=node.meta['tclmachine_layout_boundary']
    if node.meta.get('tclmachine_layout_skip_reason'):
        row['layout_skip_reason']=node.meta['tclmachine_layout_skip_reason']
    if op in TARGETS:
        try:
            operands,attrs=pointwise_request(node)
            from .edf_export import _tensor
            if any(not hasattr(v,'meta') or 'val' not in v.meta for v in operands):raise ValueError('tensor metadata required')
            inputs=[_tensor(v.meta['val'],v.name) for v in operands]
            build_pointwise(TARGETS[op],inputs,attrs);row['inputs']=inputs
            return row|{'status':'generatable_requires_exact_validation','family':'pointwise',
                        'reason':'shape/dtype/broadcast metadata accepted; compile/numerical/trace gates remain'}
        except (ValueError,TypeError) as exc:
            return row|{'status':'rule_extension_required','family':'pointwise',
                        'reason':str(exc)[:250]}
    if op=='aten.conv2d.default' or op=='aten.convolution.default' and inputs and len(inputs[0]['shape'])==4:
        from .edf_export import _tensor
        from .tcl_conv2d import conv2d_request,conv2d_geometry
        try:
            operands,attrs=conv2d_request(node)
            conv2d_geometry([_tensor(v.meta['val'],v.name) for v in operands],attrs)
            return row|{'status':'generatable_requires_exact_validation','family':'conv2d',
                        'attributes':attrs,'reason':'static geometry accepted; exact EDF and NPU validation required'}
        except (ValueError,TypeError,KeyError) as exc:
            return row|{'status':'rule_extension_required','family':'conv2d','reason':str(exc)[:250]}
    if op in ('aten.exp.default','aten.softplus.default'):
        from .exp_family import exp_family_request,validate_exp_family
        try:
            operands,attrs=exp_family_request(node)
            from .edf_export import _tensor
            specs=[_tensor(v.meta['val'],v.name) for v in operands]
            validate_exp_family(specs,attrs)
            return row|{'status':'generatable_requires_exact_validation','family':'exp_family',
                        'reason':'qualified typed exp-family metadata; this exact graph still needs compile/numerical/trace gates'}
        except (ValueError,TypeError,KeyError) as exc:
            return row|{'status':'rule_extension_required','family':'exp_family','reason':str(exc)[:250]}
    from .reduction_rules import TARGETS as REDUCTIONS,attributes,build_reduction
    if op in REDUCTIONS:
        try:
            build_reduction(REDUCTIONS[op],inputs,attributes(node))
            return row|{'status':'generatable_requires_exact_validation','family':'axis_reduction',
                        'reason':'sum/mean shared generator; exact compile/numerical/trace gates remain'}
        except (ValueError,TypeError):
            return row|{'status':'rule_extension_required','family':'axis_reduction',
                        'reason':'outside current axes/dtype/layout contract'}
    families={'aten.embedding.default':'lookup',
              'aten.mm.default':'contraction','aten.bmm.default':'contraction','aten.linear.default':'contraction'}
    if op in families:
        return row|{'status':'existing_family_requires_exact_validation','family':families[op],
                    'reason':'family exists; this exact input contract is not certified by inventory'}
    return row|{'status':'implementation_candidate','reason':'check official SDK/decomposition first, then reusable TCL rule; no hardware rejection proven'}


def inventory(exported):
    nodes=list(exported.graph.nodes)
    rows=[classify(n) for n in nodes if n.op=='call_function']
    return {'schema':'tclmachine.operator-inventory.v1','nodes':rows,
            'dependency_graph':{n.name:[i.name for i in n.all_input_nodes] for n in nodes},
            'counts':dict(Counter(r['status'] for r in rows)),
            'policy':'inventory is not runtime evidence; absence of a rule is not NPU incompatibility'}
