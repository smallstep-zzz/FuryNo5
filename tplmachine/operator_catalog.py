"""Evidence-aware ATen inventory. Missing rules are not hardware limitations."""
from collections import Counter
from .pointwise_rules import TARGETS,build_pointwise,pointwise_attributes,pointwise_request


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
            try:inputs.append({'shape':[n if type(n) is int else str(n) for n in t.shape],'dtype':str(t.dtype).removeprefix('torch.'),'stride':[n if type(n) is int else str(n) for n in t.stride()]})
            except (TypeError,RuntimeError):pass
    row['inputs']=inputs
    value=node.meta.get('val')
    if hasattr(value,'shape'):row['output']={'shape':[n if type(n) is int else str(n) for n in value.shape],'dtype':str(value.dtype).removeprefix('torch.')}
    if op in TARGETS:
        try:
            build_pointwise(TARGETS[op],inputs,pointwise_request(node)[1])
            if len(inputs)!=len(pointwise_request(node)[0]):raise ValueError('scalar overload requires a separate rule')
            return row|{'status':'generatable_requires_exact_validation','family':'pointwise',
                        'reason':'shape/dtype/broadcast metadata accepted; compile/numerical/trace gates remain'}
        except (ValueError,TypeError):
            return row|{'status':'rule_extension_required','family':'pointwise',
                        'reason':'outside current dtype/rank/layout/attribute contract'}
    families={'aten.embedding.default':'lookup',
              'aten.mm.default':'contraction','aten.bmm.default':'contraction','aten.linear.default':'contraction'}
    if op in families:
        return row|{'status':'existing_family_requires_exact_validation','family':families[op],
                    'reason':'family exists; this exact input contract is not certified by inventory'}
    return row|{'status':'implementation_candidate','reason':'check official SDK/decomposition first, then reusable TCL rule; no hardware rejection proven'}


def inventory(exported):
    rows=[classify(n) for n in exported.graph.nodes if n.op=='call_function']
    return {'schema':'tclmachine.operator-inventory.v1','nodes':rows,
            'counts':dict(Counter(r['status'] for r in rows)),
            'policy':'inventory is not runtime evidence; absence of a rule is not NPU incompatibility'}
