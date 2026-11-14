"""Recognize exact partial rotate-half value semantics; no model/class matching."""
from .edf_export import _tensor,EDFExportError


def collect_partial_rope(graph):
    import torch
    records={};extra=set()
    def op(n,name):return isinstance(n,torch.fx.Node) and n.op=='call_function' and str(n.target)==name and not n.kwargs
    def cat(n):
        if not op(n,'aten.cat.default') or len(n.args)!=2 or n.args[1] not in (-1,3) or len(n.args[0])!=2:raise ValueError()
        return n.args[0]
    def sliced(n,source,start,end):
        if not op(n,'aten.slice.Tensor') or len(n.args) not in (4,5):raise ValueError()
        if n.args[0] is not source or n.args[1]!=3 or n.args[2]!=start or n.args[3]!=end or (len(n.args)==5 and n.args[4]!=1):raise ValueError()
    def unpack(node, copies):
        if (isinstance(node,torch.fx.Node) and node.op=='call_function'
                and node.target==torch.ops.aten.clone.default and len(node.args)==1
                and node.kwargs=={'memory_format':torch.contiguous_format}
                and node.meta.get('tclmachine_layout_boundary')):
            copies.add(node)
            return node.args[0]
        return node
    for root in graph.nodes:
        try:
            copies=set()
            mixed,tail=cat(root)
            tail=unpack(tail,copies)
            if not op(mixed,'aten.add.Tensor') or len(mixed.args)!=2:continue
            a,b=mixed.args
            if not all(op(n,'aten.mul.Tensor') and len(n.args)==2 for n in (a,b)):continue
            rotation_input,cos=a.args;swapped,sin=b.args;neg,left=cat(swapped)
            rotated=unpack(rotation_input,copies)
            left=unpack(left,copies)
            if not op(neg,'aten.neg.default') or len(neg.args)!=1:continue
            right=unpack(neg.args[0],copies)
            if not op(rotated,'aten.slice.Tensor'):continue
            x=rotated.args[0];r=rotated.meta['val'].shape[-1]
            if type(r) is not int or r%2 or not 0<r<x.meta['val'].shape[-1]:continue
            sliced(rotated,x,0,r)
            for part,start,end in ((left,0,r//2),(right,r//2,9223372036854775807)):
                source=part.args[0]
                if source is not rotated and source is not rotation_input:raise ValueError()
                sliced(part,source,start,end)
            sliced(tail,x,r,9223372036854775807)
            if not all(op(n,'aten.unsqueeze.default') and len(n.args)==2 and n.args[1]==1 for n in (cos,sin)):continue
            operands=[x,cos.args[0],sin.args[0]];specs=[_tensor(n.meta['val'],n.name) for n in operands];result=_tensor(root.meta['val'],root.name)
            shape,c,s=(v['shape'] for v in specs)
            if len(shape)!=4 or c!=s or c!=[shape[0],shape[2],r] or any(v['dtype']!='bfloat16' for v in [*specs,result]):continue
            core={root,mixed,a,b,rotated,tail,swapped,neg,left,right}|copies
            if any(set(n.users)-core for n in core-{root}):continue
            records[root]={'operands':operands,'specs':specs,'output_spec':result,'core':core,'extras':{cos,sin}}
            extra.update((cos,sin))
        except (ValueError,KeyError,IndexError,TypeError,EDFExportError):continue
    all_core=set().union(*(r['core'] for r in records.values())) if records else set()
    consumed=all_core-set(records)
    consumed.update(n for n in extra if set(n.users)<=all_core)
    return records,consumed
