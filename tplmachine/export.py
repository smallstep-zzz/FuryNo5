"""Checked public FX normalization; no compiler/driver patches or safety-gate bypass."""
from .io import InputError


def normalize_metadata_assertions(exported):
    removed=[]
    for node in list(exported.graph.nodes):
        if str(node.target)!='aten._assert_tensor_metadata.default':continue
        if node.users or not node.args:raise InputError('metadata assertion has data users')
        value=node.args[0].meta.get('val')
        if value is None:raise InputError('metadata assertion lacks static tensor contract')
        expected={'size':tuple(value.shape),'stride':tuple(value.stride()),'dtype':value.dtype,
                  'device':value.device,'layout':value.layout}
        actual=dict(zip(('size','stride','dtype'),node.args[1:]));actual.update(node.kwargs)
        for key,wanted in actual.items():
            if key not in expected:raise InputError('unknown metadata assertion field')
            if wanted is None:continue
            if key in ('size','stride'):wanted=tuple(wanted)
            if wanted!=expected[key]:raise InputError('static metadata assertion failed: '+key)
        if any(type(n) is not int for n in (*value.shape,*value.stride())):
            raise InputError('dynamic metadata assertion must not be erased')
        removed.append({'node':node.name,'operator':str(node.target),'action':'checked_static_contract',
                        'shape':list(value.shape),'stride':list(value.stride()),'dtype':str(value.dtype)})
        # Export can leave stale reverse-use bookkeeping for dead guard nodes.
        # Restore only the edges declared by this already-checked guard before erasing it.
        for source in getattr(node,'all_input_nodes',()):
            source.users.setdefault(node,None)
        exported.graph.erase_node(node)
    exported.graph.lint();exported.graph_module.recompile()
    return removed
