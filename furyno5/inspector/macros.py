"""Read a recorded coarse SDK dispatch; never infer order from template order."""
from hashlib import sha256
import re


def recorded_macros(archive, plan, templates, document):
    if 'coarse/stage.json' not in archive.namelist() or 'coarse/regions.json' not in archive.namelist():
        return None
    outer=document(archive,'manifest.json')
    def checked(name, expected=None):
        if name.startswith('/') or '..' in name.split('/') or archive.getinfo(name).file_size>64*1024**2:
            raise ValueError('Invalid macro metadata path/size')
        data=archive.read(name)
        checksum=sha256(data).hexdigest()
        if checksum!=outer['files'][name]['sha256'] or (expected is not None and checksum!=expected):
            raise ValueError('Macro metadata fingerprint differs')
        return document(archive,name)
    bundle=checked('coarse/stage.json');regions=checked('coarse/regions.json')
    if bundle.get('schema')!='coarse-stage-bundle.v1' or regions.get('schema')!='furyno5.macro-regions.v1':
        raise ValueError('Unknown macro source schema')
    if regions['source_export_sha256']!=bundle['source_contract']['stage.pt2_sha256']:
        raise ValueError('Original macro source identity differs')
    dispatch=checked('coarse/'+bundle['dispatch'],bundle['files'][bundle['dispatch']])
    if dispatch.get('schema')!='coarse-dispatch.v1':raise ValueError('Unknown macro dispatch schema')
    prefix=regions['profile_prefix']
    if not isinstance(prefix,str) or not re.fullmatch(r'npu_graph::[A-Za-z0-9_./:-]{1,120}::',prefix):
        raise ValueError('Invalid macro profiler prefix')
    by_key={s['kernel']:s for s in templates};units={};markers=set();covered=set();tcl_inputs={}
    for name,descriptor in bundle['units'].items():
        relative=descriptor['capture']+'/execution_plan.json'
        capture=checked('coarse/'+relative,bundle['files'][relative])
        if len(capture['steps'])!=1:raise ValueError('A macro must have one SDK request')
        record=capture['steps'][0];key=record['key']
        root=next((s for s in plan['steps'] if s['key']==key),None)
        if root is None or root['sha256']!=record['sha256'] or root['args']!=record['args']:
            raise ValueError('Macro request differs from executable plan')
        prepared_hash=bundle['files'][descriptor['prepared']]
        if outer['files']['coarse/'+descriptor['prepared']]['sha256']!=prepared_hash:
            raise ValueError('Macro prepared identity differs')
        marker=prefix+prepared_hash[:16]+'::compile-'
        if marker in markers:raise ValueError('Ambiguous macro trace marker')
        markers.add(marker)
        original=regions['units'][name];nodes=original['nodes']
        ids=[n['name'] for n in nodes]
        if not ids or len(ids)!=len(set(ids)) or covered.intersection(ids):
            raise ValueError('Macro original regions overlap or are empty')
        covered.update(ids)
        if original.get('tcl_member'):
            public=checked('coarse/'+original['tcl_member'])
            if (public.get('schema')!='furyno5.public-tcl-inputs.v1'
                    or public.get('runnable_sha256')!=record['sha256']
                    or public.get('prepared_sha256')!=prepared_hash):
                raise ValueError('Public TCL input binding differs')
            rewrites=descriptor['rewrites']
            expected={r['tcl_sha256'] for conv in rewrites['convolutions'] for r in conv['tcl_roots']}
            expected.update(r['tcl_sha256'] for r in rewrites['pools']+rewrites['scalars'])
            actual={sha256(s['source'].encode()).hexdigest() for s in public['sources']}
            if (actual!=expected or len(actual)!=len(public['sources'])
                    or any(sha256(s['source'].encode()).hexdigest()!=s['sha256'] for s in public['sources'])):
                raise ValueError('Public TCL source hash differs from recorded rewrites')
            text='\n\n'.join('# PUBLIC HELPER '+s['sha256']+'\n'+s['source'] for s in public['sources'])
            tcl_inputs[key]={'status':'available','text':text,'origin':'package-bound public compiler inputs',
                            'source_scope':public['source_scope'],'helper_definitions':len(actual),
                            'sha256':sha256(text.encode()).hexdigest()}
        units[name]={**by_key[key],'scope':str(original['scope'])[:140],
            'original_nodes':nodes,'trace_marker':marker,'mapping_kind':'recorded_macro_dispatch',
            'mapping_status':'recorded macro dispatch and producer original export region'}
    inventory=regions['operation_ids']
    if len(inventory)!=len(set(inventory)) or covered!=set(inventory):raise ValueError('Macro original operation coverage differs')
    environment={};steps=[];edges=[];seen=set()
    def refs(value):
        if not isinstance(value,dict) or len(value)!=1:raise ValueError('Invalid macro argument')
        if 'ref' in value:
            if value['ref'] not in environment:raise ValueError('Macro references a future or absent value')
            return [value['ref']]
        for kind in ('tuple','list'):
            if kind in value:return [n for item in value[kind] for n in refs(item)]
        raise ValueError('Unknown macro argument')
    complete=False
    for row in dispatch['instructions']:
        name,kind=row['name'],row['op']
        if name in environment or complete:raise ValueError('Invalid macro instruction order')
        if kind in ('placeholder','get_attr'):environment[name]=set()
        elif kind=='getitem':
            if type(row['index']) is not int:raise ValueError('Macro getitem index must be an integer')
            environment[name]=set().union(*(environment[n] for n in refs(row['container'])))
        elif kind=='call_module':
            target=row['target']
            if target in seen or target not in units:raise ValueError('Unknown or repeated macro call')
            seen.add(target);inputs=refs(row['args']);index=str(len(steps))
            for tensor in inputs:
                for parent in sorted(environment[tensor]):edges.append({'source':parent,'target':index,'tensor':tensor})
            steps.append({**units[target],'id':index,'inputs':inputs,'outputs':[name]})
            environment[name]={index}
        elif kind=='output':refs(row['value']);complete=True
        else:raise ValueError('Uncompiled Tensor operation in macro dispatch')
    if not complete or seen!=set(units):raise ValueError('Incomplete macro dispatch')
    return {'steps':steps,'edges':edges,'count_scope':'recorded_macro_dispatch','kernel_tcl':tcl_inputs,
            'note':'Recorded coarse SDK dispatch; arrows follow retained live tensor references. Compiler templates include separate diagnostic requests.'}
