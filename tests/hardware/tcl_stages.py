"""Partition our generated straight-line TCL text at typed, dense value boundaries.

This hardware-probe helper imports no SDK and evaluates no tensor arithmetic.
It accepts a small emitted subset, not arbitrary TCL or an alias/storage ABI.
Original tactics and their order are retained; boundary copies are pure layout.
"""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import re


_NAME = r'[A-Za-z_]\w*'
_TYPE = rf'\[(?P<axes>[^\]]*)\]/(?P<dtype>bf16|f32|i32)'
_ASSIGN = re.compile(rf'^    (?P<name>{_NAME}):\s*{_TYPE}\s*=\s*(?P<expression>.*)$')
_READ = re.compile(rf'\bread\(\s*({_NAME})')
_DTYPES = {'bf16':('bfloat16',2),'f32':('float32',4),'i32':('int32',4)}
_TACTICS = {'TensorOperation','Elementwise','Interleaving','EinsumByVe','ReduceByVe'}
_LAYOUT = {'reshape','slice','transpose','transmute','concat','full','arange'}


def _tensor(axes, dtype, sizes, limit):
    names = [name.strip() for name in axes.split(',') if name.strip()]
    if not 1 <= len(names) <= 5 or len(set(names)) != len(names) or any(name not in sizes for name in names):
        raise ValueError('stage tensors require distinct, bound static axes and rank1..5')
    shape = [sizes[name] for name in names]
    if prod(shape)*_DTYPES[dtype][1] > limit:raise ValueError('stage tensor exceeds byte budget')
    return {'axes':names,'shape':shape,'stride':[prod(shape[i+1:]) for i in range(len(shape))],
            'dtype':_DTYPES[dtype][0],'tcl_dtype':dtype,'bytes':prod(shape)*_DTYPES[dtype][1]}


def _dependencies(expression):
    if expression.startswith('tk.'):
        match=re.match(r'tk\.(\w+)\(',expression)
        if not match or match[1] not in _TACTICS:raise ValueError('unsupported generated tactic')
        return list(dict.fromkeys(_READ.findall(expression))),1
    match=re.match(r'(\w+)\(',expression)
    if not match or match[1] not in _LAYOUT:raise ValueError('unsupported generated statement')
    if match[1] in ('full','arange'):return [],0
    if match[1]=='concat':
        arguments=re.fullmatch(r'concat\(\[\s*('+_NAME+r'(?:\s*,\s*'+_NAME+r')*)\s*\]\)',expression)
        if not arguments:raise ValueError('concat requires a static tensor-name list')
        return list(dict.fromkeys(re.findall(_NAME,arguments[1]))),0
    argument=re.match(r'\w+\(\s*('+_NAME+r')',expression)
    if not argument:raise ValueError('layout operation requires a tensor-name input')
    return [argument[1]],0


def parse_generated_tcl(source, *, max_bytes=16 << 20, max_tensor_bytes=128 << 20):
    """Read only the typed SSA subset emitted by the public research generators."""
    if not isinstance(source,str) or len(source.encode()) > max_bytes:raise ValueError('generated TCL source budget exceeded')
    header=re.fullmatch(r'def ('+_NAME+r')<([^>]+)>\(\n(.*?)\n\) -> ([^\n]+):\n(.*)',source,re.S)
    if not header:raise ValueError('expected one static generated TCL function')
    sizes={}
    for binding in header[2].split(','):
        match=re.fullmatch(r'\s*('+_NAME+r')\s*=\s*([1-9][0-9]*)\s*',binding)
        if not match or match[1] in sizes:raise ValueError('axes require unique positive static integer bindings')
        sizes[match[1]]=int(match[2])
    values={};inputs=[]
    for line in header[3].splitlines():
        text=line.strip().rstrip(',')
        match=re.fullmatch(r'('+_NAME+r'):\s*'+_TYPE,text)
        if match:
            name=match[1]
            if name in values or name in sizes:raise ValueError('duplicate or ambiguous tensor name')
            values[name]=_tensor(match['axes'],match['dtype'],sizes,max_tensor_bytes);inputs.append(name)
        elif not re.fullmatch(r'('+_NAME+r'):\s*Axis',text) or text.split(':')[0] not in sizes:
            raise ValueError('only typed tensor and bound Axis parameters are supported')
    statements=[];assertions={};outputs=None;body=header[5].splitlines();index=0
    while index<len(body):
        line=body[index]
        if not line.strip() or line.lstrip().startswith('#'):index+=1;continue
        assertion=re.fullmatch(r'    assert ('+_NAME+r') == ([1-9][0-9]*)',line)
        if assertion:
            if statements or assertion[1] in assertions:raise ValueError('axis assertions must precede statements')
            assertions[assertion[1]]=int(assertion[2]);index+=1;continue
        returned=re.fullmatch(r'    return ('+_NAME+r'(?:\s*,\s*'+_NAME+r')*)',line)
        if returned:
            outputs=re.findall(_NAME,returned[1]);index+=1
            if any(rest.strip() for rest in body[index:]):raise ValueError('statements after return are not supported')
            break
        match=_ASSIGN.fullmatch(line)
        if not match:raise ValueError('only straight-line typed SSA statements are supported')
        name=match['name']
        if name in values or name in sizes:raise ValueError('tensor reassignment, aliases and mutations are not supported')
        tensor=_tensor(match['axes'],match['dtype'],sizes,max_tensor_bytes)
        block=[line];index+=1
        while index<len(body) and not _ASSIGN.fullmatch(body[index]) and not body[index].startswith('    return '):
            continuation=body[index]
            if continuation.strip() and not continuation.startswith('        ') and continuation!='    )':
                raise ValueError('unsupported control flow or statement continuation')
            block.append(continuation);index+=1
        raw='\n'.join(block).rstrip()+'\n'
        expression=match['expression']+'\n'+'\n'.join(block[1:]) if len(block)>1 else match['expression']
        deps,tactics=_dependencies(expression.strip())
        if any(dep not in values for dep in deps):raise ValueError('unknown or forward tensor reference')
        statements.append({'name':name,'raw':raw,'deps':deps,'tactics':tactics})
        values[name]=tensor
    if assertions!=sizes:raise ValueError('every static axis binding requires its matching assertion')
    if not statements or outputs is None or len(set(outputs))!=len(outputs) or any(name not in values for name in outputs):
        raise ValueError('generated function needs typed statements and distinct known outputs')
    expected=[_typed(values[name]) for name in outputs]
    # Axis lists contain commas, so compare the complete declaration instead.
    if re.sub(r'\s+','',header[4])!=re.sub(r'\s+','',', '.join(expected)):
        raise ValueError('return annotation does not match returned tensor metadata')
    return {'axes':sizes,'inputs':inputs,'outputs':outputs,'tensors':values,'statements':statements}


def _typed(tensor):
    return '['+', '.join(tensor['axes'])+']/'+tensor['tcl_dtype']


def rename_statement(statement, names):
    """Rename only SSA definitions/reads; never touch VE operations or literals."""
    raw=statement['raw'];first,separator,rest=raw.partition('\n')
    match=_ASSIGN.fullmatch(first)
    first=first[:match.start('name')]+names[statement['name']]+first[match.end('name'):]
    raw=first+separator+rest
    expression=match['expression']
    if expression.startswith('tk.'):
        return _READ.sub(lambda m:m[0][:m[0].rfind(m[1])]+names[m[1]],raw)
    operation=expression.split('(',1)[0]
    if operation in ('full','arange'):return raw
    if operation=='concat':
        opening=raw.index('[' ,raw.index('concat('));closing=raw.index(']',opening)
        return raw[:opening+1]+re.sub(_NAME,lambda m:names[m[0]],raw[opening+1:closing])+raw[closing:]
    return re.sub(r'(=\s*\w+\(\s*)('+_NAME+r')',lambda m:m[1]+names[m[2]],raw,count=1)


def partition_tcl(source, *, max_tactics=32, max_inputs=64, max_outputs=32,
                  max_bytes=128 << 20, required_cuts=()):
    """Cut between typed statements; retain requested original statement boundaries."""
    if any(type(value) is not int or value<1 for value in (max_tactics,max_inputs,max_outputs,max_bytes)) or max_tactics>128:
        raise ValueError('stage bounds require positive integers and at most128 tactics')
    parsed=parse_generated_tcl(source,max_tensor_bytes=max_bytes)
    statements=parsed['statements'];tensors=parsed['tensors'];sizes=parsed['axes']
    cuts=tuple(required_cuts)
    if any(type(index) is not int or not 0<index<len(statements) for index in cuts):
        raise ValueError('required cuts must be interior original statement indices')
    stops=sorted(set(cuts)|{len(statements)})
    definitions={name:-1 for name in parsed['inputs']}
    definitions.update({statement['name']:i for i,statement in enumerate(statements)})
    last={name:-1 for name in tensors}
    for i,statement in enumerate(statements):
        for dep in statement['deps']:last[dep]=i
    for name in parsed['outputs']:last[name]=len(statements)
    stages=[];start=0
    while start<len(statements):
        tactics=0;best=None
        next_required=next(index for index in stops if index>start)
        for stop in range(start+1,next_required+1):
            tactics+=statements[stop-1]['tactics']
            if tactics>max_tactics:break
            required={dep for statement in statements[start:stop] for dep in statement['deps'] if definitions[dep]<start}
            inputs=[name for name in tensors if name in required]
            outputs=[statement['name'] for statement in statements[start:stop] if last[statement['name']]>=stop]
            boundary=sum(tensors[name]['bytes'] for name in inputs+outputs)
            working=boundary+sum(tensors[statement['name']]['bytes'] for statement in statements[start:stop])
            if (outputs and tactics+len(outputs)<=max_tactics and len(inputs)<=max_inputs
                    and len(outputs)<=max_outputs and working<=max_bytes):
                best=(stop,inputs,outputs,tactics,boundary,working)
        if best is None:raise ValueError(f'no bounded typed live frontier after statement{start}')
        stop,inputs,outputs,tactics,boundary,working=best
        names={name:f'p{i}' for i,name in enumerate(inputs)}
        names.update({statement['name']:f'v{i}' for i,statement in enumerate(statements[start:stop])})
        parameters=[f'    {names[name]}: {_typed(tensors[name])}' for name in inputs]
        input_axes={axis for name in inputs for axis in tensors[name]['axes']}
        parameters += [f'    {axis}: Axis' for axis in sizes if axis not in input_axes]
        text='def generated_stage<'+', '.join(f'{axis}={size}' for axis,size in sizes.items())+'>(\n'
        text+=',\n'.join(parameters)+'\n) -> '+', '.join(_typed(tensors[name]) for name in outputs)+':\n'
        text+=''.join(f'    assert {axis} == {size}\n' for axis,size in sizes.items())
        text+=''.join(rename_statement(statement,names) for statement in statements[start:stop])
        for i,name in enumerate(outputs):
            text+=f'    o{i}: {_typed(tensors[name])} = tk.TensorOperation(\n'
            text+=f'        %0 = read({names[name]})\n        write.to({_typed(tensors[name])})\n    )\n'
        text+='    return '+', '.join(f'o{i}' for i in range(len(outputs)))+'\n'
        stages.append({'index':len(stages),'start':start,'stop':stop,'inputs':inputs,'outputs':outputs,
                       'renames':names,'original_tactics':tactics,'boundary_copies':len(outputs),
                       'tactics':tactics+len(outputs),'boundary_bytes':boundary,'working_set_bytes':working,
                       'execution_kind':'npu_compute' if inputs else 'static_value_preparation',
                       'source':text,'source_sha256':hashlib.sha256(text.encode()).hexdigest()})
        start=stop
    return {'schema':'generated-tcl-stages.v1','status':'source_only_not_compiled','source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'storage_contract':'dense_value_only; read_only_inputs; aliasing_not_preserved',
            'axes':sizes,'inputs':parsed['inputs'],'outputs':parsed['outputs'],'tensors':tensors,
            'original_statements':len(statements),'original_tactics':sum(s['tactics'] for s in statements),
            'bounds':{'max_tactics':max_tactics,'max_inputs':max_inputs,'max_outputs':max_outputs,'max_bytes':max_bytes},
            'stages':stages}


def write_stages(partition, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    manifest=dict(partition,stages=[])
    for stage in partition['stages']:
        path=directory/f'stage-{stage["index"]:04d}.tc';path.write_text(stage['source'])
        manifest['stages'].append({key:value for key,value in stage.items() if key!='source'}|{'source_path':path.name})
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def validate_partition(source, partition):
    """Prove text/order, typed transport, copy-only boundaries and stage bounds."""
    parsed=parse_generated_tcl(source)
    if hashlib.sha256(source.encode()).hexdigest()!=partition['source_sha256']:
        raise ValueError('partition source identity changed')
    available=set(parsed['inputs']);position=0;original_tactics=0
    for stage in partition['stages']:
        if stage['start']!=position or stage['stop']<=position:raise ValueError('partition ranges are not contiguous')
        local=parse_generated_tcl(stage['source'])
        if not set(stage['inputs'])<=available or set(stage['outputs'])&available:
            raise ValueError('stage input is unavailable or output overwrites a live value')
        if len(local['inputs'])!=len(stage['inputs']) or len(local['outputs'])!=len(stage['outputs']):
            raise ValueError('stage ABI arity differs')
        for alias,name in zip(local['inputs'],stage['inputs']):
            if local['tensors'][alias]!=parsed['tensors'][name]:raise ValueError('stage input type changed')
        count=stage['stop']-stage['start'];reverse={alias:name for name,alias in stage['renames'].items()}
        originals=parsed['statements'][stage['start']:stage['stop']]
        for actual,expected in zip(local['statements'][:count],originals):
            if rename_statement(actual,reverse)!=expected['raw']:raise ValueError('original statement math/order changed')
        copies=local['statements'][count:]
        if len(copies)!=len(stage['outputs']):raise ValueError('boundary copy count differs')
        for copy,name in zip(copies,stage['outputs']):
            expected=(f'    {copy["name"]}: {_typed(parsed["tensors"][name])} = tk.TensorOperation(\n'
                      f'        %0 = read({stage["renames"][name]})\n'
                      f'        write.to({_typed(parsed["tensors"][name])})\n    )\n')
            if copy['raw']!=expected or local['tensors'][copy['name']]!=parsed['tensors'][name]:
                raise ValueError('boundary must be an exact same-dtype dense read/write copy')
        tactics=sum(statement['tactics'] for statement in local['statements'])
        bounds=partition['bounds']
        if (tactics!=stage['tactics'] or tactics>bounds['max_tactics'] or len(stage['inputs'])>bounds['max_inputs']
                or len(stage['outputs'])>bounds['max_outputs'] or stage['working_set_bytes']>bounds['max_bytes']):
            raise ValueError('stage bound violated')
        original_tactics+=sum(statement['tactics'] for statement in originals)
        available.update(stage['outputs']);position=stage['stop']
    if position!=len(parsed['statements']) or not set(parsed['outputs'])<=available:
        raise ValueError('partition does not preserve all statements and outputs')
    return {'status':'source_invariants_passed','stages':len(partition['stages']),
            'original_tactics':original_tactics,'boundary_copies':sum(stage['boundary_copies'] for stage in partition['stages']),
            'max_tactics':max(stage['tactics'] for stage in partition['stages']),
            'max_inputs':max(len(stage['inputs']) for stage in partition['stages']),
            'max_outputs':max(len(stage['outputs']) for stage in partition['stages']),
            'max_working_set_bytes':max(stage['working_set_bytes'] for stage in partition['stages'])}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-tactics',type=int,choices=(32,64),default=32)
    args=parser.parse_args()
    source=args.source.read_text();partition=partition_tcl(source,max_tactics=args.max_tactics)
    validate_partition(source,partition)
    result=write_stages(partition,args.out)
    print(json.dumps({'status':result['status'],'stages':len(result['stages']),
                      'original_tactics':result['original_tactics'],'manifest':str(args.out/'manifest.json')}))
