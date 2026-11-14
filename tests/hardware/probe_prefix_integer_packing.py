"""Bounded public-TCL integer instruction packing probe; no model or admission."""
import argparse
import json
import os
from pathlib import Path
import runpy
import tempfile
import traceback

import torch

CASES = ('input_condition','derived_condition','interleaving_derived','integer_add_segments','public_integer_add')


def public_integer_add_source():
    """Let the public serializer enforce legal branch/mainstream placement.

    Only metadata is evaluated. Try each external input as mainstream0; if all
    orders reject a segment, materialize its direct children and try again.
    This finite procedure changes no arithmetic and invokes no compiler/NPU.
    """
    import furiosa.tcl as tcl
    from tplmachine.fp64_scan_integer import integer_add_graph,_Ref,build_packed_integer_add
    graph,outputs = integer_add_graph()
    result = outputs[-1]
    needed = set()
    def visit(ref):
        if not isinstance(ref,_Ref) or ref.index in needed:return
        needed.add(ref.index)
        for arg in graph.nodes[ref.index][1]:visit(arg)
    visit(result)
    roots = {result.index}
    for i in needed:
        op,args = graph.nodes[i]
        if op in ('eq','lt'):roots.update(a.index for a in args if isinstance(a,_Ref))
        if op=='where' and isinstance(args[0],_Ref):roots.add(args[0].index)
    roots = {i for i in roots if graph.nodes[i][0]!='input'}
    functions = {'add':'addi','sub':'subi','and':'bit_andi','or':'bit_ori','shl':'shl','shr':'shr_logical'}
    cache,rejections,attempts = {},{},0
    with tempfile.TemporaryDirectory(prefix='public-prefix-packing-') as temp:
        for generation in range(len(graph.nodes)):
            chosen,failed = {},None
            for root in sorted(roots):
                internal,external,seen = [],set(),set()
                def walk(ref):
                    if not isinstance(ref,_Ref) or ref.index in seen:return
                    seen.add(ref.index)
                    op,args = graph.nodes[ref.index]
                    if op=='input' or ref.index in roots and ref.index!=root:
                        external.add(ref.index);return
                    for arg in args:walk(arg)
                    internal.append(ref.index)
                walk(_Ref(root))
                external = sorted(external)
                key = root,tuple(internal),tuple(external)
                if key in cache:chosen[root] = cache[key];continue
                for first in external:
                    order = [first]+[i for i in external if i!=first]
                    aliases = {i:f'a{n}' for n,i in enumerate(order)}
                    arguments = list(aliases.values())
                    name = f'root_{root}_first_{first}_g{generation}'
                    code = 'from __future__ import annotations\nimport furiosa.tcl as tcl\n'
                    code += '@tcl.tensor_operation\ndef segment('+', '.join(arguments)+'):\n'
                    for i in internal:
                        op,args = graph.nodes[i]
                        a = [aliases[x.index] if isinstance(x,_Ref) else str(x) for x in args]
                        if op in ('eq','lt'):
                            expr = 'tcl.operation.where('+a[0]+(' == ' if op=='eq' else ' < ')+a[1]+', 1, 0)'
                        elif op=='where':expr = f'tcl.operation.where({a[0]} != 0, {a[1]}, {a[2]})'
                        else:expr = f'tcl.operation.{functions[op]}({a[0]}, {a[1]})'
                        aliases[i] = 'v'+str(i)
                        code += f'    {aliases[i]} = {expr}\n'
                    code += f'    return tcl.commit({aliases[root]})\n\n@tcl.kernel\ndef {name}('
                    code += ', '.join(f'{a}:tcl.Tensor[tcl.i32,[R]]' for a in arguments)+') -> tcl.Tensor[tcl.i32,[R]]:\n'
                    code += '    return segment('+', '.join(arguments)+')\n'
                    file = Path(temp)/(name+'.py');file.write_text(code)
                    attempts += 1
                    try:
                        module = runpy.run_path(str(file))
                        dsl = tcl.specialize_kernel(module[name],{'R':16}).dsl
                    except (ValueError,TypeError) as exc:
                        reason = str(exc)
                        rejections.setdefault(reason,{'root':root,'first_input':first})
                        continue
                    lines = dsl.splitlines()
                    start = next(i for i,line in enumerate(lines) if line.startswith('    _t0:'))
                    stop = next(i for i in range(start,len(lines)) if lines[i].startswith('    return '))
                    statement = '\n'.join(lines[start:stop])+'\n'
                    chosen[root] = cache[key] = (statement,order)
                    break
                if root not in chosen:
                    failed = root;break
            if failed is None:break
            children = {a.index for a in graph.nodes[failed][1] if isinstance(a,_Ref)
                        and graph.nodes[a.index][0]!='input'}-roots
            if not children:raise ValueError('public serializer rejects a single original integer operation: '+str(failed))
            roots.update(children)
        else:raise ValueError('finite public packing search exhausted')
    prefix = build_packed_integer_add(16).dsl.split('    packed',1)[0]
    prefix = prefix.replace('def packed_integer_add<','def public_packed_integer_add<',1)
    bindings = dict(zip(('word','hi','lo','exponent','sign','special'),['words']+[f'statein{i}' for i in range(5)]))
    materialized = {i:bindings[a[0]] for i,(op,a) in enumerate(graph.nodes) if op=='input'}
    source = prefix
    for root in sorted(roots):
        statement,order = chosen[root]
        statement = statement.replace('_t0','public'+str(root))
        for n,i in enumerate(order):statement = statement.replace(f'read(a{n})',f'read({materialized[i]})')
        source += statement;materialized[root] = 'public'+str(root)
    source += f'    reinterpreted: [R]/f32 = transmute({materialized[result.index]})\n'
    source += '    y: [R]/f32 = tk.TensorOperation(\n        %0 = read(reinterpreted)\n        write.to([R]/f32)\n    )\n    return y\n'
    report = {'tactics':len(roots),'serializer_attempts':attempts,'source_bytes':len(source.encode()),
              'rejection_types':len(rejections),'representative_rejections':list(rejections.items())[:3]}
    return source,report


def source_for(case):
    if case not in CASES:raise ValueError('unknown bounded packing case')
    if case == 'integer_add_segments':
        from tplmachine.fp64_scan_integer import build_packed_integer_add
        return build_packed_integer_add(16).dsl
    if case == 'public_integer_add':return public_integer_add_source()[0]
    tactic = 'Interleaving' if case == 'interleaving_derived' else 'Elementwise'
    condition = '%0 < i0' if case == 'input_condition' else '%4 < i128'
    # Every spelling was serialized by the installed public Python eDSL; only
    # placement of the same integer operations and condition is under test.
    return f'''def packed<R=16>(
    a: [R]/i32,
    b: [R]/i32
) -> [R]/i32:
    assert R == 16
    y: [R]/i32 = tk.{tactic}(
        %0 = read(a)
        %1 = read(b)
        %2 = ve.exec(%0 +_fxp %1)
        %3 = ve.exec(%2 >>> i3)
        %4 = ve.exec(%3 &_i i255)
        %5 = ve.exec(if {condition} {{ %4 }} else {{ %2 }})
        write.to([R]/i32)
    )
    return y
'''


def package(record,path):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    inputs,outputs = record['inputs'],record['outputs']
    plan = {'schema':'tclmachine.execution-plan.v1',
            'source_metadata':{'architecture':'IntegerPackingProbe'},
            'source_identity':record['source_identity'],'compatibility':record['compatibility'],
            'compiler_identity':record['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
            'tensors':{v['name']:{k:v[k] for k in ('shape','stride','dtype')}|{'kind':kind}
                       for kind,values in (('user_input',inputs),('intermediate',outputs)) for v in values},
            'kernels':{'packed':{k:record[k] for k in ('edf_path','edf_sha256','abi','expected_num_fusion')}},
            'entries':{'forward':{'inputs':[v['name'] for v in inputs],'outputs':[v['name'] for v in outputs],
                                  'state_updates':{},'steps':[{'kernel':'packed','inputs':[v['name'] for v in inputs],
                                                            'outputs':[v['name'] for v in outputs]}]}}}
    export_execution_plan(plan,path)
    return plan


def compile_candidate(root,case):
    from tplmachine.tcl_compiler import compile_source
    root.mkdir(parents=True,exist_ok=False)
    source = source_for(case)
    (root/'source.tc').write_text(source)
    spec = {'shape':[16],'stride':[1],'dtype':'int32'}
    base = {'inputs':[spec|{'name':n,'kind':'user_input','user_index':i} for i,n in enumerate(('a','b'))],
            'outputs':[spec|{'name':'y'}],
            'source_identity':{'kind':'public-integer-packing-probe','case':case}}
    if case in ('integer_add_segments','public_integer_add'):
        base['inputs'] = [dict(spec,name='x',dtype='float32',kind='user_input',user_index=0),
                          {'name':'state','shape':[5,16],'stride':[16,1],'dtype':'int32','kind':'user_input','user_index':1}]
        base['outputs'] = [dict(spec,name='y',dtype='float32')]
    record = compile_source(source,base,artifact_root=root/'artifacts').contract
    (root/'record.json').write_text(json.dumps(record,indent=2)+'\n')
    package(record,root/'model.fxb')
    return {'status':'compiled_official_loader_verified','case':case,'npu_execution':'not_run',
            'compiler_identity':record['compiler_identity'],'abi':record['abi']}


def run_candidate(root,case):
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    record = json.loads((root/'record.json').read_text())
    if record['graph_metadata'] != source_for(case):raise ValueError('retained source changed')
    plan = package(record,root/'replay.fxb')
    if case in ('integer_add_segments','public_integer_add'):return run_integer_add(root,plan)
    a = torch.tensor([-4096,-2049,-1025,-1024,-1,0,1,8,1023,1024,2048,4096,1 << 20,-(1 << 20),127,128],dtype=torch.int32)
    b = torch.arange(-8,8,dtype=torch.int32)
    pairs = [(a,b),(a.roll(3),b.roll(1)),(-a,b.roll(5))]
    expected = []
    for x,z in pairs:
        total = x.long()+z.long()
        masked = ((total & 0xffffffff) >> 3) & 255
        condition = x < 0 if case == 'input_condition' else masked < 128
        expected.append(torch.where(condition,masked,total).int())
    set_cpu_fallback(False)
    with GraphFXB(root/'replay.fxb') as runtime,Profiler(str(root/'trace.json')):
        actual = [runtime.predict(pair)[0] for pair in pairs]
    mismatches = [int((x!=y).sum()) for x,y in zip(actual,expected)]
    events = json.loads((root/'trace.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(plan,events)
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    tasks = sum('::Task::execution_plan::' in e.get('name','') for e in events)
    passed = (not any(mismatches) and tasks>0 and cpu==0 and get_cpu_fallback() is False
              and coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0)
    return {'status':'passed' if passed else 'unresolved','case':case,'mismatches':mismatches,
            'calls':3,'tasks':tasks,'cpu_routes':cpu,'coverage':coverage,'compilation':'not_run'}


def integer_add_inputs():
    from tplmachine.fp64_scan_integer import evaluate_integer_chunk
    from tests.hardware.probe_prefix_scan_accuracy import adversarial_finite_streams
    maximum = torch.finfo(torch.float32).max
    cases = [('cancellation',torch.tensor([[1e8,1.,-1e8]]).repeat(16,1)),
             ('fp64_tail',torch.tensor([[2.**30,1.,-2.**30]]).repeat(16,1)),
             ('round53_before_cancel',torch.tensor([[2.**100,1.,-2.**100]]).repeat(16,1)),
             ('overflow_recover',torch.tensor([[maximum,maximum,-maximum]]).repeat(16,1)),
             ('constructed53',adversarial_finite_streams(16)[:,:4].contiguous())]
    words = torch.tensor([0,-2147483648,1,-2147483647,8388607,-2139095041,8388608,-2139095040,
                          2139095040,-8388608,2143289344,-4194304,1065353216,-1082130432,1,-2147483647],dtype=torch.int32)
    special = torch.stack([words.roll(3).view(torch.float32),words.view(torch.float32)],dim=1)
    cases.append(('special_states',special))
    for name,sequence in cases:
        history,word = sequence[:,:-1].contiguous(),sequence[:,-1].contiguous()
        _,state = evaluate_integer_chunk(history)
        expected = torch.cumsum(sequence,1)[:,-1].contiguous()
        yield name,(word,state),expected


def run_integer_add(root,plan):
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tests.hardware.probe_prefix_scan_accuracy import exact_mask
    fixtures = list(integer_add_inputs())
    set_cpu_fallback(False)
    rows,events = [],[]
    for reload in range(2):
        with GraphFXB(root/'replay.fxb') as runtime,Profiler(str(root/f'trace-{reload}.json')):
            for name,pair,expected in fixtures:
                actual, = runtime.predict(pair)
                rows.append({'case':name,'reload':reload,'mismatches':int((~exact_mask(actual,expected)).sum())})
                torch.save({'inputs':pair,'expected':expected,'actual':actual},root/f'{reload}-{name}.pt')
        events += json.loads((root/f'trace-{reload}.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(plan,events)
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    tasks = sum('::Task::execution_plan::' in e.get('name','') for e in events)
    passed = (not any(row['mismatches'] for row in rows) and tasks>0 and cpu==0 and get_cpu_fallback() is False
              and coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0)
    return {'status':'passed' if passed else 'unresolved','case':'integer_add_segments','cases':rows,
            'calls':len(rows),'fresh_loads':2,'tasks':tasks,'cpu_routes':cpu,'coverage':coverage,'compilation':'not_run'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=('compile','run'),required=True)
    parser.add_argument('--case',choices=CASES,required=True)
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS']='1'
    os.environ.setdefault('RAYON_NUM_THREADS','2')
    torch.set_num_threads(2)
    result_path=args.out/(args.phase+'-summary.json')
    if result_path.exists():raise FileExistsError(result_path)
    try:result=(compile_candidate if args.phase=='compile' else run_candidate)(args.out,args.case)
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/(args.phase+'-failure.txt')).write_text(traceback.format_exc())
        result={'status':args.phase+'_failed','error_type':type(exc).__name__,'error':str(exc)[-1600:],'case':args.case}
    result_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
