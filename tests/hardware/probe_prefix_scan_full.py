"""Full64 synthetic cumsum feature with resident integer FP64 state.

Reuse compiled single-add stages. Compile only small NPU layout,
index/zero and balanced binary-concat glue. No whole model or registration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import traceback

import torch

SHAPE = (1,16,1,64)


def spec(shape,dtype='float32',name=None):
    from tplmachine.tcl_layout import _strides
    value = {'shape':list(shape),'stride':list(_strides(shape)),'dtype':dtype}
    if name is not None:value['name'] = name
    return value


def glue_sources(rows=16):
    from tplmachine.concat_rules import build_concat
    from tplmachine.tcl_layout import build_layout
    shape = (1, rows, 1, 64)
    zero = f'''def zero<R={rows}, Five=5, One=1>(
    R: Axis,
    Five: Axis,
    One: Axis
) -> [Five, R]/i32, [One]/i32:
    assert R == {rows}
    assert Five == 5
    assert One == 1
    state: [Five, R]/i32 = full(0)
    index: [One]/i32 = full(0)
    return state, index
'''
    yield 'zero',zero,[],[spec((5,rows),'int32','state'),spec((1,),'int32','index')],'static_value_preparation'
    pack = f'''def pack<B=1, H={rows}, T=1, C=64, R={rows}>(
    x: [B, H, T, C]/f32,
    R: Axis
) -> [C, R]/f32:
    assert B == 1
    assert H == {rows}
    assert T == 1
    assert C == 64
    assert R == {rows}
    ordered: [C, B, H, T]/f32 = tk.TensorOperation(
        %0 = read(x)
        write.to([C, B, H, T]/f32)
    )
    data: [C, R]/f32 = reshape(ordered)
    return data
'''
    yield 'pack',pack,[spec(shape,name='x')],[spec((64,rows),name='data')],'npu_compute'
    extract = f'''def extract<C=64, R={rows}, One=1>(
    data: [C, R]/f32,
    index: [One]/i32
) -> [R, One]/f32, [One]/i32:
    assert C == 64
    assert R == {rows}
    assert One == 1
    gathered: [One, R]/f32 = gather(data, index, C)
    column: [R, One]/f32 = tk.TensorOperation(
        %0 = read(gathered)
        write.to([R, One]/f32)
    )
    next_index: [One]/i32 = tk.Elementwise(
        %0 = read(index)
        %1 = ve.exec(%0 +_fxp i1)
        write.to([One]/i32)
    )
    return column, next_index
'''
    yield 'extract',extract,[spec((64,rows),name='data'),spec((1,),'int32','index')],[spec((rows,1),name='column'),spec((1,),'int32','next_index')],'npu_compute'
    for width in (1,2,4,8,16,32):
        inputs = [spec((rows,width),name='p0'),spec((rows,width),name='p1')]
        program = build_concat(inputs,{'dim':1})
        yield 'cat'+str(width),program.dsl,inputs,[spec((rows,2*width),name='y')],'npu_compute'
    program = build_layout((rows,64),'float32',[{'op':'reshape','shape':list(shape)}])
    yield 'restore',program.dsl,[spec((rows,64),name='value')],[spec(shape,name='y')],'npu_compute'


def compile_glue(root, rows=16, *, min_available_bytes=40 << 30, reclaim_inactive_file=False):
    from tplmachine.tcl_compiler import compile_source
    from tests.hardware.tcl_stage_runtime import available_memory
    records = {}
    for name,source,inputs,outputs,role in glue_sources(rows):
        if available_memory(reclaim_inactive_file=reclaim_inactive_file)<min_available_bytes:
            raise MemoryError('cgroup/host admission floor exceeded')
        directory = root/'glue'/name;directory.mkdir(parents=True,exist_ok=False)
        (directory/'source.tc').write_text(source)
        base = {'inputs':[dict(v,kind='user_input',user_index=i) for i,v in enumerate(inputs)],
                'outputs':outputs,'source_identity':{'kind':'research-prefix-layout-glue','name':name,
                                                    'registration':False}}
        if role=='static_value_preparation':base['source_identity']['operation'] = 'prepared_constant'
        record = compile_source(source,base,artifact_root=root/'artifacts').contract
        record['execution_kind'] = role
        (directory/'record.json').write_text(json.dumps(record,indent=2)+'\n')
        records[name] = record
        print(json.dumps({'compiled_glue':name,'source_cache_reused':record['source_cache_reused']}),flush=True)
    return records


def full_plan(add_plan,glue,rows=16,*,diagnostics=True):
    entry = add_plan['entries']['forward']
    if entry['inputs']!=['x','state'] or entry['outputs']!=['y','finalstate'] or not 1<=len(entry['steps'])<=12:
        raise ValueError('exact retained single-add plan required')
    if add_plan['tensors']['x']['shape']!=[rows,1] or add_plan['tensors']['state']['shape']!=[5,rows]:
        raise ValueError('retained single-add input contract differs')
    shape = (1, rows, 1, 64)
    plan = {key:add_plan[key] for key in ('schema','compatibility','compiler_identity','device_config')}
    plan.update(source_metadata={'architecture':'ResidentIntegerCumsumFeature'},
                source_identity={'kind':'research-resident-integer-fp64-cumsum','shape':list(shape),'dim':3,
                                 'rounding':'serial FP64 RNE state; FP32 RNE per prefix','registration':False},
                tensors={'x':spec(shape)|{'kind':'user_input'}},kernels=dict(add_plan['kernels']))
    for name,record in glue.items():
        if record['compatibility']!=plan['compatibility'] or record['compiler_identity']!=plan['compiler_identity']:
            raise ValueError('glue and retained arithmetic SDK identities differ')
        plan['kernels'][name] = {key:record[key] for key in ('edf_path','edf_sha256','abi','expected_num_fusion','execution_kind')}
    steps = []
    def add_tensor(name,tensor):
        if name in plan['tensors']:raise ValueError('value overwrite: '+name)
        plan['tensors'][name] = {key:tensor[key] for key in ('shape','stride','dtype')}|{'kind':'intermediate'}
    def glue_step(key,inputs,outputs):
        if len(inputs)!=len(glue[key]['inputs']) or len(outputs)!=len(glue[key]['outputs']):
            raise ValueError('glue binding arity differs: '+key)
        for name,tensor in zip(outputs,glue[key]['outputs']):add_tensor(name,tensor)
        steps.append({'kernel':key,'inputs':inputs,'outputs':outputs})
    glue_step('zero',[],['state0','index0'])
    glue_step('pack',['x'],['data'])
    prefixes = [];state,index = 'state0','index0'
    for column in range(64):
        value,next_index = f'column{column}',f'index{column+1}'
        glue_step('extract',['data',index],[value,next_index])
        names = {'x':value,'state':state}
        for step in entry['steps']:
            outputs = []
            for original in step['outputs']:
                names[original] = f'c{column}_{original}'
                add_tensor(names[original],add_plan['tensors'][original]);outputs.append(names[original])
            steps.append({'kernel':step['kernel'],'inputs':[names[n] for n in step['inputs']],'outputs':outputs})
        prefixes.append(names['y']);state,index = names['finalstate'],next_index
    width = 1
    while len(prefixes)>1:
        joined = []
        for i in range(0,len(prefixes),2):
            name = f'joined{width}_{i//2}'
            glue_step('cat'+str(width),prefixes[i:i+2],[name]);joined.append(name)
        prefixes,width = joined,width*2
    glue_step('restore',[prefixes[0]],['y'])
    outputs = ['y',state,index] if diagnostics else ['y']
    plan['entries'] = {'forward':{'inputs':['x'],'outputs':outputs,
                                  'state_updates':{},'steps':steps}}
    return plan


def prepare(root,add_plan_path):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    root.mkdir(parents=True,exist_ok=False)
    add_plan = json.loads(add_plan_path.read_text())
    started = time.monotonic();glue = compile_glue(root)
    plan = full_plan(add_plan,glue)
    (root/'model.plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    export_execution_plan(plan,root/'model.fxb')
    return {'status':'compiled_packaged_not_executed','shape':list(SHAPE),'glue_edfs':len(glue),
            'reused_math_edfs':len(add_plan['kernels']),'unique_edfs':len(plan['kernels']),
            'steps':len(plan['entries']['forward']['steps']),
            'source_identity':plan['source_identity'],'elapsed_s':time.monotonic()-started,
            'npu_execution':'not_run','registration':False}


def fixtures():
    from tests.hardware.probe_prefix_scan_accuracy import oracle_cases,serial_fp64,exact_mask
    from tplmachine.fp64_scan_integer import evaluate_integer_chunk
    rows = list(oracle_cases())
    signed = dict(rows)['signed_random']
    rows.append(('changed_signed_random',(-signed.roll(3,-1)).contiguous()))
    for name,value in rows:
        expected = torch.cumsum(value,3)
        if not bool(exact_mask(serial_fp64(value),expected).all()):raise AssertionError('serial CPU FP64 oracle differs')
        prefix,state = evaluate_integer_chunk(value)
        if not bool(exact_mask(prefix,expected).all()):raise AssertionError('integer CPU FP64 state oracle differs')
        yield name,value,expected,state


def run(root):
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tests.hardware.probe_prefix_scan_accuracy import exact_mask
    import tplmachine.tcl_compiler as compiler
    plan = json.loads((root/'model.plan.json').read_text());cases = list(fixtures())
    expected_index = torch.tensor([64],dtype=torch.int32)
    attempts = []
    def forbidden(*args,**kwargs):attempts.append('compile_source');raise AssertionError('run phase must not compile')
    compiler.compile_source = forbidden
    set_cpu_fallback(False)
    rows,events,samples = [],[],[]
    for reload in range(2):
        with GraphFXB(root/'model.fxb') as runtime:
            with Profiler(str(root/f'trace-{reload}.json')):
                for name,value,expected,state_expected in cases:
                    actual,state_actual,index_actual = runtime.predict((value,))
                    if any(a.dtype!=b.dtype or a.shape!=b.shape for a,b in
                           ((actual,expected),(state_actual,state_expected),(index_actual,expected_index))):
                        raise AssertionError('full64 output ABI differs')
                    finite = torch.isfinite(actual)&torch.isfinite(expected)
                    error = (actual[finite].double()-expected[finite].double()).abs()
                    bound = 2e-6+3e-5*expected[finite].double().abs()
                    special = (torch.isnan(actual)&torch.isnan(expected))|((actual==expected)&torch.isinf(expected))
                    tolerance_failures = int((error>bound).sum())+int((~finite&~special).sum())
                    row = {'case':name,'reload':reload,'prefix_mismatches':int((~exact_mask(actual,expected)).sum()),
                           'state_mismatches':int((state_actual!=state_expected).sum()),
                           'index_correct':bool(torch.equal(index_actual,expected_index)),
                           'tolerance_failures':tolerance_failures,'max_finite_abs':float(error.max()) if error.numel() else None}
                    rows.append(row)
                    torch.save({'input':value,'expected':expected,'actual':actual,'expected_state':state_expected,
                                'actual_state':state_actual,'index':index_actual},root/f'{reload}-{name}.pt')
                    (root/'progress.json').write_text(json.dumps({'completed_calls':len(rows),'last':row},indent=2)+'\n')
            # Profiler is closed. These are synchronous feature calls including
            # input/output transfer and the final diagnostic state/index outputs.
            for _ in range(3):
                started = time.perf_counter();result = runtime.predict((cases[-1][1],));samples.append(time.perf_counter()-started)
                if not bool(exact_mask(result[0],cases[-1][2]).all()):raise AssertionError('warm output differs')
        events += json.loads((root/f'trace-{reload}.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(plan,events)
    cpu = sum(e.get('name')=='run_by_cpu' for e in events)
    tasks = sum('::Task::execution_plan::' in e.get('name','') for e in events)
    passed = (all(not r['prefix_mismatches'] and not r['state_mismatches'] and r['index_correct'] for r in rows)
              and coverage['expected_compute_graphs']>0 and coverage['unknown_graphs']==0
              and tasks>0 and cpu==0 and not attempts and get_cpu_fallback() is False)
    return {'schema':'resident-full64-cumsum-feature.v1','status':'passed_exact' if passed else 'unresolved',
            'shape':list(SHAPE),'dim':3,'cases':rows,'correctness_calls':len(rows),'fresh_loads':2,
            'npu_tasks':tasks,'cpu_routes':cpu,'compiler_attempts':attempts,'coverage':coverage,
            'cpu_fallback_enabled':get_cpu_fallback(),'registration':False,'whole_model':False,
            'tolerance_gate':{'atol':2e-6,'rtol':3e-5},
            'unprofiled_feature_latency_s':{'samples':samples,'median':statistics.median(samples),'min':min(samples),'max':max(samples),
                                          'scope':'warm same-process synchronous calls; H2D/D2H + final state/index outputs included'},
            'steps':len(plan['entries']['forward']['steps']),'unique_edfs':len(plan['kernels'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=('prepare','run'),required=True)
    parser.add_argument('--add-plan',type=Path)
    args = parser.parse_args();torch.set_num_threads(2);os.environ['FXBX_TRACE_STEPS']='1';os.environ.setdefault('RAYON_NUM_THREADS','2')
    target = args.out/(args.phase+'-summary.json')
    if target.exists():raise FileExistsError(target)
    try:
        if args.phase=='prepare':
            if args.add_plan is None:raise ValueError('--add-plan required')
            report = prepare(args.out,args.add_plan)
        else:report = run(args.out)
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True);(args.out/(args.phase+'-failure.txt')).write_text(traceback.format_exc())
        report = {'status':args.phase+'_failed','error_type':type(exc).__name__,'error':str(exc)[-2400:],'registration':False}
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
