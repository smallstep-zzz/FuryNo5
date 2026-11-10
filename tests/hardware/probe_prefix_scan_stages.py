"""Small stateful FP64-add proof through unchanged, bounded public TCL stages.

Compile uses the shared hardware-only stage helper. Run consumes only retained
native FXB, with private I32 states as synthetic inputs and device intermediates.
No whole model, operator registration, dtype workaround or CPU fallback.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch


def prepare(root):
    from tplmachine.fp64_scan_integer import build_integer_prefix_chunk
    from tests.hardware.tcl_stages import partition_tcl,validate_partition,write_stages
    from tests.hardware.tcl_stage_runtime import compile_remaining,package
    root.mkdir(parents=True,exist_ok=False)
    program = build_integer_prefix_chunk({'shape':[16,1],'stride':[1,1],'dtype':'float32'},{'dim':1})
    (root/'source.tc').write_text(program.dsl)
    partition = partition_tcl(program.dsl,max_tactics=32)
    proof = validate_partition(program.dsl,partition)
    write_stages(partition,root/'stages')
    (root/'source-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    start = time.monotonic()
    summary = compile_remaining(root/'stages',workers=4,rayon=2,min_available_bytes=40 << 30)
    if summary['status']!='all_stages_compiled':
        return {'status':'stage_compilation_unresolved','compile':summary,'source_proof':proof,
                'registration':False,'npu_execution':'not_run'}
    plan = package(root/'stages',root/'model.fxb')
    return {'status':'compiled_packaged_not_executed','shape':[16,1],'state_shape':[5,16],
            'source_sha256':hashlib.sha256(program.dsl.encode()).hexdigest(),
            'source_proof':proof,'compile':summary,'elapsed_s':time.monotonic()-start,
            'steps':len(plan['entries']['forward']['steps']),'registration':False,'npu_execution':'not_run'}


def run(root):
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.fp64_scan_integer import evaluate_integer_chunk
    from tests.hardware.probe_prefix_integer_packing import integer_add_inputs
    from tests.hardware.probe_prefix_scan_accuracy import exact_mask
    import tplmachine.tcl_compiler as compiler
    plan = json.loads((root/'model.plan.json').read_text())
    prepared = json.loads((root/'prepare-summary.json').read_text())
    if prepared['status']!='compiled_packaged_not_executed':raise ValueError('complete compiled plan required')
    inputs,outputs = plan['entries']['forward']['inputs'],plan['entries']['forward']['outputs']
    if inputs!=['x','state'] or outputs!=['y','finalstate']:raise ValueError('stateful add plan ABI differs')
    fixtures = []
    for name,(word,state),torch_expected in integer_add_inputs():
        value = word[:,None].contiguous()
        prefix,next_state = evaluate_integer_chunk(value,state)
        if not bool(exact_mask(prefix[:,0].contiguous(),torch_expected).all()):
            raise AssertionError('independent Torch FP32 prefix oracle differs')
        fixtures.append((name,(value,state),prefix,next_state))
    attempts = []
    def forbidden(*args,**kwargs):
        attempts.append('compile_source');raise AssertionError('run phase must never compile')
    compiler.compile_source = forbidden
    set_cpu_fallback(False)
    if get_cpu_fallback() is not False:raise ValueError('CPU fallback must stay disabled')
    rows,events = [],[]
    for reload in range(2):
        with GraphFXB(root/'model.fxb') as runtime,Profiler(str(root/f'trace-{reload}.json')):
            for name,pair,expected,state_expected in fixtures:
                actual,state_actual = runtime.predict(pair)
                if actual.dtype!=torch.float32 or state_actual.dtype!=torch.int32:
                    raise AssertionError('output dtypes differ')
                prefix_mismatch = int((~exact_mask(actual,expected)).sum())
                state_mismatch = int((state_actual!=state_expected).sum())
                rows.append({'case':name,'reload':reload,'prefix_mismatches':prefix_mismatch,
                             'state_mismatches':state_mismatch,'prefix_elements':expected.numel(),
                             'state_elements':state_expected.numel()})
                torch.save({'inputs':pair,'expected_prefix':expected,'expected_state':state_expected,
                            'actual_prefix':actual,'actual_state':state_actual},root/f'{reload}-{name}.pt')
        events += json.loads((root/f'trace-{reload}.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(plan,events)
    cpu = sum(event.get('name')=='run_by_cpu' for event in events)
    tasks = sum('::Task::execution_plan::' in event.get('name','') for event in events)
    expected_graphs = coverage['expected_compute_graphs']
    passed = (all(not row['prefix_mismatches'] and not row['state_mismatches'] for row in rows)
              and coverage['npu_confirmed_graphs']==expected_graphs and coverage['unknown_graphs']==0
              and expected_graphs>0 and tasks>0 and cpu==0 and not attempts and get_cpu_fallback() is False)
    return {'schema':'prefix-stateful-stages-npu.v1','status':'passed_exact' if passed else 'unresolved',
            'calls':len(rows),'fresh_loads':2,'cases':rows,'steps':prepared['steps'],
            'npu_tasks':tasks,'cpu_routes':cpu,'compiler_attempts':attempts,'coverage':coverage,
            'cpu_fallback_enabled':get_cpu_fallback(),'registration':False,'whole_model':False,
            'source_sha256':prepared['source_sha256'],
            'scope':'six generated valid-state edgecases; FP32prefix NaN-by-class and all I32state bits exact; intermediates device resident'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=('prepare','run'),required=True)
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS']='1'
    torch.set_num_threads(2)
    target = args.out/(args.phase+'-summary.json')
    if target.exists():raise FileExistsError(target)
    try:report = (prepare if args.phase=='prepare' else run)(args.out)
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/(args.phase+'-failure.txt')).write_text(traceback.format_exc())
        report = {'status':args.phase+'_failed','error_type':type(exc).__name__,'error':str(exc)[-2200:],
                  'registration':False}
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
