"""Software-FP64 integer prefix candidate; CPU compile and NPU run are separate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch

from tests.hardware.probe_prefix_scan_accuracy import (oracle_cases,exact_mask,
                                                      serial_integer_fp64,adversarial_finite_streams)


def spec(width):
    return {'shape':[16,width],'stride':[width,1],'dtype':'float32'}


def values(width):
    for name,value in oracle_cases():
        value = value.reshape(16,64)[:,:width].contiguous()
        if name in ('future_nan','future_inf','opposite_infinities'):
            value = torch.ones((16,width))
            if name == 'future_nan':value[:,-1] = float('nan')
            elif name == 'future_inf':value[:,-1] = float('inf')
            else:value[:,1],value[:,-1] = float('inf'),-float('inf')
        if name == 'zeros_and_subnormals':
            pattern = torch.tensor([0,-2147483648,1,-2147483647,8388607,-2139095041,
                                    8388608,-2139095040],dtype=torch.int32)
            value = torch.stack([pattern.roll(i)[:width] for i in range(16)]).view(torch.float32)
        yield name,value
    yield 'constructed_fp64_state',adversarial_finite_streams(16)[:,:width].contiguous()


def check_fp64_states(value):
    """Compare every private limb state with actual serial CPU binary64 bits."""
    from tplmachine.fp64_scan_integer import integer_add_graph
    graph,outputs = integer_add_graph()
    rows = value.reshape(-1,value.shape[-1])
    words = rows.view(torch.int32).long()
    state = [torch.zeros(rows.shape[0],dtype=torch.int64) for _ in range(5)]
    reference = torch.zeros(rows.shape[0],dtype=torch.float64)
    for i in range(rows.shape[1]):
        result = graph.evaluate(dict(zip(('word','hi','lo','exponent','sign','special'),[words[:,i]]+state)),outputs)
        state = list(result[:5])
        reference = reference+rows[:,i].double()
        bits = reference.view(torch.int64)
        exponent = (bits >> 52) & 2047
        fraction = bits & ((1 << 52)-1)
        sign = (bits < 0).long()
        special = torch.where(exponent == 2047,torch.where(fraction != 0,3,sign+1),0)
        if not bool((state[4] == special).all()):raise AssertionError('FP64 special-state bits differ')
        finite = (exponent != 2047) & (reference != 0)
        significand = (fraction | (1 << 52)) << 3
        expected = [significand >> 28,significand & ((1 << 28)-1),exponent-1023,sign]
        for actual,target in zip(state[:4],expected):
            if not bool((actual[finite] == target[finite]).all()):raise AssertionError('FP64 internal state bits differ')
        zero = reference == 0
        for actual in state[:4]:
            if not bool((actual[zero] == 0).all()):raise AssertionError('zero FP64 state differs')
    return rows.shape[0]*rows.shape[1]


def cpu_proof(root,width):
    from tplmachine.fp64_scan_integer import evaluate_integer_scan,integer_add_graph,build_integer_prefix_scan
    rows = []
    for name,value in values(width):
        expected = torch.cumsum(value,-1)
        if not exact_mask(serial_integer_fp64(value),expected).all():raise AssertionError('abstract FP64 proof differs')
        actual = evaluate_integer_scan(value)
        count = int((~exact_mask(actual,expected)).sum())
        rows.append({'case':name,'mismatches':count,
                     'input_sha256':hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()})
        if count:raise AssertionError(rows[-1])
    generator = torch.Generator().manual_seed(19073)
    raw = torch.randint(-(1 << 31),1 << 31,(2048,64),generator=generator,dtype=torch.int64)
    raw = torch.where(((raw >> 23) & 255) == 255,raw ^ (1 << 23),raw)
    value = raw.int().view(torch.float32)
    stress = int((~exact_mask(evaluate_integer_scan(value),torch.cumsum(value,-1))).sum())
    if stress:raise AssertionError('generated finite stream proof differs')
    adversarial = adversarial_finite_streams()
    difficult = int((~exact_mask(evaluate_integer_scan(adversarial),torch.cumsum(adversarial,-1))).sum())
    if difficult:raise AssertionError('constructed53bit cancellation proof differs')
    fp64_states = check_fp64_states(value[:256])+check_fp64_states(adversarial[:256])
    program = build_integer_prefix_scan(spec(width),{'dim':1})
    return {'schema':'software-fp64-scan-cpu.v1','status':'passed','torch_version':torch.__version__,
            'shape':[16,width],'cases':rows,'random_streams':2048,'prefixes_per_stream':64,
            'random_mismatches':stress,'integer_add_dag_nodes':len(integer_add_graph()[0].nodes),
            'adversarial_streams':2048,'adversarial_mismatches':difficult,
            'internal_fp64_states_checked':fp64_states,'internal_fp64_state_mismatches':0,
            'source_bytes':len(program.dsl.encode()),'source_sha256':hashlib.sha256(program.dsl.encode()).hexdigest(),
            'intermediate_guard':'every evaluated node within signed I32; nonnegative28-bit limbs',
            'npu_execution':'not_run','default_registration':False}


def compile_candidate(root,width):
    from tplmachine.fp64_scan_integer import build_integer_prefix_scan
    from tplmachine.tcl_compiler import compile_source
    from tests.hardware.probe_prefix_sum_candidate import package
    root.mkdir(parents=True,exist_ok=False)
    proof = cpu_proof(root,width)
    (root/'cpu-summary.json').write_text(json.dumps(proof,indent=2)+'\n')
    program = build_integer_prefix_scan(spec(width),{'dim':1})
    (root/'source.tc').write_text(program.dsl)
    contract = {'inputs':[dict(spec(width),name='x',kind='user_input',user_index=0)],
                'outputs':[dict(spec(width),name='y')],
                'source_identity':{'kind':'experimental-software-fp64-prefix-scan','dim':1,
                                   'state':'positive28bit I32 limbs;53bit RNE per add',
                                   'output':'FP32 RNE per prefix','no_runtime_float_arithmetic':True}}
    start = time.monotonic()
    record = compile_source(program.dsl,contract,artifact_root=root/'artifacts').contract
    (root/'record.json').write_text(json.dumps(record,indent=2)+'\n')
    package(record,root)
    return {'schema':'software-fp64-scan-compile.v1','status':'compiled_official_loader_verified',
            'shape':[16,width],'elapsed_s':time.monotonic()-start,'edf_sha256':record['edf_sha256'],
            'source_sha256':proof['source_sha256'],'source_bytes':proof['source_bytes'],
            'npu_execution':'not_run','default_registration':False,'abi':record['abi']}


def run_candidate(root,width):
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.fp64_scan_integer import build_integer_prefix_scan
    from tests.hardware.probe_prefix_sum_candidate import package
    record = json.loads((root/'record.json').read_text())
    if record['graph_metadata'] != build_integer_prefix_scan(spec(width),{'dim':1}).dsl:
        raise ValueError('immutable source differs')
    # Packaging performs no compiler or model computation.
    package_root = root/'replay-package'
    package_root.mkdir(exist_ok=False)
    plan = package(record,package_root)
    cases = list(values(width));references = [torch.cumsum(x,-1) for _,x in cases]
    set_cpu_fallback(False)
    if get_cpu_fallback() is not False:raise ValueError('CPU fallback must be disabled')
    results,events = [],[]
    for reload in range(2):
        with GraphFXB(root/'replay-package/model.fxb') as runtime,Profiler(str(root/f'trace-{reload}.json')):
            for (name,value),expected in zip(cases,references):
                actual, = runtime.predict((value,))
                mismatch = int((~exact_mask(actual,expected)).sum())
                results.append({'case':name,'reload':reload,'mismatches':mismatch})
                torch.save({'input':value,'expected':expected,'actual':actual},root/f'{reload}-{name}.pt')
        events += json.loads((root/f'trace-{reload}.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(plan,events)
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    tasks = sum('::Task::execution_plan::' in e.get('name','') for e in events)
    passed = (all(r['mismatches']==0 for r in results) and tasks>0 and cpu==0
              and coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0)
    return {'schema':'software-fp64-scan-npu.v1','status':'passed_exact' if passed else 'unresolved',
            'shape':[16,width],'cases':results,'fresh_loads':2,'calls':len(results),'npu_tasks':tasks,
            'cpu_routes':cpu,'coverage':coverage,'cpu_fallback_enabled':get_cpu_fallback(),
            'compilation':'not_run','default_registration':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=('compile','run'),required=True)
    parser.add_argument('--width',choices=(3,4),type=int,default=4)
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ.setdefault('RAYON_NUM_THREADS','2')
    torch.set_num_threads(2)
    result_path = args.out/(args.phase+'-summary.json')
    if result_path.exists():raise FileExistsError(result_path)
    try:report = (compile_candidate if args.phase=='compile' else run_candidate)(args.out,args.width)
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/(args.phase+'-failure.txt')).write_text(traceback.format_exc())
        report = {'status':args.phase+'_failed','error_type':type(exc).__name__,'error':str(exc)[-2200:],
                  'default_registration':False}
    result_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
