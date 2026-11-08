"""Opt-in one-model improvement smoke: estimator corpus, tiny fit, NPU/EDF audits.

No download, SDK modification, kernel repair, production predictor update or deployment.
Run as a detached research.jobs job on an otherwise unoccupied SDK host.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from tplmachine.io import read_json, write_json, file_digest, InputError


def op_child(args):
    import torch
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import coverage
    from tplmachine.research.l2_rules import compare
    from tplmachine.research.watchdog import observe, memory_budget
    from fxbex.settings import npu_lock
    root=Path(args.output);task=read_json(root/'audit_task.json');m,k,n=task['shape']
    write_json(root/'npu_phase.json',{'stage':'resource_admission'})
    budget=memory_budget()
    if (m*k+k*n+m*n)*16 > budget['available_bytes']-budget['reserve_bytes']:
        raise InputError('representative probe exceeds effective host-memory budget')
    edf=Path(args.data_root)/'audits'/root.name/'probe.edf';edf.parent.mkdir(parents=True,exist_ok=False)
    write_json(root/'npu_phase.json',{'stage':'compile'})
    receipt=observe(['furiosa-tcc','--target-npu','renegade-8pe','--output',str(edf),task['source']],
                    root/'probe_compile.log',timeout=180)
    if receipt['returncode']:
        raise InputError('compile: '+receipt.get('log_tail','see probe_compile.log'))
    ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
    torch.set_num_threads(4);torch.manual_seed(1937)
    lhs=torch.randn(m,k,dtype=torch.bfloat16);rhs=(torch.randn(k,n)/math.sqrt(k)).to(torch.bfloat16)
    reference=(lhs.double()@rhs.double()).to(torch.bfloat16)
    write_json(root/'npu_phase.json',{'stage':'npu_execution'})
    with npu_lock(),torch.inference_mode():
        start=time.monotonic();program=ft.Runnable(ft.ir.Runnable.from_serialized_edf(edf.read_bytes())).to('furiosa:0')
        x,w=lhs.to('furiosa:0'),rhs.to('furiosa:0');stream=ft.current_stream(torch.device('furiosa:0'));stream.synchronize()
        load_s=time.monotonic()-start
        def run():
            out=program(x,w);stream.synchronize();return out[0] if isinstance(out,(tuple,list)) else out
        with Profiler(str(root/'probe_trace.json')):actual=run()
        numerical=compare(actual,reference,{'atol':.02,'rtol':.02})
        events=read_json(root/'probe_trace.json')['traceEvents'];cov=coverage(events,1)
        cpu=sum('run_by_cpu' in e.get('name','') for e in events)
        for _ in range(10):run()
        times=[]
        for _ in range(30):
            start=time.monotonic_ns();run();times.append(time.monotonic_ns()-start)
        failure_stage='numerical' if not numerical['passed'] else ('cpu_fallback' if cpu else 'trace_evidence')
        result={'status':'passed' if numerical['passed'] and cov['unknown_graphs']==0 and cpu==0 else 'failed',
            'failure_stage':failure_stage if not numerical['passed'] or cov['unknown_graphs'] or cpu else None,
            'shape':task['shape'],'model':task['model'],'role':task['role'],'scope':'initialized single model-derived mm, not whole model',
            'numerical':numerical,'coverage':cov,'cpu_routes':cpu,'fusion':8,'mesh':'Single',
            'input_dtype':'bfloat16','accumulator_dtype':'float32','output_dtype':'bfloat16',
            'compile_s':receipt['wall_s'],'load_and_h2d_s':load_s,'resident_mean_ns':sum(times)/len(times),
            'samples_ns':times,'profiling_enabled_during_timing':False,'device_cycles':None,
            'tcl_sha256':file_digest(task['source']),'edf_sha256':file_digest(edf),
            'selector_label_eligible':False,'reason':'standalone audit; not full measured-plan admission record'}
        write_json(root/'npu_audit.json',result)
    return 0 if result['status']=='passed' else 2


def profile_child(args):
    # Profilers are mutually exclusive; env must be set before the SDK import.
    root=Path(args.output)
    os.environ['EDF_PROFILER_OUTPUT_PATH']=str(root/'edf_profile.csv')
    os.environ['TUC_PROFILE_LEVEL']='info'
    os.environ.pop('FURIOSA_PROFILER_OUTPUT_PATH',None)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from furiosa_llm import LLM,SamplingParams
    from furiosa_llm.metadata.config_types import SchedulerConfig
    from fxbex.settings import npu_lock
    weights=read_json(args.weights_record)
    result={'model':weights['model'],'calls':[]}
    with npu_lock():
        llm=LLM(weights['path'],fxb=args.fxb,devices='npu:2',max_model_len=512,
                scheduler_config=SchedulerConfig(profile_guided_decode_batching=False))
        try:
            for prompt in ('What is 2 + 2? Answer briefly.','Name a primary color.','Reply with the word hello.'):
                start=time.monotonic();out=llm.generate(prompt,SamplingParams(max_tokens=8,temperature=0))
                outputs=out if isinstance(out,list) else [out]
                result['calls'].append({'elapsed_s':time.monotonic()-start,
                    'text':[item.outputs[0].text for item in outputs]})
        finally:llm.shutdown()
    write_json(root/'native_calls.json',result)
    return 0


def run(args):
    from tplmachine.research.improvement_model import run as improve, generate
    from tplmachine.research.watchdog import observe
    from tplmachine.improvement import Workspace
    weights=read_json(args.weights_record);config=Path(weights['path'])/'config.json'
    root=Path(args.output).resolve()
    result=improve(config,weights['model'],args.data_root,root,
                   rows=[1,2,4,8,16,32,64,128,256,512,1024,2048],train=True)
    tasks=generate(config,weights['model'],args.data_root,[1])
    task=min(tasks,key=lambda t:t['shape'][1]*t['shape'][2]);write_json(root/'audit_task.json',task)
    common=['--output',str(root),'--data-root',args.data_root,'--weights-record',args.weights_record,'--fxb',args.fxb]
    # All estimator work and surrogate training have returned before NPU windows.
    for mode,python in [('op-child',sys.executable),('profile-child',args.native_python)]:
        command=[python,str(Path(__file__).resolve()),'--mode',mode,*common]
        receipt=observe(command,root/(mode+'.log'),timeout=300)
        result[mode]=receipt
        if receipt['returncode']:
            audit=read_json(root/'npu_audit.json') if (root/'npu_audit.json').exists() else {}
            phase=read_json(root/'npu_phase.json') if (root/'npu_phase.json').exists() else {}
            stage=(audit.get('failure_stage') or phase.get('stage','npu_execution')) if mode=='op-child' else 'tool_profile'
            work=Workspace(args.data_root)
            try:
                work.issue({'stage':stage,
                    'message':receipt.get('log_tail','child failed'),'sample_key':file_digest(task['source']),
                    'context':task,'operator':task['operator'],'dtype':task['dtype'],
                    'reproduce':command,'tool_scope':file_digest(Path(__file__))})
                work.report(root/'post-audit')
            finally:work.close()
            result['status']='failed';write_json(root/'summary.json',result);return 2
    return finalize(args,result,weights)


def finalize(args,result,weights):
    from tplmachine.improvement import Workspace
    root=Path(args.output)
    audit=read_json(root/'npu_audit.json');task=read_json(root/'audit_task.json')
    if file_digest(task['source'])!=audit['tcl_sha256']:
        raise InputError('retained audited TCL hash changed')
    for name in ('op-child','profile-child'):
        receipt=read_json(root/(name+'.exit.json'))
        if receipt['returncode']!=0:raise InputError('cannot finalize failed child: '+name)
        result[name]=receipt
    work=Workspace(args.data_root)
    try:
        surrogate=result.get('surrogate',{})
        if surrogate.get('status')=='retain_constant':
            work.issue({'stage':'surrogate_validation','message':'surrogate did not beat constant baseline on shape-disjoint validation',
                'sample_key':surrogate['data_sha256'],'context':{'data_sha256':surrogate['data_sha256'],
                    'report':str(root/'models/compiler-estimate/model.json')},'tool_scope':surrogate['scope_sha256']})
        result['edf_profile']=work.ingest_profile(root/'edf_profile.csv',{'model':weights['model'],
            'fxb_sha256':file_digest(args.fxb),'profiler':'EDF_PROFILER_OUTPUT_PATH',
            'scope':'three prompts; startup not separately timestamped'})
        result['feedback']=work.report(root/'post-audit')
    finally:work.close()
    result['npu_audit']=read_json(root/'npu_audit.json')
    result['native_call_count']=len(read_json(root/'native_calls.json')['calls'])
    result['tool_collection_npu_calls']=result.pop('npu_calls',0)
    result['npu_audit_jobs']=2
    result['status']='passed' if result['npu_audit']['status']=='passed' and result['edf_profile']['observations']>0 else 'failed'
    write_json(root/'summary.json',result)
    print(json.dumps({k:result[k] for k in ('status','model','estimated','new_tool_calls','reused_evaluations','native_call_count')}),flush=True)
    return 0 if result['status']=='passed' else 2


def summarize(args):
    # Resume after an adapter-only failure using retained child receipts, not NPU reruns.
    root=Path(args.output);old=read_json(root/'summary.json')
    if old.get('status')=='passed':raise InputError('completed evidence is immutable; choose a separate report')
    write_json(root/'pre-finalize-summary.json',old)
    old['new_npu_jobs_in_finalize']=0
    old['recovered_failures']=[{'cause':'headerless EDF CSV differs from documented old schema',
        'owner':'TCLMachine','resolution':'strict adapter for observed ClusterId/name/cycle rows',
        'retained_failure':str(root/'all-failure.json')}]
    return finalize(args,old,read_json(args.weights_record))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['all','op-child','profile-child','summarize'],default='all')
    parser.add_argument('--weights-record',required=True);parser.add_argument('--fxb',required=True)
    parser.add_argument('--data-root',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--native-python',default='/root/miniconda3/envs/furiosa02/bin/python')
    args=parser.parse_args()
    try:return {'all':run,'op-child':op_child,'profile-child':profile_child,'summarize':summarize}[args.mode](args)
    except Exception as exc:
        root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        write_json(root/(args.mode+'-failure.json'),{'error':type(exc).__name__,'message':str(exc)[:1500],
                   'traceback':traceback.format_exc()[-4000:]})
        raise


if __name__=='__main__':raise SystemExit(main())
