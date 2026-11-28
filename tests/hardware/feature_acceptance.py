"""Shared small-feature acceptance: CPU oracle outside profiling, serial NPU calls."""
import json,os,time,traceback
from pathlib import Path

def run_cases(cases,out,*,repeats=5,compile_workers=4):
 import torch
 from fxbx import GraphFXB
 from furiosa.torch.config import get_cpu_fallback
 from furiosa.torch.profiler import Profiler
 from tplmachine.execution_plan import export_model
 from tplmachine.evidence import execution_plan_coverage
 out=Path(out);out.mkdir(parents=True,exist_ok=False);os.environ['FXBX_TRACE_STEPS']='1'
 torch.set_num_threads(2);rows=[]
 for case in cases:
  root=out/case['name'];root.mkdir();r={'case':case['name'],'status':'failed','phase':'compile','tolerance':case['tolerance'],'evidence_root':str(out)};begin=time.perf_counter()
  try:
   model=case['model'].eval().requires_grad_(False);args=case['inputs']
   built=export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=compile_workers,
       **case.get('export_options', {}))
   r['compile_and_package_s']=time.perf_counter()-begin
   variants=case.get('variants',[tuple(x+i*.03125 for x in args) for i in range(repeats)])
   assert len(variants)>=repeats
   # No CPU oracle operations inside the actual runtime trace scope.
   with torch.no_grad():
    writeback=case.get('writeback_input')
    expected=[model(*(value.clone() for value in v)) if writeback is not None else model(*v) for v in variants]
    bit_reference=case.get('bit_reference')
    expected_words=[bit_reference(*v) for v in variants] if bit_reference else None
   r['phase']='load';start=time.perf_counter();maximum=0.;times=[]
   weights=dict(model.named_parameters(remove_duplicate=False))|dict(model.named_buffers(remove_duplicate=False))
   with GraphFXB(root/'model.fxb',weights=weights) as run:
    assert get_cpu_fallback() is False
    r['load_s']=time.perf_counter()-start;r['phase']='execute'
    with Profiler(str(root/'trace.json')):
     for values in variants:
      start=time.perf_counter();actual=run.predict(values);times.append(time.perf_counter()-start)
      target=expected[len(times)-1];target=target if isinstance(target,(tuple,list)) else (target,)
      assert len(actual)==len(target)
      for a,b in zip(actual,target):
       if writeback is not None:assert a is values[writeback], 'Returned tensor does not own the requested output storage'
       if not isinstance(b,torch.Tensor):
        assert type(a) is type(b) and a==b,'Python scalar output differs'
        continue
       torch.testing.assert_close(a,b,**case['tolerance'],equal_nan=True)
       if case.get('exact_layout'):
        assert (a.stride(),a.storage_offset())==(b.stride(),b.storage_offset()),'Output layout differs'
       if case.get('signed_zero'):
        zeros = (b == 0) & (a == 0)
        assert torch.equal(torch.signbit(a[zeros]), torch.signbit(b[zeros])), 'Zero sign differs'
       if case.get('subnormal_identity'):
        x=values[0]
        tiny=x.abs()<torch.finfo(x.dtype).tiny
        assert torch.equal(a[tiny],x[tiny]), 'Tiny outputs must preserve their input values'
        assert torch.equal(torch.signbit(a[tiny]),torch.signbit(x[tiny])), 'Tiny sign differs'
       if expected_words is not None:
        word = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[b.dtype]
        assert torch.equal(a.contiguous().view(word), expected_words[len(times)-1]), 'Payload bits differ'
       error=((a-b) if b.is_complex() else a.float()-b.float()).abs();finite=error[torch.isfinite(error)]
       if finite.numel():maximum=max(maximum,finite.max().item())
    if 'invalid_inputs' in case:
     from fxbex.execution_fxb import ExecutionPlanError
     for values in case['invalid_inputs']:
      try:run.predict(values)
      except ExecutionPlanError as error:assert 'value_range' in str(error), str(error)
      else:raise AssertionError('lookup accepted an out-of-range index')
     r['out_of_range_rejected']=len(case['invalid_inputs'])
    if case.get('normal_replay'):
     try:
      os.environ.pop('FXBX_TRACE_STEPS',None)
      actual=run.predict(variants[-1])
      target=expected[-1] if isinstance(expected[-1],(tuple,list)) else (expected[-1],)
      torch.testing.assert_close(actual,target,**case['tolerance'],equal_nan=True)
     finally:
      os.environ['FXBX_TRACE_STEPS']='1'
   r['phase']='audit';events=json.loads((root/'trace.json').read_text())['traceEvents']
   coverage=execution_plan_coverage(json.loads(Path(built['plan']).read_text()),events)
   cpu_routes=sum(e.get('name')=='run_by_cpu' for e in events)
   assert coverage['expected_compute_graphs']>0 and coverage['unknown_graphs']==0 and cpu_routes==0
   if case.get('guard_target'):
    changed=dict(weights);target=case['guard_target'];changed[target]=changed[target]+1
    try:
     with GraphFXB(root/'model.fxb',weights=changed):pass
    except Exception as error:
     assert 'Frozen buffer hash mismatch' in str(error),str(error)
    else:raise AssertionError('changed specialized buffer was accepted')
    r['changed_buffer_rejected']=True
   r.update(status='passed',phase='complete',repeats=len(variants),coverage=coverage,cpu_routes=cpu_routes,max_abs_error=maximum,profiled_call_s=times)
  except Exception as exc:
   r.update(error_type=type(exc).__name__,error=str(exc)[-1800:]);(root/'failure.txt').write_text(traceback.format_exc())
  r['wall_s']=time.perf_counter()-begin;rows.append(r)
  (out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
 return rows
