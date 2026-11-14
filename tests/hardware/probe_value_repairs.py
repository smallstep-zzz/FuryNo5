"""Independent value-kernel compile/reload/NPU probes; failures do not stop peers."""
import argparse,json,os,time,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from tplmachine.fxb_export.execution_fxb import export_execution_plan
from furiosa.torch.profiler import Profiler
from tplmachine.value_kernels import compile_value
from tplmachine.edf_export import _tensor
os.environ['FXBX_TRACE_STEPS']='1'
os.environ.setdefault('RAYON_NUM_THREADS','5')


def reference(x,c,s):
    r=c.shape[-1];a=x[...,:r];b=x[...,r:]
    rotated=torch.cat((-a[...,r//2:],a[...,:r//2]),-1)
    return torch.cat((a*c.unsqueeze(1)+rotated*s.unsqueeze(1),b),-1)


def package(record,path):
    inputs=record['inputs'];output=record['outputs'][0]
    tensors={v['name']:{k:v[k] for k in ('shape','dtype','stride')}|{'kind':'user_input'} for v in inputs}
    tensors['y']={k:output[k] for k in ('shape','dtype','stride')}|{'kind':'intermediate'}
    plan={'schema':'tclmachine.execution-plan.v1','source_metadata':{'architecture':'PublicValueKernel'},
        'source_identity':record['source_identity'],'compatibility':record['compatibility'],
        'compiler_identity':record['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
        'tensors':tensors,'kernels':{'value':{k:record[k] for k in ('edf_path','edf_sha256','abi','expected_num_fusion')}},
        'entries':{'forward':{'inputs':[v['name'] for v in inputs],'outputs':['y'],'state_updates':{},
            'steps':[{'kernel':'value','inputs':[v['name'] for v in inputs],'outputs':['y']}]}}}
    export_execution_plan(plan,path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=('partial_rope','conv1d','iota'),default=['partial_rope','conv1d','iota']);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(87)
    cases=[]
    for h in (4,24):
        args=(torch.randn(1,h,8,256,dtype=torch.bfloat16),torch.randn(1,8,64,dtype=torch.bfloat16),torch.randn(1,8,64,dtype=torch.bfloat16))
        cases.append((f'rope_h{h}','partial_rope',args,{},reference))
    for length,stride,bias in ((9,1,True),(10,2,False),(9,2,True)):
        args=(torch.randn(1,2,length,dtype=torch.bfloat16),torch.randn(3,2,3,dtype=torch.bfloat16))
        if bias:args+= (torch.randn(3,dtype=torch.bfloat16),)
        attrs={'stride':stride,'padding':1,'dilation':1,'groups':1}
        def oracle(*v,stride=stride):return torch.nn.functional.conv1d(*v,stride=stride,padding=1)
        cases.append((f'conv_t{length}_s{stride}_b{int(bias)}','conv1d',args,attrs,oracle))
    for dtype in ('int32','int64'):
        cases.append((dtype+'_iota','iota',(),{'length':16,'dtype':dtype},lambda dtype=dtype:torch.arange(16,dtype=getattr(torch,dtype))))
    rows=[]
    for name,kind,args,attrs,oracle in cases:
        if kind not in a.kinds:continue
        root=a.out/name;root.mkdir();row={'case':name,'kind':kind,'status':'failed'}
        try:
            start=time.perf_counter();record=compile_value(kind,[_tensor(v,f'p{i}') for i,v in enumerate(args)],attrs,artifact_root=root/'artifacts')
            row['compile_s']=time.perf_counter()-start;package(record,root/'model.fxb')
            with GraphFXB(root/'model.fxb') as runtime:
                with Profiler(str(root/'trace.json')):actual,=runtime.predict(args)
                torch.testing.assert_close(actual,oracle(*args),atol=0,rtol=0)
                for i in range(5):
                    changed=tuple(v+(i+1)*.0625 for v in args)
                    actual,=runtime.predict(changed);torch.testing.assert_close(actual,oracle(*changed),atol=0,rtol=0)
            events=json.loads((root/'trace.json').read_text())['traceEvents']
            steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
            tasks={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
            assert steps and not any(e.get('name')=='run_by_cpu' for e in events)
            if kind=='iota':
                # A fixed inputless arange can be eliminated by the compiler.
                # Correct prepared constants are not evidence of NPU arithmetic.
                row.update(status='constant_preparation_verified',npu_confirmed_steps=len(tasks),
                    npu_compute='observed' if tasks else 'not_observed',
                    classification='static value preparation; not counted as an NPU compute graph')
            else:
                assert steps==tasks
                row.update(status='passed',npu_confirmed_steps=len(tasks))
            row.update(cpu_routes=0,bitwise_reference=True,repeats=5)
        except Exception as e:
            row.update(error_type=type(e).__name__,error=str(e)[-1600:]);(root/'failure.txt').write_text(traceback.format_exc())
        rows.append(row);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)


if __name__=='__main__':main()
