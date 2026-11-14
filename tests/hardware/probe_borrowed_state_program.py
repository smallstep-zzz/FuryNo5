"""Named-call/shared-weight/request-state conformance, not a full KV attention model."""
import argparse,json,os,time
from pathlib import Path
import torch
from tplmachine.fxb_export.model_export import build_program
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler

os.environ['FXBX_TRACE_STEPS']='1'

class Prefill(torch.nn.Module):
    def __init__(self,core):super().__init__();self.core=core
    def forward(self,x,cache):
        y=self.core(x)+cache
        return y,y

class Decode(Prefill):
    def forward(self,x,cache):
        y=self.core(x).expand(4,8).contiguous()+cache
        return y,y

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(122)
    core=torch.nn.Linear(8,8).bfloat16().eval().requires_grad_(False)
    prefill,decode=Prefill(core),Decode(core);zero=torch.zeros(4,8,dtype=torch.bfloat16)
    x=torch.randn(4,8,dtype=torch.bfloat16);token=torch.randn(1,8,dtype=torch.bfloat16)
    def entry(model,value):return {'model':model,'example_inputs':(value,zero),'state_inputs':{1:'cache_slot'},'state_updates':{'cache_slot':1}}
    report=build_program({'prefill':entry(prefill,x),'decode':entry(decode,token)},a.out/'program.fxb',concurrency=4)
    checks=[];trace=a.out/'trace.json';ticks=[]
    with GraphFXB(a.out/'program.fxb',weights=prefill.state_dict(),max_request_states=2) as runtime:
        resident={k:id(v) for k,v in runtime.resident.items()}
        with runtime.new_state() as alice,runtime.new_state() as bob:
            expected={'alice':zero,'bob':zero}
            with Profiler(str(trace)):
                for who,state,value in [('alice',alice,x),('bob',bob,x+1)]:
                    actual,=runtime.run('prefill',(value,),state=state)
                    expected[who]=prefill(value,expected[who])[0]
                    torch.testing.assert_close(actual,expected[who],atol=.02,rtol=.02);checks.append(who+':prefill')
                for i in range(5):
                    for who,state,offset in [('alice',alice,0),('bob',bob,1)]:
                        value=token+offset+i*.03125
                        actual,=runtime.run('decode',(value,),state=state)
                        expected[who]=decode(value,expected[who])[0]
                        torch.testing.assert_close(actual,expected[who],atol=.02,rtol=.02);checks.append(who+':decode')
                        ticks.append(dict(state.last_timing))
                runtime.reset(state=alice)
                actual,=runtime.run('prefill',(x,),state=alice);torch.testing.assert_close(actual,prefill(x,zero)[0],atol=.02,rtol=.02)
                actual,=runtime.run('decode',(token,),state=bob);torch.testing.assert_close(actual,decode(token,expected['bob'])[0],atol=.02,rtol=.02)
            assert resident=={k:id(v) for k,v in runtime.resident.items()}
            assert all(t.device.type=='furiosa' for state in (alice,bob) for t in state._tensors.values())
    events=json.loads(trace.read_text())['traceEvents']
    names={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
    observed={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
    assert names and names==observed and not any(e.get('name')=='run_by_cpu' for e in events)
    result={'status':'passed','scope':'functional multi-entry tensor state; not paged KV/attention/full model',
            'entries':list(report['entries']),'shared_state_slots':report['shared_state_slots'],
            'unique_kernels':report['unique_kernels'],'interleaved_calls':len(checks)+2,'npu_confirmed_steps':len(names),
            'cpu_routes':0,'request_isolation':True,'independent_reset':True,'weights_reuploaded':False,
            'state_npu_resident':True,'queue_wait_excluded':all(t['scope'].endswith('queue wait excluded') for t in ticks),
            'artifact':str(a.out/'program.fxb')}
    (a.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
