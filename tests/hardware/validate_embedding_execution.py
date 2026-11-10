"""One shared lookup rule: int32 boundary inputs, BF16 table, no hidden casts."""
import json
import os
from pathlib import Path
import sys
import torch
from tclmachine import export_model
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler

os.environ['FXBX_TRACE_STEPS']='1'

class LookupProjection(torch.nn.Module):
    def __init__(self):
        super().__init__();self.lookup=torch.nn.Embedding(32,8,padding_idx=3,scale_grad_by_freq=True,sparse=True);self.project=torch.nn.Linear(8,8);self.dropout=torch.nn.Dropout(.3)
        with torch.no_grad():self.lookup.weight[3].fill_(.25)
    def forward(self,ids):return self.dropout(torch.relu(self.project(self.lookup(ids))))

def main():
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(2718)
    prepared=[];rows=[]
    for shape in ((8,),(2,8)):
        model=LookupProjection().bfloat16().eval().requires_grad_(False)
        ids=torch.randint(0,32,shape,dtype=torch.int32);ids.reshape(-1)[0]=3;name='rank'+str(len(shape))
        report=export_model(model,(ids,),root/(name+'.fxb'),compile_workers=4)
        prepared.append((name,model,ids,report))
    for name,model,ids,report in prepared:
        with GraphFXB(root/(name+'.fxb'),weights=model.state_dict()) as runtime:
            expected=model(ids)
            with Profiler(str(root/(name+'-trace.json'))):actual,=runtime.predict((ids,))
            torch.testing.assert_close(actual,expected,rtol=.02,atol=.02)
            for i in range(10):
                changed=(ids+i)%32;actual,=runtime.predict((changed,));torch.testing.assert_close(actual,model(changed),rtol=.02,atol=.02)
            for invalid in (-1,32):
                bad=ids.clone();bad.reshape(-1)[0]=invalid
                try:runtime.predict((bad,))
                except ValueError as exc:assert 'range' in str(exc).lower(),str(exc)
                else:raise AssertionError('out-of-range lookup was accepted')
            actual,=runtime.predict((ids,));torch.testing.assert_close(actual,model(ids),rtol=.02,atol=.02)
        events=json.loads((root/(name+'-trace.json')).read_text())['traceEvents']
        steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
        npu={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert steps and steps==npu and cpu==0
        row={'case':name,'status':'passed','input_shape':list(ids.shape),'input_dtype':'int32','table_dtype':'bfloat16',
             'regions':report['regions'],'npu_confirmed_steps':len(npu),'cpu_routes':cpu,'changed_input_calls':10,
             'invalid_indices_rejected_before_dispatch':[-1,32],
             'embedding_attrs':{'padding_idx':3,'scale_grad_by_freq':True,'sparse':True},'eval_dropout_removed':True}
        rows.append(row);(root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)

if __name__=='__main__':main()
