import unittest
from tplmachine.research import l2_rules
from tplmachine.research.rules import SchedulePlan

class L2RulesTests(unittest.TestCase):
 def mlp(self,rows=8,dtype='bfloat16'):
  import torch,math
  torch.manual_seed(2);kind=getattr(torch,dtype);k,n=16,32
  args=(torch.randn(rows,k,dtype=kind),torch.randn(n,k,dtype=kind)/math.sqrt(k),torch.randn(n,k,dtype=kind)/math.sqrt(k),torch.randn(k,n,dtype=kind)/math.sqrt(n))
  c={'family':'gated_mlp','state':'stateless','attributes':{'rows':rows,'hidden':k,'intermediate':n,'activation':'silu'},'precision':{'atol':.02,'rtol':.02},'inputs':[{'shape':list(v.shape),'dtype':dtype,'stride':list(v.stride())} for v in args],'outputs':[{'shape':[rows,k],'dtype':dtype}]}
  return c,args
 def cnn(self,bias=True,dtype='bfloat16',eps=1e-5):
  import torch
  torch.manual_seed(1);kind=getattr(torch,dtype);x=torch.randn(1,4,8,8,dtype=kind);w=torch.randn(8,4,3,3,dtype=kind)/6
  args=[x,w]+([torch.randn(8,dtype=kind)/4] if bias else [])+[torch.randn(8,dtype=kind)/3,torch.rand(8,dtype=kind)+.25,torch.randn(8,dtype=kind),torch.randn(8,dtype=kind)/3]
  c={'family':'conv_bn_relu','state':'stateless','attributes':{'in_channels':4,'out_channels':8,'kernel':3,'stride':1,'padding':1,'groups':1,'bias':bias,'eps':eps,'training':False,'running_statistics':True},'precision':{'atol':.02,'rtol':.02},'inputs':[{'shape':list(v.shape),'dtype':dtype,'stride':list(v.stride())} for v in args],'outputs':[{'shape':[1,8,8,8],'dtype':dtype}]}
  return c,tuple(args)
 def test_gated_full_block_packing_partitions_rows(self):
  for rows in (1,8,64):
   c,args=self.mlp(rows);oracle,nodes=l2_rules.oracle(c,args)
   for p in l2_rules.propose(c):
    actual=l2_rules.validate(c,p,args,oracle)
    self.assertEqual(len(l2_rules.stages(c,p)),l2_rules.features(c,p)['graph_submission_count'])
   self.assertEqual(set(nodes),{'g','u','p','y'})
 def test_conv_bn_bias_epsilon_and_input_immutability(self):
  import torch
  for bias in (False,True):
   for eps in (1e-5,1e-3):
    c,args=self.cnn(bias,eps=eps);saved=[v.clone() for v in args];oracle,_=l2_rules.oracle(c,args)
    for p in l2_rules.propose(c):l2_rules.validate(c,p,args,oracle)
    for a,b in zip(args,saved):torch.testing.assert_close(a,b)
 def test_training_and_activation_changes_rejected(self):
  c,args=self.cnn();c['attributes']['training']=True;self.assertFalse(l2_rules.supports(c)[0])
  c,args=self.mlp();c['attributes']['activation']='gelu';self.assertFalse(l2_rules.supports(c)[0])
  c,args=self.cnn();c['attributes']['residual']=True;self.assertFalse(l2_rules.supports(c)[0])
 def test_swapped_gate_order_is_not_equivalent(self):
  import torch
  c,args=self.mlp();expected,_=l2_rules.oracle(c,args);wrong,_=l2_rules.oracle(c,(args[0],args[2],args[1],args[3]))
  self.assertFalse(torch.allclose(expected,wrong,atol=.02,rtol=.02))

class L2LoaderTests(unittest.TestCase):
 def test_program_paths_and_resident_dag_execution(self):
  import torch,tempfile,types
  from pathlib import Path
  from tplmachine.research.l2_runtime import load
  class Runner:
   def __init__(self,name):self.name=name
   def to(self,device):return self
   def __call__(self,*args):
    if self.name=='gate':return [args[0]+args[1],args[0]-args[1]]
    if self.name=='act':return [args[0]*args[1]]
    return [args[0]*2]
  ft=types.SimpleNamespace(Runnable=Runner,ir=types.SimpleNamespace(Runnable=types.SimpleNamespace(deserialize=lambda b:b.decode())))
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)
   for name in ('gate','act','down'):(p/name).write_text(name)
   meta={'output':tmp,'execution_dag':[{'artifact':'gate','inputs':['i0','i1'],'outputs':['g','u']},{'artifact':'act','inputs':['g','u'],'outputs':['p']},{'artifact':'down','inputs':['p'],'outputs':['y']}]}
   calls=[];programs,run=load(meta,ft,[torch.tensor(1.),torch.tensor(3.)],lambda:calls.append('sync'))
   self.assertEqual(run().item(),-16);self.assertEqual(set(run(audit=True)),{'g','u','p','y'});self.assertEqual(len(calls),2)
 def test_bundle_hash_covers_wiring(self):
  import tempfile
  from pathlib import Path
  from tplmachine.research.l2_runtime import verify
  from tplmachine.io import file_digest,digest
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'candidate.runnable').write_text('code');files={'candidate.runnable':file_digest(p/'candidate.runnable')};dag=[{'artifact':'candidate.runnable','inputs':['i0'],'outputs':['y']}]
   m={'output':tmp,'artifact_files':files,'execution_dag':dag,'artifact_sha256':digest({'files':files,'dag':dag})}
   self.assertTrue(verify(m));m['execution_dag'][0]['inputs']=['wrong'];self.assertFalse(verify(m))

class ProfileRetryTests(unittest.TestCase):
 def test_retry_missing_trace_but_never_ignore_cpu(self):
  import tempfile,contextlib
  from pathlib import Path
  from tplmachine.io import write_json
  from tplmachine.research.l2_runtime import profile_execution
  for cpu in (False,True):
   with tempfile.TemporaryDirectory() as d:
    calls=[]
    @contextlib.contextmanager
    def profiler(path):
     yield
     events=([{'name':'run_by_cpu'}] if cpu else []) if not calls else [{'name':'npu2::Task','args':{'uid':'0'}}]
     write_json(path,{'traceEvents':events});calls.append(path)
    def execute(stage_observer):return stage_observer(0,lambda:'output')
    if cpu:
     from tplmachine.io import InputError
     with self.assertRaisesRegex(InputError,'CPU model route'):profile_execution(execute,Path(d),1,profiler)
     self.assertEqual(len(calls),1)
    else:
     actual,events,cov=profile_execution(execute,Path(d),1,profiler)
     self.assertEqual(actual,'output');self.assertEqual(len(calls),2);self.assertEqual(cov['unknown_graphs'],0)
 def test_missing_trace_stays_unknown(self):
  import tempfile,contextlib
  from tplmachine.io import write_json
  from tplmachine.research.l2_runtime import profile_execution
  with tempfile.TemporaryDirectory() as d:
   calls=[]
   @contextlib.contextmanager
   def profiler(path):
    yield
    write_json(path,{'traceEvents':[]});calls.append(path)
   def execute(stage_observer):return stage_observer(0,lambda:None)
   _,_,cov=profile_execution(execute,d,1,profiler)
   self.assertEqual(len(calls),3);self.assertEqual(cov['unknown_graphs'],1)

class NumericalDiagnosticsTests(unittest.TestCase):
 def test_first_divergence_and_fixed_tolerance(self):
  import torch
  c=l2_rules.compare(torch.tensor([1.,2.,3.]),torch.tensor([1.,2.,4.]),{'atol':1e-4,'rtol':1e-4})
  self.assertFalse(c['passed']);self.assertEqual(c['mismatches'],1);self.assertEqual(c['first_flat_index'],2);self.assertEqual(c['max_abs'],1.)

class StrictConvolutionTests(L2RulesTests):
 def test_fp32_patch_matmul_matches_grouped_strided_convolution(self):
  import torch
  for groups in (1,2):
   c,args=self.cnn(dtype='float32');args=list(args);c['attributes'].update(groups=groups,stride=2)
   args[1]=args[1][:,:4//groups].contiguous();c['precision']={'atol':1e-4,'rtol':1e-4}
   reference,_=l2_rules.oracle(c,args)
   for p in l2_rules.propose(c):l2_rules.validate(c,p,args,reference)
 def test_folded_coefficients_keep_fp32_and_output_contract(self):
  import torch
  c,args=self.cnn();p=SchedulePlan(fold_bn=True);runtime=l2_rules.runtime_args(c,p,args)
  self.assertEqual(runtime[0].dtype,torch.bfloat16);self.assertEqual(runtime[1].dtype,torch.float32)
  reference,_=l2_rules.oracle(c,args);l2_rules.validate(c,p,args,reference)
