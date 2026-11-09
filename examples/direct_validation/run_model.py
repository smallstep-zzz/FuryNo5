"""One isolated model trial. Timings include input H2D and completed output D2H."""
import argparse, json, os, resource, statistics, time, traceback
from pathlib import Path
os.environ.setdefault('RAYON_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ['FURIOSA_TORCH_PROFILE']='trace'
import torch
import tclmachine
p=argparse.ArgumentParser();p.add_argument('model',choices=['linear-control','minilm','lfm2','qwen35','deit','resnet18']);p.add_argument('--out',required=True);p.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16');p.add_argument('--ready-fd',type=int);p.add_argument('--admit-fd',type=int);p.add_argument('--spatial-conv',action='store_true');p.add_argument('--partition-size',type=int,default=0);p.add_argument('--fold-bn',action='store_true');p.add_argument('--all-activation-casts',action='store_true');a=p.parse_args()
root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
r={'model':a.model,'status':'running','phase':'load','cpu_model_fallback':False,'timings':{},'atol':.02,'rtol':.02,'npu_execution':'unknown','repeat_success':0,'repeat_requested':10}
start=time.perf_counter(); prepared=None

def phase(name):
 r['phase']=name;(root/'progress.json').write_text(json.dumps(r,indent=2));print(name,flush=True)

def compare(x,y):
 x,y=x.float(),y.float();return {'mismatches':int((~torch.isclose(x,y,atol=.02,rtol=.02)).sum()),'elements':x.numel(),'max_abs':float((x-y).abs().max()),'rmse':float(((x-y)**2).mean().sqrt()),'cosine':float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))}
try:
 torch.set_num_threads(4);torch.manual_seed(42)
 if a.model=='linear-control':
  model=torch.nn.Linear(128,64).eval();args=(torch.randn(16,128),);alt=(torch.randn(16,128),);tokenizer=None
 elif a.model in ('deit','resnet18'):
  from transformers import AutoModelForImageClassification
  source=('/root/.cache/huggingface/hub/models--facebook--deit-tiny-patch16-224/snapshots/b3428f18dcc7b543470d07f14b4a4157815d1880' if a.model=='deit' else '/root/.cache/huggingface/hub/models--microsoft--resnet-18/snapshots/65a5785d9156231087c481e0c7dd33a5ff6f7e3e')
  r.update(source_model='facebook/deit-tiny-patch16-224' if a.model=='deit' else 'microsoft/resnet-18',revision=Path(source).name)
  original=AutoModelForImageClassification.from_pretrained(source,local_files_only=True,**({'attn_implementation':'eager'} if a.model=='deit' else {})).eval()
  class Vision(torch.nn.Module):
   def __init__(self,m):super().__init__();self.m=m
   def forward(self,pixels):return self.m(pixel_values=pixels).logits.contiguous()
  model=Vision(original).eval();args=(torch.randn(1,3,224,224),);alt=(torch.randn(1,3,224,224),);tokenizer=None
  r['input_scope']='synthetic pixels; classification semantics not scored'
 else:
  from transformers import AutoModel,AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
  identity={'minilm':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),'lfm2':('LiquidAI/LFM2-350M','f37d3f5c8c5484bc01dad379a595cf4c68c4e70e'),'qwen35':('Qwen/Qwen3.5-0.8B','2fc06364715b967f1860aea9cf38778875588b17')}[a.model]
  source='/root/.cache/huggingface/hub/models--'+identity[0].replace('/','--')+'/snapshots/'+identity[1]
  r.update(source_model=identity[0],revision=identity[1]);tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
  if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
  factory=AutoModel if a.model=='minilm' else AutoModelForImageTextToText if a.model=='qwen35' else AutoModelForCausalLM
  original=factory.from_pretrained(source,local_files_only=True,attn_implementation='eager').eval()
  class Wrapped(torch.nn.Module):
   def __init__(self,m):super().__init__();self.m=m
   def forward(self,ids,mask,positions=None):
    if a.model=='minilm':
     bias=((1.0-mask[:,None,None,:].float())*torch.finfo(torch.float32).min).expand(-1,1,ids.shape[1],-1)
     y=self.m(input_ids=ids,attention_mask=bias).last_hidden_state
     pooled=(y*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
     return torch.nn.functional.normalize(pooled,p=2,dim=1).contiguous()
    kwargs={'position_ids':positions} if a.model in ('qwen35','lfm2') else {}
    return self.m(input_ids=ids,attention_mask=mask,use_cache=False,**kwargs).logits.contiguous()
  model=Wrapped(original).eval()
  def tokens(text):
   x=tokenizer(text,return_tensors='pt',padding='max_length',max_length=16,truncation=True)
   mask=x['attention_mask'].bfloat16() if a.model=='lfm2' else x['attention_mask'].int()
   values=(x['input_ids'].int(),mask)
   # Position IDs are exact integers here, represented in the rotary engine's FP32 dtype.
   return values+(torch.arange(values[0].shape[1],dtype=torch.float32).reshape(1,-1),) if a.model in ('qwen35','lfm2') else values
  args=tokens('The capital of France is');alt=tokens('The capital of Japan is')
 for v in model.parameters():v.requires_grad_(False)
 r['parameters']=sum(v.numel() for v in model.parameters());r['timings']['model_load_s']=time.perf_counter()-start
 with torch.no_grad():fp32=model(*args).detach()
 if a.fold_bn:
  count=0
  from torch.nn.utils.fusion import fuse_conv_bn_eval
  for module in list(model.modules()):
   conv=getattr(module,'convolution',None);norm=getattr(module,'normalization',None)
   if isinstance(conv,torch.nn.Conv2d) and isinstance(norm,torch.nn.BatchNorm2d):
    module.convolution=fuse_conv_bn_eval(conv,norm);module.normalization=torch.nn.Identity();count+=1
  if not count:raise RuntimeError('no eligible adjacent Conv/BatchNorm modules')
  model.requires_grad_(False)
  with torch.no_grad():folded=model(*args)
  r['batch_norm_folding']={'count':count,'max_abs':float((folded-fp32).abs().max()),'fp32_equivalent':bool(torch.allclose(folded,fp32,atol=1e-4,rtol=1e-4))}
  if not r['batch_norm_folding']['fp32_equivalent']:raise RuntimeError('BatchNorm folding changed original FP32 function')
 if a.model in ('qwen35','lfm2'):
  with torch.no_grad():native_ref=original(input_ids=args[0],attention_mask=args[1].int(),use_cache=False).logits
  r['position_adapter_vs_original_cpu']=compare(fp32,native_ref)
  if r['position_adapter_vs_original_cpu']['mismatches']:raise RuntimeError('position adapter changed CPU model output')
 if a.model=='minilm':
  with torch.no_grad():
   hidden=original(input_ids=args[0],attention_mask=args[1]).last_hidden_state
   pooled=(hidden*args[1].unsqueeze(-1)).sum(1)/args[1].sum(1,keepdim=True).clamp(min=1)
   native_ref=torch.nn.functional.normalize(pooled,p=2,dim=1)
  r['mask_adapter_vs_original_cpu']=compare(fp32,native_ref)
  if r['mask_adapter_vs_original_cpu']['mismatches']:raise RuntimeError('mask adapter changed original model output')
 r['compute_dtype']=a.dtype;dtype=getattr(torch,a.dtype)
 model=model.to(dtype);args=tuple(v.to(dtype) if v.is_floating_point() else v for v in args);alt=tuple(v.to(dtype) if v.is_floating_point() else v for v in alt)
 with torch.no_grad():reference=model(*args).detach();alternate=model(*alt).detach()
 r['input_shapes']=[list(v.shape) for v in args];r['output_shape']=list(reference.shape)
 phase('prepare')
 with torch.no_grad():prepared=tclmachine.prepare_model_direct(model,args,artifact_root='/root/TCLMachine_test/artifacts',defer_device=a.admit_fd is not None,spatial_convolutions=a.spatial_conv,partition_size=a.partition_size,cast_all_activations=a.all_activation_casts)
 r['preparation']=prepared.report
 if a.admit_fd is not None:
  phase('npu_queue_wait');os.write(a.ready_fd,b'1');os.close(a.ready_fd);wait=time.perf_counter()
  if os.read(a.admit_fd,1)!=b'1':raise RuntimeError('NPU coordinator closed admission')
  os.close(a.admit_fd);r['npu_queue_wait_s']=time.perf_counter()-wait
  phase('device_load');prepared.activate()
 import subprocess
 r['smi_loaded']=subprocess.check_output(['furiosa-smi','status'],text=True,timeout=10)
 phase('profiled_first_call')
 from furiosa.torch.profiler import Profiler
 with torch.no_grad(),Profiler(str(root/'trace.json')):
  t=time.perf_counter();actual=prepared(*args)[0];r['timings']['profiled_first_call_s']=time.perf_counter()-t
 r['smi_after_first_call']=subprocess.check_output(['furiosa-smi','status'],text=True,timeout=10)
 r['smi_processes']=subprocess.check_output(['furiosa-smi','ps'],text=True,timeout=10)
 events=json.loads((root/'trace.json').read_text()).get('traceEvents',[])
 tasks=[e for e in events if '::Task::' in e.get('name','') or e.get('name','').endswith('::Task')]
 cpu=[e for e in events if e.get('name')=='run_by_cpu'];r['trace']={'tasks':len(tasks),'cpu_routes':len(cpu)}
 r['npu_execution']='confirmed_isolated_model_call' if tasks and not cpu else 'unknown'
 r['numerical_compute']=compare(actual,reference);r['numerical_fp32']=compare(actual,fp32)
 phase('warm_repeats');times=[]
 with torch.no_grad():
  prepared(*args)
  for _ in range(10):
   t=time.perf_counter();y=prepared(*args)[0];times.append(time.perf_counter()-t)
   if not torch.equal(y,actual):raise RuntimeError('repeat output changed')
   r['repeat_success']+=1
  changed=prepared(*alt)[0]
 r['changed_input_numerical']=compare(changed,alternate)
 r['timings'].update(warm_samples_s=times,warm_median_s=statistics.median(times),warm_min_s=min(times),warm_max_s=max(times))
 if tokenizer is not None and a.model!='minilm':
  phase('decode');history='The capital of France is';generated=[]
  with torch.no_grad():
   for _ in range(4):
    values=tokens(history);logits=prepared(*values)[0];last=int(values[1].sum())-1;token=int(logits[0,last].argmax());generated.append(token);history=tokenizer.decode(values[0][0][values[1][0].bool()].tolist()+[token])
  r['text_example']={'prompt':'The capital of France is','text':tokenizer.decode(generated),'decode_steps':4,'algorithm':'fixed sequence16 full recompute; no KV cache','quality':'not_semantically_scored'}
 r['status']='passed' if r['npu_execution'].startswith('confirmed') and r['numerical_compute']['mismatches']==0 and r['changed_input_numerical']['mismatches']==0 else 'acceptance_failed'
except BaseException as e:
 text=str(e).split('compile error:')[-1]
 r['status']='failed';r['error']=type(e).__name__+': '+text[:1800]+(' ... '+text[-1000:] if len(text)>1800 else '');traceback.print_exc()
finally:
 if prepared is not None:prepared.close()
 r['total_s']=time.perf_counter()-start;r['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 (root/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)

raise SystemExit(0 if r["status"]=="passed" else 1)
