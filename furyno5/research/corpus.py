"""Real pretrained inference extraction, frozen model splits, targeted HF cache cleanup."""
import json,math,os,time,traceback
from pathlib import Path
from ..io import digest,write_json,file_digest,read_json,InputError

MODELS=[
 ('train','transformer','prajjwal1/bert-tiny'),('train','transformer','openai-community/gpt2'),
 ('train','cnn','microsoft/resnet-18'),('train','cnn','microsoft/resnet-50'),
 ('train','diffusion','google/ddpm-cifar10-32'),('train','diffusion','google/ddpm-celebahq-256'),
 ('validation','transformer','distilbert/distilbert-base-uncased'),('validation','cnn','microsoft/resnet-101'),
 ('validation','diffusion','google/ddpm-bedroom-256'),
 ('final_test','transformer','google/electra-small-discriminator'),('final_test','cnn','microsoft/resnet-34'),
 ('final_test','diffusion','stabilityai/sd-vae-ft-mse')]


def freeze(root,config):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);path=root/'corpus_manifest.json'
 manifest={'schema':'tplmachine.corpus.v2','models':[{'split':s,'structure':f,'repo':r} for s,f,r in MODELS],
           'seed':config.get('seed',19),'max_model_parameters':20_000_000_000,'max_model_download_bytes':1_500_000_000,
           'max_model_fixtures':config.get('max_model_fixtures',60),'inputs':{'text_lengths':[8,16,32,64,128],
           'cnn_sizes':[64,96,128,160,224],'diffusion_sizes':[16,32,48,64]},
           'policy':'splits fixed before weights; canonical duplicate contracts flagged separately; no weight training'}
 manifest['frozen_id']=digest(manifest)
 if path.exists() and read_json(path)!=manifest:raise InputError('frozen corpus configuration changed')
 if not path.exists():write_json(path,manifest)
 return manifest


def tensor_spec(t):
 return {'shape':list(t.shape),'dtype':str(t.dtype).removeprefix('torch.'),'stride':list(t.stride()),'storage_offset':0}


def family(module):
 import torch.nn as nn
 if isinstance(module,nn.Linear) or module.__class__.__name__=='Conv1D':return 'linear'
 if isinstance(module,nn.Conv2d) and module.padding_mode=='zeros':return 'conv2d'
 if isinstance(module,nn.LayerNorm):return 'layer_norm'
 if isinstance(module,nn.GroupNorm):return 'group_norm'
 if isinstance(module,nn.BatchNorm2d):return 'batch_norm'
 return None


def module_fixture(module,args,output):
 import torch
 f=family(module)
 if not f or not args or not isinstance(args[0],torch.Tensor) or not isinstance(output,torch.Tensor):return None
 x=args[0];a={};values=[x]
 if f=='linear':
  w=module.weight.T if module.__class__.__name__=='Conv1D' else module.weight
  a={'out_features':w.shape[0],'bias':module.bias is not None};values+=[w]
  if module.bias is not None:values.append(module.bias)
 elif f=='conv2d':
  a={k:list(getattr(module,k)) for k in ('kernel_size','stride','padding','dilation')}
  a.update(out_channels=module.out_channels,groups=module.groups,bias=module.bias is not None);values+=[module.weight]
  if module.bias is not None:values.append(module.bias)
 elif f in ('layer_norm','group_norm'):
  a={'eps':module.eps,'affine':module.weight is not None}
  a.update(normalized_shape=list(module.normalized_shape)) if f=='layer_norm' else a.update(num_groups=module.num_groups)
  if f=='layer_norm' and getattr(module.forward,'__func__',None) is not torch.nn.LayerNorm.forward:
   # A subclass may normalize channels or change the operation entirely.
   shape=tuple(module.normalized_shape);matches=[]
   def matches_output(value):
    return value.shape==output.shape and value.dtype==output.dtype and torch.equal(value,output)
   with torch.no_grad():
    if tuple(x.shape[-len(shape):])==shape:
     reference=torch.nn.functional.layer_norm(x,shape,module.weight,module.bias,module.eps)
     if matches_output(reference):matches.append({})
    if x.ndim>=3 and shape==(x.shape[1],):
     reference=torch.nn.functional.layer_norm(x.movedim(1,-1),shape,module.weight,module.bias,module.eps).movedim(-1,1)
     if matches_output(reference):matches.append({'normalized_axes':[1],'channel_axis':1})
   if len(matches)!=1:return None
   a.update(matches[0])
  if module.weight is not None:values.extend([module.weight,module.bias])
 else:
  if module.training or module.running_mean is None:return None
  a={'eps':module.eps,'affine':module.affine};values.extend([module.running_mean,module.running_var])
  if module.affine:values.extend([module.weight,module.bias])
 return f,a,values,output


def extract_one(item,root,manifest,*,save_full=True):
 import torch
 from huggingface_hub import HfApi
 root=Path(root);out=root/'models'/item['repo'].replace('/','--');out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return read_json(out/'complete.json')
 torch.set_num_threads(24);torch.manual_seed(manifest['seed']);repo=item['repo'];info=HfApi().model_info(repo,files_metadata=True)
 card=info.card_data.to_dict() if hasattr(info.card_data,'to_dict') else (info.card_data or {})
 license=card.get('license')
 if isinstance(license,list):license=license[0] if len(license)==1 else '+'.join(license)
 if license not in ('apache-2.0','mit','creativeml-openrail-m','openrail++','bsd-3-clause'):
  raise InputError('model license needs explicit review: '+str(license))
 safes=[f for f in info.siblings if f.rfilename.endswith('.safetensors') and '/' not in f.rfilename]
 weights=safes or [f for f in info.siblings if f.rfilename=='pytorch_model.bin' or f.rfilename=='diffusion_pytorch_model.bin']
 if sum(f.size or 0 for f in weights)>manifest['max_model_download_bytes']:raise InputError('model download byte budget exceeded')
 revision=info.sha
 if item['structure']=='diffusion':
  from diffusers import UNet2DModel,AutoencoderKL
  klass=AutoencoderKL if 'vae' in repo else UNet2DModel
  model=klass.from_pretrained(repo,revision=revision,use_safetensors=bool(safes))
 else:
  from transformers import AutoModel,AutoModelForImageClassification
  klass=AutoModelForImageClassification if item['structure']=='cnn' else AutoModel
  kwargs={'attn_implementation':'eager'} if item['structure']=='transformer' else {}
  model=klass.from_pretrained(repo,revision=revision,use_safetensors=bool(safes),**kwargs)
  if hasattr(model.config,'use_cache'):model.config.use_cache=False
 parameters=sum(p.numel() for p in model.parameters())
 if parameters>manifest['max_model_parameters']:raise InputError('20B total parameter admission exceeded')
 model.eval();architecture=digest(model.config.to_dict() if hasattr(model.config,'to_dict') else dict(model.config))
 provenance={**item,'revision':revision,'license':license,'parameters':parameters,'architecture_signature':architecture,
             'class':type(model).__name__,'weights_finetuned':False}
 write_json(out/'provenance.json',provenance)
 model=model.to(dtype=torch.bfloat16);fixtures=[];seen=set();stack=[];handles=[]
 limit=manifest['max_model_fixtures']
 def save(f,a,values,y,location):
  if len(fixtures)>=limit or not isinstance(y,torch.Tensor) or any(v.dtype not in (torch.bfloat16,torch.float32) for v in values):return
  if any(v.numel()>16_000_000 for v in values) or y.numel()>16_000_000:return
  contract={'family':f,'attributes':a,'inputs':[tensor_spec(v) for v in values],'outputs':[tensor_spec(y)],
            'alias':'read-only inputs; fresh output','mutation':'none','state':'stateless','precision':{'atol':.02,'rtol':.02},
            'objective':'resident_inputs_to_completed_resident_outputs'}
  # Strided views are cloned with preserve_format; offsets are fixture-local, no address semantics inferred.
  qid=digest(contract)
  if qid in seen:return
  seen.add(qid);index=len(fixtures);path=out/f'fixture-{index:04d}.pt'
  cloned=[v.detach().clone(memory_format=torch.preserve_format) for v in values]
  if any(list(v.stride())!=c['stride'] for v,c in zip(cloned,contract['inputs'])):return
  from .storage import admit as storage_admit
  storage_admit(root,sum(t.numel()*t.element_size() for t in cloned)+y.numel()*y.element_size())
  torch.save({'args':cloned,'reference':y.detach().clone()},path)
  row={'query_id':qid,'leakage_group':architecture,'model':repo,'split':item['split'],'structure':item['structure'],
       'contract':contract,'fixture':str(path),'fixture_sha256':file_digest(path),'source':location,'provenance':provenance}
  fixtures.append(row);write_json(out/'fixtures.json',fixtures)
 def pre(name):
  def hook(m,args):stack.append(name)
  return hook
 def post(name):
  def hook(m,args,y):
   try:
    data=module_fixture(m,args,y)
    if data:save(*data,{'module':name,'class':type(m).__name__,'kind':'observed_module_forward'})
   finally:
    if stack:stack.pop()
  return hook
 for name,module in model.named_modules():
  handles.append(module.register_forward_pre_hook(pre(name)));handles.append(module.register_forward_hook(post(name)))
 from torch.overrides import TorchFunctionMode
 class Capture(TorchFunctionMode):
  def __torch_function__(self,func,types,args=(),kwargs=None):
   kwargs=kwargs or {};result=func(*args,**kwargs);name=getattr(func,'__name__','')
   if name=='softmax' and args and isinstance(args[0],torch.Tensor):
    dim=kwargs.get('dim',args[1] if len(args)>1 else -1)
    if isinstance(dim,int):save('softmax',{'dim':dim%args[0].ndim},[args[0]],result,{'module':stack[-1] if stack else '', 'kind':'observed_functional_softmax'})
   elif name in ('matmul','bmm') and len(args)>=2 and all(isinstance(v,torch.Tensor) and v.ndim>=3 for v in args[:2]):
    save('batched_matmul',{},list(args[:2]),result,{'module':stack[-1] if stack else '', 'kind':'observed_attention_matmul'})
   elif name=='contiguous' and args and isinstance(args[0],torch.Tensor) and not args[0].is_contiguous():
    save('layout_materialize',{},[args[0]],result,{'module':stack[-1] if stack else '', 'kind':'observed_layout_materialization'})
   return result
 inputs_list=[]
 if item['structure']=='transformer':
  vocab=getattr(model.config,'vocab_size',30000)
  for length in manifest['inputs']['text_lengths']:
   ids=torch.randint(0,vocab,(1,length),dtype=torch.int32);mask=torch.ones_like(ids)
   inputs_list.append({'input_ids':ids,'attention_mask':mask})
 elif item['structure']=='cnn':
  for size in manifest['inputs']['cnn_sizes']:inputs_list.append({'pixel_values':torch.randn(1,3,size,size,dtype=torch.bfloat16)})
 else:
  for size in manifest['inputs']['diffusion_sizes']:
   c=int(model.config.in_channels);inputs={'sample':torch.randn(1,c,size,size,dtype=torch.bfloat16)}
   if 'vae' not in repo:inputs['timestep']=torch.tensor(1,dtype=torch.int32)
   inputs_list.append(inputs)
 forward_failures=[]
 with torch.no_grad(),Capture():
  for inputs in inputs_list:
   try:
    kwargs=dict(inputs)
    if item['structure']=='transformer':kwargs['return_dict']=False
    elif item['structure']=='diffusion':kwargs['return_dict']=False
    model(**kwargs)
   except Exception as exc:
    forward_failures.append({'error':type(exc).__name__,'message':str(exc)[:600],'inputs':{k:tensor_spec(v) for k,v in inputs.items()}});stack.clear()
 for h in handles:h.remove()
 write_json(out/'forward_failures.json',forward_failures)
 if save_full and (item['split']=='final_test' or item['repo']==manifest['models'][0]['repo']):
  from .fullmodel import export_model
  try:export_model(model,inputs_list[0],out/'full_model',provenance)
  except Exception as exc:write_json(out/'full_model_failure.json',{'error':type(exc).__name__,'message':str(exc)[:1000],'traceback':traceback.format_exc()[-5000:]})
 del model
 import gc;gc.collect()
 # The only cleanup target is this repository's HF cache; no credential path deletion.
 import subprocess,shutil
 hf=shutil.which('hf')
 command=[hf,'cache','rm','model/'+repo,'--yes'] if hf else []
 if not command:raise InputError('hf CLI unavailable; targeted cleanup pending')
 cleanup=subprocess.run(command,capture_output=True,text=True)
 write_json(out/'hf_cleanup.json',{'command':command,'returncode':cleanup.returncode,'output_excerpt':cleanup.stdout[-700:],'stderr_excerpt':cleanup.stderr[-500:]})
 result={'model':repo,'fixtures':len(fixtures),'split':item['split'],'cleanup_returncode':cleanup.returncode,'provenance':provenance,'forward_failures':len(forward_failures)}
 write_json(out/'complete.json',result);return result


def extract_all(root,config):
 manifest=freeze(root,config);results=[]
 for item in manifest['models']:
  if item['split'] not in config.get('splits',['train','validation','final_test']):continue
  try:results.append(extract_one(item,root,manifest))
  except Exception as exc:
   record={'model':item['repo'],'split':item['split'],'status':'failed','error':type(exc).__name__,'message':str(exc)[:1000]}
   results.append(record);write_json(Path(root)/'model_failures'/ (item['repo'].replace('/','--')+'.json'),record)
 write_json(Path(root)/'extraction_results.json',results)
 fixtures=[]
 for path in Path(root).glob('models/*/fixtures.json'):fixtures.extend(read_json(path))
 seen_train={r['query_id'] for r in fixtures if r['split']=='train'}
 for row in fixtures:row['novel_contract']=row['split']=='train' or row['query_id'] not in seen_train
 write_json(Path(root)/'workloads.json',fixtures);return fixtures

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--limit',type=int,default=48);p.add_argument('--splits',nargs='+',default=['train','validation']);a=p.parse_args()
 config={'max_model_fixtures':a.limit,'splits':a.splits};rows=extract_all(a.root,config)
 print(json.dumps({'workloads':len(rows),'models':len({r['model'] for r in rows}),'root':a.root}),flush=True)
