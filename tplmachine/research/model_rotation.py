"""Collection-only HF model loaders and balanced CPU fixture extraction. No weight training."""
import json,hashlib,random,math,time
from pathlib import Path
from ..io import write_json,read_json,digest,file_digest,InputError
from .corpus import family,module_fixture,tensor_spec
from .fixtures import save_fixture
from .storage import admit

# Distinct train/dev backbones. Final-test labels are not opened in this campaign.
MODELS=[('train','encoder','albert/albert-base-v2','text'),('validation','encoder','FacebookAI/roberta-base','text'),
 ('train','encoder_decoder','google-t5/t5-small','seq2seq'),('validation','encoder_decoder','facebook/bart-base','seq2seq'),
 ('train','decoder','HuggingFaceTB/SmolLM2-135M','causal'),('validation','decoder','EleutherAI/pythia-70m','causal'),
 ('train','cnn','facebook/convnext-tiny-224','vision'),('validation','cnn','google/mobilenet_v2_1.0_224','vision'),
 ('train','vision_transformer','facebook/deit-tiny-patch16-224','vision'),('validation','vision_transformer','microsoft/swin-tiny-patch4-window7-224','vision'),
 ('train','generation','madebyollin/taesd','tiny_vae'),('validation','generation','stabilityai/sd-vae-ft-ema','vae'),
 ('train','audio','openai/whisper-tiny','whisper'),('validation','audio','facebook/wav2vec2-base-960h','audio'),
 ('final_test','vision_transformer','microsoft/beit-base-patch16-224-pt22k-ft22k','vision'),
 ('final_test','encoder_decoder','google/flan-t5-small','seq2seq'),('final_test','audio','facebook/hubert-base-ls960','audio')]

def freeze(root):
 from huggingface_hub import HfApi
 root=Path(root);path=root/'collection_manifest.json'
 if path.exists():return read_json(path)
 models=[]
 for split,structure,repo,loader in MODELS:
  item={'repo':repo,'split':split,'structure':structure,'loader':loader,'reason':'new backbone/operator/layout/stage conditions; related descendants recorded separately','requested_support':'pure modules and functional fragments only; no whole-model claim'}
  try:
   info=HfApi().model_info(repo,files_metadata=True);card=info.card_data.to_dict() if hasattr(info.card_data,'to_dict') else (info.card_data or {})
   license=card.get('license');license=license[0] if isinstance(license,list) and len(license)==1 else license
   weights=[f for f in info.siblings if '/' not in f.rfilename and f.rfilename.endswith('.safetensors')]
   if not weights:weights=[f for f in info.siblings if f.rfilename in ('pytorch_model.bin','diffusion_pytorch_model.bin')]
   item.update(revision=info.sha,license=license,expected_download_bytes=sum(f.size or 0 for f in weights),safetensors=any(f.rfilename.endswith('.safetensors') for f in weights),backbone=loader+':'+repo,related_checkpoints=card.get('base_model','unknown'))
   item['admission']='allowed' if license in ('apache-2.0','mit','bsd-3-clause','creativeml-openrail-m','openrail++') and weights and item['expected_download_bytes']<1_500_000_000 else 'metadata_review_required'
  except Exception as exc:item.update(admission='metadata_failed',error=str(exc)[:500])
  models.append(item)
 result={'schema':'tplmachine.diverse-collection.v1','models':models,'seed':1937,'policy_version':'balanced-strata-v1','dtype_contracts':['float32','bfloat16'],
 'fixture_limit_per_model':72,'max_parameters':20_000_000_000,'fit_predictors':False,'authorization':'new user-approved collection; supersedes stop only for this bounded campaign',
 'split_policy':'frozen before extraction; final_test metadata only; duplicate contracts from other splits become reuse-only','max_data_bytes':100_000_000_000}
 write_json(path,result);return result


def load_model(item,cache):
 import torch
 kwargs={'revision':item['revision'],'cache_dir':str(cache),'use_safetensors':item['safetensors']}
 loader=item['loader']
 if loader in ('tiny_vae','vae'):
  from diffusers import AutoencoderTiny,AutoencoderKL
  model=(AutoencoderTiny if loader=='tiny_vae' else AutoencoderKL).from_pretrained(item['repo'],**kwargs)
 else:
  from transformers import AutoModel,AutoModelForSeq2SeqLM,AutoModelForCausalLM,WhisperModel
  klass={'text':AutoModel,'vision':AutoModel,'seq2seq':AutoModelForSeq2SeqLM,'causal':AutoModelForCausalLM,'whisper':WhisperModel,'audio':AutoModel}[loader]
  if loader in ('text','causal','seq2seq'):kwargs['attn_implementation']='eager'
  model=klass.from_pretrained(item['repo'],trust_remote_code=False,**kwargs)
 if sum(p.numel() for p in model.parameters())>20_000_000_000:raise InputError('20B admission exceeded')
 return model.eval()


def _library_versions():
 from importlib.metadata import version,PackageNotFoundError
 versions={}
 for name in ('torch','transformers','diffusers','huggingface_hub'):
  try:versions[name]=version(name)
  except PackageNotFoundError:versions[name]=None
 return versions


def extract(item,root,cache,limit=None,*,model_override=None,input_builder=None):
 import torch
 from torch.overrides import TorchFunctionMode
 root=Path(root);out=root/'dataset/models'/item['repo'].replace('/','--');out.mkdir(parents=True,exist_ok=True)
 from .watchdog import cpu_budget
 limit=limit if limit is not None else item.get('fixture_limit',72)
 torch.set_num_threads(min(cpu_budget()['cpu_total'],item.get('cpu_threads',cpu_budget()['cpu_total'])));model=load_model(item,cache) if model_override is None else model_override;torch.manual_seed(1937)
 modules=list(model.named_modules());positions={name:i for i,(name,m) in enumerate(modules)}
 architecture={k:v for k,v in dict(model.config.to_dict() if hasattr(model.config,'to_dict') else model.config).items() if k not in ('_name_or_path','name_or_path','transformers_version','_commit_hash')}
 provenance={**item,'architecture_signature':digest({'class':type(model).__name__,'config':architecture}),'parameters':sum(p.numel() for p in model.parameters()),'weights_finetuned':False,'library_versions':_library_versions()}
 write_json(out/'provenance.json',provenance)
 write_json(out/'module_hierarchy.json',{'nodes':[{'module':n,'class':type(m).__name__,'position':i,'parent':n.rpartition('.')[0] if '.' in n else ''} for i,(n,m) in enumerate(modules)],'edge_scope':'module containment, not full tensor dataflow'})
 selected={};seen_counts={};observed=[];stack=[];phase='encoder';ordinal=0;pending=[];deferred=[];subgraph_count=0;saving=False;rng=random.Random(1937)
 def save(f,a,values,y,source):
  nonlocal ordinal,saving
  if saving:return
  saving=True
  try:
   if not isinstance(y,torch.Tensor) or any(v.dtype not in (torch.float32,torch.bfloat16) for v in values):return
   if any(v.numel()>8_000_000 for v in values) or y.numel()>8_000_000:
    pending.append({'family':f,'source':source,'stage':phase,'status':'budget_excluded','reason':'fixture operand exceeds 8M element cap; original revision and generator required for omitted values'});return
   current_phase=phase
   module_name=source.get('module','').lower()
   if phase in ('vae_encode_decode','encoder_decoder','audio_encoder_decoder'):
    if 'encdecattention' in module_name or 'encoder_attn' in module_name:current_phase='cross_attention'
    elif 'decoder' in module_name:current_phase='vae_decode' if phase=='vae_encode_decode' else 'decoder'
    elif 'encoder' in module_name:current_phase='vae_encode' if phase=='vae_encode_decode' else 'encoder'
   index=positions.get(source.get('module',''),0);depth=min(2,index*3//max(1,len(modules)));size=int(math.log2(max(1,y.numel())))//5
   whole_l2=f in ('gated_mlp','conv_bn_relu');tol=1e-4 if whole_l2 and values[0].dtype==torch.float32 else .02
   contract={'family':f,'attributes':a,'inputs':[tensor_spec(v) for v in values],'outputs':[tensor_spec(y)],'alias':'detached independent fixture inputs; fresh output; source aliases not preserved','mutation':'none','state':'stateless primitive observed inside '+phase,'precision':{'atol':tol,'rtol':tol,'allow_reduced_precision':not whole_l2},'objective':'resident_inputs_to_completed_resident_outputs'}
   # Stage is provenance for a pure primitive, not a separate semantic query.
   contract['state']='stateless';qid=digest(contract);key=(f,size,depth,str(values[0].dtype),current_phase)
   observed.append({'query_id':qid,'family':f,'stage':current_phase,'source':source,'depth_bucket':depth,'stratum':str(key)})
   seen_counts[key]=seen_counts.get(key,0)+1
   if key in selected and rng.randrange(seen_counts[key]):return
   if key not in selected and len(selected)>=limit:
    # Uniform reservoir over new strata, rather than prioritizing early layers.
    if rng.randrange(len(seen_counts))>=limit:return
    old=rng.choice(list(selected));selected[old]['path'].unlink(missing_ok=True);del selected[old]
   path=selected[key]['path'] if key in selected else out/f'fixture-{ordinal:05d}.pt';ordinal+=1
   clones=[v.detach().clone(memory_format=torch.preserve_format) for v in values]
   if any(list(v.stride())!=s['stride'] for v,s in zip(clones,contract['inputs'])):
    pending.append({'family':f,'source':source,'stage':phase,'reason':'non-dense source stride not preserved by detached fixture; measurement_missing','inputs':contract['inputs']});return
   extras={}
   if whole_l2:
    from .l2_rules import oracle,compare
    expected,extras=oracle(contract,clones)
    if not compare(y,expected,contract['precision'])['passed']:
     pending.append({'family':f,'source':source,'stage':phase,'reason':'whole L2 source endpoint differs from independent oracle'});return
    y=expected
   admit(root,sum(v.numel()*v.element_size() for v in clones)+y.numel()*y.element_size()+sum(v.numel()*v.element_size() for v in extras.values()));save_fixture(clones,y,path,root/'dataset',extras=extras)
   row={'query_id':qid,'leakage_group':provenance['architecture_signature'],'model':item['repo'],'split':item['split'],'structure':item['structure'],'contract':contract,
    'fixture':str(path),'fixture_sha256':file_digest(path),'source':{**source,'stage':current_phase,'depth_bucket':depth,'source_alias_pairs':[[i,j] for i,a in enumerate(values) for j,b in enumerate(values) if i<j and a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr()]},'provenance':provenance,
    'input_generation':{'kind':'seeded synthetic observed model activations','seed':1937},'representation':{'inputs':contract['inputs'],'outputs':contract['outputs'],'accumulation_dtype':'unknown unless decomposition explicitly casts'},'sampling_policy':'stratified reservoir across full forwards; early/middle/late, phase, size and dtype'}
   selected[key]={'path':path,'row':row}
   if ordinal==1 or ordinal%16==0:write_json(out/'fixtures.json',[v['row'] for v in selected.values()])
  finally:saving=False
 def pre(name):
  def hook(m,args):stack.append(name)
  return hook
 def post(name):
  def hook(m,args,y):
   nonlocal subgraph_count
   try:
    if not args:
     if family(m):pending.append({'source':name,'family':family(m),'reason':'keyword-only invocation not captured; measurement_missing'})
     return
    from .l2_capture import module_fixture as l2_fixture
    result=l2_fixture(m,args,y,verify=False) or module_fixture(m,args,y)
    if result:save(*result,{'module':name,'class':type(m).__name__,'kind':'observed_module_forward'})
    elif isinstance(m,torch.nn.Conv1d) and m.padding_mode=='zeros':
     attrs={'in_channels':m.in_channels,'out_channels':m.out_channels,'kernel_size':list(m.kernel_size),'stride':list(m.stride),'padding':list(m.padding),'dilation':list(m.dilation),'groups':m.groups,'bias':m.bias is not None}
     save('conv1d',attrs,[args[0],m.weight]+([m.bias] if m.bias is not None else []),y,{'module':name,'class':type(m).__name__,'kind':'observed_module_forward'})
    elif 'norm' in type(m).__name__.lower():
     pending.append({'family':'normalization','source':name,'class':type(m).__name__,'inputs':[tensor_spec(args[0])],'stage':phase,'reason':'exact RMS normalization implementation needs its own registered semantic translator'})
    elif isinstance(m,(torch.nn.Embedding,torch.nn.GELU,torch.nn.SiLU,torch.nn.ReLU)):
     pending.append({'family':type(m).__name__,'source':name,'stage':phase,'inputs':[tensor_spec(v) for v in args if isinstance(v,torch.Tensor)],'reason':'standalone translator not registered; parameter values require pinned source revision if omitted'})
    if result is None and (isinstance(m,torch.nn.Sequential) and 2<=len(m)<=4 or type(m).__name__ in ('T5DenseActDense','T5DenseGatedActDense','BertIntermediate') or type(m).__name__.lower().endswith('mlp')) and args and isinstance(args[0],torch.Tensor) and isinstance(y,torch.Tensor):
     pending.append({'family':'short_subgraph','source':name,'module_types':[type(c).__name__ for c in m.children()],'inputs':[tensor_spec(args[0])],'outputs':[tensor_spec(y)],'stage':phase,'reason':'measurement_missing; whole sequential graph retained where export succeeds'})
     if sum(p.numel() for p in m.parameters())<4_000_000:
      subgraph_count+=1;slot=len(deferred) if len(deferred)<3 else rng.randrange(subgraph_count)
      if slot<3:
       import copy
       module=copy.deepcopy(m)
       for node in module.modules():node._forward_hooks.clear();node._forward_pre_hooks.clear()
       entry=(name,module,args[0].detach().clone(),y.detach().clone(),pending[-1])
       if slot==len(deferred):deferred.append(entry)
       else:deferred[slot]=entry
   finally:
    if stack:stack.pop()
  return hook
 handles=[]
 for name,m in modules:handles.extend([m.register_forward_pre_hook(pre(name)),m.register_forward_hook(post(name))])
 class Capture(TorchFunctionMode):
  def __torch_function__(self,func,types,args=(),kwargs=None):
   kwargs=kwargs or {};result=func(*args,**kwargs);name=getattr(func,'__name__','');source={'module':stack[-1] if stack else '', 'kind':'observed_functional_'+name}
   if name=='softmax' and args and isinstance(args[0],torch.Tensor):
    dim=kwargs.get('dim',args[1] if len(args)>1 else -1)
    if isinstance(dim,int):save('softmax',{'dim':dim%args[0].ndim},[args[0]],result,source)
   elif name in ('matmul','bmm') and len(args)>1 and all(isinstance(v,torch.Tensor) and v.ndim>=3 for v in args[:2]):save('batched_matmul',{},list(args[:2]),result,source)
   elif name=='contiguous' and args and isinstance(args[0],torch.Tensor) and not args[0].is_contiguous():save('layout_materialize',{},[args[0]],result,source)
   return result
 failures=[]
 vision_size=getattr(model.config,'image_size',224)
 if isinstance(vision_size,(tuple,list)):vision_size=vision_size[0] if len(set(vision_size))==1 else 0
 if not isinstance(vision_size,int) or not 32<=vision_size<=384:vision_size=0
 try:
  with torch.inference_mode():
   for dtype in (torch.float32,torch.bfloat16):
    model.to(dtype=dtype);loader=item['loader']
    for size in (item.get('input_lengths',[8,32,128]) if loader in ('text','causal','seq2seq') else ([64,128,224] if loader=='vision' and item['structure']=='cnn' else ([vision_size] if loader=='vision' and vision_size else ([] if loader=='vision' else ([32,64] if loader in ('tiny_vae','vae') else [1600,8000]))))):
     for batch in (1,2):
      phase={'text':'encoder','causal':'prefill','seq2seq':'encoder_decoder','vision':'vision','tiny_vae':'vae_encode_decode','vae':'vae_encode_decode','whisper':'audio_encoder_decoder','audio':'audio_encoder'}[loader]
      if loader in ('text','causal','seq2seq'):
       inputs={'input_ids':torch.randint(0,model.config.vocab_size,(batch,size),dtype=torch.int64),'attention_mask':torch.ones(batch,size,dtype=torch.int64)}
       if loader=='seq2seq':inputs['decoder_input_ids']=torch.zeros(batch,min(size,8),dtype=torch.int64)
       if loader=='causal':inputs['use_cache']=True
      elif loader=='vision':inputs={'pixel_values':torch.randn(batch,3,size,size,dtype=dtype)}
      elif loader in ('tiny_vae','vae'):inputs={'sample':torch.randn(batch,3,size,size,dtype=dtype)}
      elif loader=='whisper':inputs={'input_features':torch.randn(batch,model.config.num_mel_bins,3000,dtype=dtype),'decoder_input_ids':torch.zeros(batch,4 if size==1600 else 16,dtype=torch.int64)}
      else:inputs={'input_values':torch.randn(batch,size,dtype=dtype)}
      if input_builder is not None:inputs=input_builder(dtype,size,batch)
      try:
       with Capture():result=model(**inputs)
       if loader=='causal':
        pending.append({'family':'KV_state','stage':'decode','reason':'pure module contracts may be observed, but cache mutation/state transitions require a separate state adapter','source':item['repo']})
        phase='decode';cache_state=result.past_key_values
        with Capture():model(input_ids=torch.zeros(batch,1,dtype=torch.int64),past_key_values=cache_state,use_cache=True)
      except Exception as exc:failures.append({'stage':phase,'dtype':str(dtype),'size':size,'batch':batch,'error':type(exc).__name__,'message':str(exc)[:500]});stack.clear()
 finally:
  for h in handles:h.remove()
 for name,module,arg,reference,gap in deferred:
  try:
   stem=name.replace('.','_')+'__'+digest({'shape':list(arg.shape),'stride':list(arg.stride()),'dtype':str(arg.dtype)})[:12]+'__subgraph'
   exported=torch.export.export(module,(arg,),strict=False);torch.export.save(exported,out/(stem+'.pt2'));(out/(stem+'.py')).write_text(exported.graph_module.code)
   save_fixture([arg],reference,out/(stem+'.fixture.pt'),root/'dataset');gap.update(artifact=str(out/(stem+'.pt2')),fixture=str(out/(stem+'.fixture.pt')),source_hash=file_digest(out/(stem+'.pt2')))
  except Exception as exc:gap['export_error']=str(exc)[:400]
 rows=[v['row'] for v in selected.values()];write_json(out/'fixtures.json',rows);write_json(out/'observed_contracts.json',observed);write_json(out/'support_gaps.json',list({digest(v):v for v in pending}.values()));write_json(out/'forward_failures.json',failures)
 write_json(out/'extraction.json',{'selected':len(rows),'observed':len(observed),'strata':len(seen_counts),'failures':len(failures),'support_gaps':len(pending),'full_model_supported':False})
 return out
