"""Live, metadata-only discovery of new bounded HF models; no weight downloads."""
import argparse,concurrent.futures as cf,time,re,collections
from pathlib import Path
from ..io import read_json,write_json,digest,InputError

TASKS=[('feature-extraction','encoder','text'),('text-generation','decoder','causal'),('text2text-generation','encoder_decoder','seq2seq'),('image-classification','vision_transformer','vision'),('automatic-speech-recognition','audio','audio')]
SEEDS=[('encoder','text',r) for r in ('google-bert/bert-base-uncased','google-bert/bert-base-cased','google/electra-small-discriminator','microsoft/deberta-v3-small','albert/albert-large-v2','FacebookAI/xlm-roberta-base')]+[('decoder','causal',r) for r in ('Qwen/Qwen3-0.6B','Qwen/Qwen2-0.5B','Qwen/Qwen1.5-0.5B','HuggingFaceTB/SmolLM-135M','HuggingFaceTB/SmolLM-360M','HuggingFaceTB/SmolLM2-360M','EleutherAI/pythia-14m','EleutherAI/pythia-31m','EleutherAI/pythia-160m','facebook/opt-125m','facebook/opt-350m','roneneldan/TinyStories-8M')]+[('encoder_decoder','seq2seq',r) for r in ('google-t5/t5-base','google/flan-t5-base','google/mt5-small','google/t5-v1_1-small','google/t5-efficient-tiny','google/t5-efficient-mini')]+[('cnn','vision',r) for r in ('microsoft/resnet-34','microsoft/resnet-152','facebook/convnext-small-224','facebook/convnext-base-224','facebook/convnextv2-atto-1k-224','facebook/convnextv2-femto-1k-224')]+[('vision_transformer','vision',r) for r in ('google/vit-base-patch16-224-in21k','facebook/deit-small-patch16-224','microsoft/swin-small-patch4-window7-224','microsoft/beit-base-patch16-224')]+[('audio','whisper',r) for r in ('openai/whisper-base','openai/whisper-small','openai/whisper-tiny.en','openai/whisper-base.en')]+[('generation','tiny_vae',r) for r in ('madebyollin/taesdxl','madebyollin/taef1','madebyollin/taesd3')]
LICENSES={'apache-2.0','mit','bsd-3-clause','bsd-2-clause','creativeml-openrail-m','openrail++','cc-by-4.0','cc0-1.0','unlicense'}
SEEDS += [('encoder','text',r) for r in ('google-bert/bert-base-chinese','google-bert/bert-base-multilingual-cased','google-bert/bert-base-multilingual-uncased','google-bert/bert-large-uncased','google-bert/bert-large-cased','distilbert/distilbert-base-cased','distilbert/distilbert-base-multilingual-cased','distilbert/distilroberta-base','FacebookAI/roberta-large','google/electra-base-discriminator','google/electra-large-discriminator','google/electra-small-generator','microsoft/deberta-base','microsoft/deberta-v3-base','microsoft/deberta-v3-xsmall','albert/albert-xlarge-v2','albert/albert-xxlarge-v2','google/mobilebert-uncased','allenai/longformer-base-4096','google/bigbird-roberta-base')]
SEEDS += [('decoder','causal',r) for r in ('EleutherAI/pythia-410m','EleutherAI/pythia-1b','openai-community/gpt2-medium','distilbert/distilgpt2','roneneldan/TinyStories-1M','roneneldan/TinyStories-3M','roneneldan/TinyStories-28M','roneneldan/TinyStories-33M')]
SEEDS += [('cnn','vision',r) for r in ('facebook/convnext-base-384','facebook/convnext-large-224','facebook/convnextv2-pico-1k-224','facebook/convnextv2-nano-1k-224','facebook/convnextv2-tiny-1k-224','facebook/convnextv2-base-1k-224')]
SEEDS += [('vision_transformer','vision',r) for r in ('google/vit-base-patch16-224','google/vit-base-patch32-224-in21k','facebook/deit-base-patch16-224','facebook/deit-tiny-distilled-patch16-224','microsoft/swin-base-patch4-window7-224','microsoft/swinv2-tiny-patch4-window8-256','microsoft/swinv2-small-patch4-window8-256')]
SEEDS += [('audio','audio',r) for r in ('facebook/wav2vec2-base','facebook/wav2vec2-large-xlsr-53','microsoft/wavlm-base','microsoft/wavlm-base-plus','microsoft/wavlm-large')]


def seen_models(roots):
 from .model_rotation import MODELS
 from .corpus import MODELS as ORIGINAL
 seen={r[2] for r in MODELS}|{r[2] for r in ORIGINAL}
 for root in roots:
  for p in Path(root).rglob('collection_manifest.json'):
   try:
    d=read_json(p)
    for item in d.get('models',[])+d.get('sources',[]):
     if item.get('repo'):seen.add(item['repo'])
   except (OSError,ValueError,TypeError):continue
 return seen


def inspect_model(spec,fixture_limit=24):
 from huggingface_hub import HfApi
 structure,loader,repo=spec
 if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo):raise InputError('invalid repository id')
 info=HfApi().model_info(repo,files_metadata=True)
 if info.gated or getattr(info,'private',False):raise InputError('public ungated models only')
 card=info.card_data.to_dict() if hasattr(info.card_data,'to_dict') else (info.card_data or {})
 license=card.get('license');license=license[0] if isinstance(license,list) and len(license)==1 else license
 if not isinstance(license,str) or license not in LICENSES:raise InputError('license needs review')
 weights=[f for f in info.siblings if '/' not in f.rfilename and f.rfilename.endswith('.safetensors')]
 if not weights:weights=[f for f in info.siblings if f.rfilename in ('pytorch_model.bin','diffusion_pytorch_model.bin')]
 if not weights or any(not f.size for f in weights):raise InputError('unknown/missing root weight byte sizes')
 size=sum(f.size for f in weights)
 if size>1_500_000_000:raise InputError('bounded download exceeds 1.5 GB')
 total=getattr(getattr(info,'safetensors',None),'total',None)
 if total is not None and total>20_000_000_000:raise InputError('20B parameter limit')
 config=info.config or {};kind=config.get('model_type') or (config.get('architectures') or ['unknown'])[0]
 if loader=='vision' and any(v in str(kind).lower() for v in ('clip','siglip','blip','llava')):raise InputError('multimodal input adapter not registered')
 if 'whisper' in str(kind).lower() or repo.startswith('openai/whisper'):loader='whisper'
 if loader=='vision' and any(v in str(kind).lower() for v in ('convnext','resnet','mobilenet','efficientnet','regnet','bit')):structure='cnn'
 split='validation' if int(digest(card.get('base_model') or repo)[:8],16)%5==0 else 'train'
 return {'repo':repo,'split':split,'structure':structure,'loader':loader,'revision':info.sha,'license':license,'expected_download_bytes':size,'safetensors':any(f.rfilename.endswith('.safetensors') for f in weights),'backbone':str(kind),'related_checkpoints':card.get('base_model','unknown'),'admission':'allowed','fixture_limit':fixture_limit,'metadata_parameters':total,'requested_support':'real pretrained CPU activation extraction, then isolated primitive/typed-L2 NPU validation; not whole-model support'}


def build(root,exclude_roots,target=65):
 from huggingface_hub import HfApi
 root=Path(root);root.mkdir(parents=True,exist_ok=True);path=root/'collection_manifest.json'
 if path.exists():return read_json(path)
 seen=seen_models(exclude_roots);pool=list(SEEDS);discovery_errors=[]
 for task,structure,loader in TASKS:
  try:
   for model in HfApi().list_models(filter=['transformers','license:apache-2.0'],pipeline_tag=task,sort='downloads',limit=180):pool.append((structure,loader,model.id))
  except Exception as exc:discovery_errors.append({'task':task,'error':str(exc)[:300]})
 unique={}
 for spec in pool:
  if spec[2] not in seen:unique.setdefault(spec[2],spec)
 accepted=[];rejected=[];families=collections.Counter();submitted=list(unique.values())
 # Fixed-size batches bound metadata memory; no model tensors/downloads here.
 with cf.ThreadPoolExecutor(max_workers=8) as executor:
  for start in range(0,len(submitted),16):
   specs=submitted[start:start+16];futures=[executor.submit(inspect_model,s) for s in specs]
   for spec,f in zip(specs,futures):
    try:
     item=f.result(timeout=90)
     if families[item['backbone']]>=8:raise InputError('architecture diversity cap (8)')
     if len(accepted)<target:accepted.append(item);families[item['backbone']]+=1
    except Exception as exc:rejected.append({'repo':spec[2],'reason':str(exc)[:200]})
   write_json(root/'discovery_progress.json',{'target':target,'admitted':len(accepted),'metadata_attempts':min(start+16,len(submitted)),'excluded_previously_seen':len(seen)})
   if len(accepted)>=target:break
 result={'schema':'tplmachine.expanded-collection.v1','models':accepted,'seed':1937,'policy_version':'balanced-strata-v1','dtype_contracts':['float32','bfloat16'],'fixture_limit_per_model':24,'max_parameters':20_000_000_000,'primary_measurement_limit':20000,'fit_predictors':False,'max_data_bytes':100_000_000_000,'requested_new_models':target,'admitted_new_models':len(accepted),'excluded_previous_count':len(seen),'split_policy':'frozen source/backbone relations; cross-split identical contracts become reuse_only','discovery_errors':discovery_errors,'remaining_target':max(0,target-len(accepted))}
 write_json(root/'metadata_rejections.json',rejected);write_json(path,result);return result


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--exclude-root',action='append',default=[]);p.add_argument('--target',type=int,default=65);a=p.parse_args();d=build(a.root,a.exclude_root,a.target)
 print({'target':d['requested_new_models'],'admitted':d['admitted_new_models'],'remaining':d['remaining_target']});return 0 if d['models'] else 2

if __name__=='__main__':raise SystemExit(main())
