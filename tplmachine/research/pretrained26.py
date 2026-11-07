"""Fixed 26-model pretrained validation, isolated from previous collections."""
import argparse, collections, concurrent.futures as cf, importlib, json, os, sys, time, traceback
from pathlib import Path
from ..io import read_json, write_json, digest, file_digest, InputError
from .collection_cache import ModelCache, append, cleanup_finished_caches
from .collection_policy import POLICY, StopControl
from .watchdog import observe, memory_budget

# Execution priority is deliberately independent of the frozen evaluation split.
MODELS = [
 ('P1','decoder','HuggingFaceTB/SmolLM2-360M-Instruct'),
 ('P1','encoder','distilbert/distilbert-base-uncased'),
 ('P1','encdec','google/flan-t5-small'),
 ('P1','moe','ibm-granite/granite-3.1-1b-a400m-instruct'),
 ('P1','ssm','state-spaces/mamba-130m-hf'),
 ('P1','cnn','microsoft/resnet-18'),
 ('P1','cnn','timm/mobilenetv3_large_100.ra_in1k'),
 ('P1','vision_transformer','google/vit-base-patch16-224'),
 ('P1','detection','facebook/detr-resnet-50'),
 ('P1','diffusion_unet','google/ddpm-cifar10-32'),
 ('P1','diffusion_vae','stabilityai/sd-vae-ft-mse'),
 ('P1','audio_seq2seq','openai/whisper-tiny'),
 ('P1','vlm','HuggingFaceTB/SmolVLM-256M-Instruct'),
 ('P2','decoder','Qwen/Qwen3-1.7B'),
 ('P2','decoder','allenai/OLMo-2-0425-1B-Instruct'),
 ('P2','encoder','FacebookAI/roberta-base'),
 ('P2','moe','ibm-granite/granite-3.1-3b-a800m-instruct'),
 ('P2','cnn','facebook/convnext-tiny-224'),
 ('P2','vision_transformer','microsoft/swin-tiny-patch4-window7-224'),
 ('P2','segmentation','nvidia/segformer-b0-finetuned-ade-512-512'),
 ('P2','audio_ctc','facebook/wav2vec2-base-960h'),
 ('P2','video_vlm','HuggingFaceTB/SmolVLM2-500M-Video-Instruct'),
 ('P3','decoder','Qwen/Qwen3-4B'),
 ('P3','segmentation','facebook/sam-vit-base'),
 ('P3','diffusion_transformer','facebook/DiT-XL-2-256'),
 ('P3','image_to_3d','stabilityai/TripoSR'),
]
STAGES = ['HF_METADATA_VERIFIED','PRETRAINED_CPU_LOADED','PRETRAINED_CPU_FORWARD_PASSED',
          'REAL_SUBGRAPH_EXTRACTED','TPL_CANDIDATES_GENERATED','NPU_SUBGRAPH_COMPILED',
          'NPU_SUBGRAPH_NUMERICAL_PASSED','NPU_SUBGRAPH_BENCHMARKED',
          'NPU_WHOLE_MODEL_COMPILED','NPU_WHOLE_MODEL_EXECUTED','NPU_WHOLE_MODEL_VALIDATED']


def model_dir(root, item):
    return Path(root)/'dataset/models'/item['repo'].replace('/','--')


def terminal(root,item):
    p=model_dir(root,item)/'validation_result.json'
    if not p.exists():return False
    record=read_json(p)
    return record.get('remaining_candidates',0)==0


def weight_selection(names,prefix,index=None):
    if index is not None:
        selected=sorted(set(index.get('weight_map',{}).values()))
        if not selected or any(prefix+n not in names or '..' in Path(n).parts for n in selected):
            raise InputError('incomplete/unsafe sharded checkpoint index')
        return [prefix+n for n in selected]
    for name in ('model.safetensors','diffusion_pytorch_model.safetensors'):
        if prefix+name in names:return [prefix+name]
    safe=[n for n in names if n.endswith('.safetensors') and '.fp16.' not in n and '.bf16.' not in n]
    if len(safe)==1:return safe
    if not safe:
        for name in ('pytorch_model.bin','diffusion_pytorch_model.bin'):
            if prefix+name in names:return [prefix+name]
    raise InputError('ambiguous or absent canonical checkpoint; require pinned format selection')


def plan(root, previous):
    from huggingface_hub import HfApi, hf_hub_download
    root = Path(root); path = root/'collection_manifest.json'
    if path.exists():return read_json(path)
    api = HfApi(); metadata = ModelCache(root/'metadata'); models = []
    from .expanded_models import seen_models
    seen = seen_models([previous])
    prior = read_json(Path(previous)/'collection_manifest.json')['models']
    seen |= {m['repo'] for m in prior}
    known_arch = {m.get('architecture', m.get('backbone')) for m in prior}
    for priority, family, repo in MODELS:
        row = dict(repo=repo,priority=priority,structure=family,admission='metadata_failed',
                   previously_seen=repo in seen,validation_profile='pretrained26',fixture_limit=72,
                   input_lengths=[16,64,128],cpu_threads=4,weights_origin='pretrained',trust_remote_code=False)
        try:
            info = api.model_info(repo,files_metadata=True)
            files = {f.rfilename:f.size for f in info.siblings}
            component = 'transformer' if family=='diffusion_transformer' else ''
            prefix = component+'/' if component else ''
            config_file = prefix+'config.json'
            cfg = read_json(hf_hub_download(repo,config_file,revision=info.sha,cache_dir=metadata.hub))
            arch = (cfg.get('architectures') or [cfg.get('_class_name')])[0]
            library = 'diffusers' if family.startswith('diffusion_') else ('timm' if repo.startswith('timm/') else 'transformers')
            if library=='timm':arch='create_model'
            names = [n for n in files if n.startswith(prefix) and '/' not in n[len(prefix):]]
            # Select one canonical weight format, including its complete shard set.
            index_file=next((prefix+n for n in ('model.safetensors.index.json','diffusion_pytorch_model.safetensors.index.json') if prefix+n in names),None)
            if index_file is None and not any(n.endswith('.safetensors') for n in names):
                index_file=next((prefix+n for n in ('pytorch_model.bin.index.json','diffusion_pytorch_model.bin.index.json') if prefix+n in names),None)
            index=read_json(hf_hub_download(repo,index_file,revision=info.sha,cache_dir=metadata.hub)) if index_file else None
            weights=weight_selection(names,prefix,index)
            safe=all(n.endswith('.safetensors') for n in weights)
            if not weights or any(files[n] is None for n in weights):raise InputError('checkpoint format/size requires explicit loader review')
            selected = weights+[n for n in names if n.endswith(('.json','.model','.txt')) or n.rsplit('/',1)[-1].startswith(('vocab.','merges.'))]
            if any(n.startswith('/') or '..' in Path(n).parts for n in selected):raise InputError('unsafe repository path')
            loader = 'causal' if family in ('decoder','moe','ssm') else {'encoder':'text','encdec':'seq2seq','audio_seq2seq':'whisper','audio_ctc':'audio','diffusion_vae':'vae'}.get(family,'vision')
            count = getattr(getattr(info,'safetensors',None),'total',None)
            row.update(revision=info.sha,config=cfg,architecture=arch,model_type=cfg.get('model_type'),
                       stored_dtype=cfg.get('dtype',cfg.get('torch_dtype')),metadata_parameters=count,
                       component=component,loader=loader,safetensors=bool(safe),download_files=sorted(set(selected)),
                       file_manifest=[{'name':n,'bytes':files[n],'format':Path(n).suffix} for n in sorted(set(selected))],
                       expected_download_bytes=sum(files[n] for n in weights),implementation_library=library,
                       implementation_class=arch,gated=getattr(info,'gated',None),related_checkpoints=(info.card_data.to_dict() if hasattr(info.card_data,'to_dict') else (info.card_data or {})).get('base_model'),license=(info.card_data.to_dict() if hasattr(info.card_data,'to_dict') else (info.card_data or {})).get('license'),
                       target_component=component or 'original_checkpoint_class')
            if count and count>20_000_000_000:raise InputError('20B parameter limit exceeded')
            if family=='image_to_3d':raise InputError('dedicated TripoSR loader and pinned project environment required')
            if family=='video_vlm':raise InputError('recorded video input/state adapter required; image substitution forbidden')
            module=importlib.import_module(library)
            from importlib.metadata import version
            row['implementation_version']=version(library)
            row['additional_dependencies']={'timm':['torchvision','safetensors'],'diffusers':['torch'],'transformers':['torch','tokenizers']}.get(library,[])
            if family in ('audio_seq2seq','audio_ctc'):row['additional_dependencies'].append('soundfile')
            row['config_sha256']=digest(cfg)
            if not arch or not hasattr(module,arch):raise InputError('public model class unavailable: '+library+'.'+str(arch))
            row['admission']='allowed'
        except Exception as exc:row.update(error=type(exc).__name__,reason=str(exc)[:1200])
        # Architecture-disjoint assignment, frozen before any NPU labels are read.
        group=row.get('model_type') or row.get('architecture') or family
        bucket=int(digest({'architecture_group':group})[:8],16)%10
        split='train' if bucket<7 else ('validation' if bucket<9 else 'final_test')
        if split=='final_test' and (row['previously_seen'] or row.get('architecture') in known_arch or row.get('model_type') in known_arch):split='validation'
        row.update(split=split,leakage_group=group)
        models.append(row)
    value={'schema':'tplmachine.pretrained26.v1','models':models,'source_collection':str(previous),
           'fit_predictors':False,'priorities_are_not_splits':True,'max_parameters':20_000_000_000,
           'whole_model_peak_target_bytes':10_000_000_000,'initial_whole_weight_limit_bytes':2_000_000_000,
           'split_policy':'architecture group hash, previously seen models cannot be independent final test',
           'final_prediction_policy':'seal typed-rule baseline before labels; never call it a trained predictor'}
    write_json(path,value);return value


def assets(root):
    from huggingface_hub import HfApi, hf_hub_download
    import shutil
    root=Path(root);cache=ModelCache(root/'asset-cache');out=[]
    recorded={v['file']:v for v in read_json(root/'assets/provenance.json')} if (root/'assets/provenance.json').exists() else {}
    for repo,name,target in [('huggingface/documentation-images','coco_sample.png','image.png'),
                             ('Narsil/asr_dummy','1.flac','audio.flac')]:
        try:
            old=recorded.get(name,{})
            revision=old.get('revision') or HfApi().repo_info(repo,repo_type='dataset').sha
            source=hf_hub_download(repo,name,repo_type='dataset',revision=revision,cache_dir=cache.hub)
            dst=root/'assets'/target;dst.parent.mkdir(parents=True,exist_ok=True)
            if old.get('sha256') and file_digest(source)!=old['sha256']:raise InputError('recorded asset hash changed')
            shutil.copyfile(source,dst)
            out.append({'repo':repo,'revision':revision,'file':name,'sha256':file_digest(dst)})
            if old.get('sha256') and file_digest(dst)!=old['sha256']:raise InputError('recorded asset hash changed')
        except InputError:raise
        except Exception as exc:out.append({'repo':repo,'file':name,'error':str(exc)[:700]})
    write_json(root/'assets/provenance.json',out)


def bind_host_controls(model,inputs):
    import torch
    controls={k:v for k,v in inputs.items() if not isinstance(v,torch.Tensor)}
    if not controls:return model
    class Bound(torch.nn.Module):
        def __init__(self):super().__init__();self.inner=model;self.config=model.config
        def forward(self,**values):return self.inner(**dict(controls,**values))
    return Bound().eval()


def extract_worker(root, request):
    import torch
    from torch.utils import _pytree
    from .pretrained_profiles import load, inputs
    from .model_rotation import extract
    from .fixtures import save_fixture
    torch.set_num_threads(4)
    root=Path(root);item=read_json(request);out=model_dir(root,item);out.mkdir(parents=True,exist_ok=True)
    from .prefetch import DownloadQueue
    key=digest({'repo':item['repo'],'revision':item['revision']})[:24]
    cache=ModelCache(root/'download_slots'/key)
    report={'model':item['repo'],'stages':dict.fromkeys(STAGES,'not_attempted'),'weights_origin':'pretrained',
            'model_revision':item['revision'],'graph_origin':'actual_model_execution','npu_peak_bytes':None,
            'scope':'subgraph and explicit whole-model stages, not universal deployment support'}
    report['stages']['HF_METADATA_VERIFIED']='passed'
    try:
        with cache.lock(),torch.inference_mode():
            model,loading=load(item,cache.hub)
            report.update(parameter_count=sum(p.numel() for p in model.parameters()),
                          parameter_dtypes=dict(collections.Counter(str(p.dtype) for p in model.parameters())),
                          actual_weight_file_bytes=sum((cache.hub/('models--'+item['repo'].replace('/','--'))/'snapshots'/item['revision']/f).stat().st_size for f in item['download_files'] if f.endswith(('.bin','.safetensors'))),loading=loading)
            report['stages']['PRETRAINED_CPU_LOADED']='passed'
            builder,origin=inputs(item,model,cache.hub,root)
            if hasattr(model,'_tpl_timm_wrapper'):model=model._tpl_timm_wrapper(model)
            item['inputs_origin']=origin;report['inputs_origin']=origin
            native_dtype=next(model.parameters()).dtype
            first=builder(native_dtype,16 if item['loader'] in ('causal','text','seq2seq') else 224,1)
            begin=time.monotonic();reference=model(**first)
            leaves=[v for v in _pytree.tree_flatten(reference)[0] if isinstance(v,torch.Tensor)]
            if not leaves:raise InputError('pretrained forward produced no tensor output')
            report.update(cpu_forward_s=time.monotonic()-begin,reference_dtype=str(native_dtype))
            report['stages']['PRETRAINED_CPU_FORWARD_PASSED']='passed'
            for index,value in enumerate(leaves):save_fixture([],value,out/f'native_output_{index}.pt',root/'dataset')
            # Whole export keeps native checkpoint precision. A BF16 experiment is separate.
            weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
            input_bytes=sum(v.numel()*v.element_size() for v in first.values() if isinstance(v,torch.Tensor))
            budget={'resident_weight_bytes':weight_bytes,'activation_scratch_estimate_bytes':2*1024**3+8*input_bytes,
                    'KV_recurrent_bytes':None,'runtime_overhead_estimate_bytes':1024**3,'peak_measured_bytes':None,
                    'peak_verification':'estimate only; physical peak unknown'}
            report['memory_plan']=budget
            if weight_bytes<=2_000_000_000 and weight_bytes+budget['activation_scratch_estimate_bytes']+budget['runtime_overhead_estimate_bytes']<=10_000_000_000:
                try:
                    from .fullmodel import export_model
                    export_model(bind_host_controls(model,first),{k:v for k,v in first.items() if isinstance(v,torch.Tensor)},out/'full_model',{'repo':item['repo'],'revision':item['revision'],'weights_origin':'pretrained','inputs_origin':origin})
                    report['whole_export']='passed'
                except Exception as exc:report['whole_export']={'error':type(exc).__name__,'reason':str(exc)[:1200]}
            else:report['whole_export']={'status':'memory_admission_blocked','reason':'initial whole weight or estimated 10GB gate'}
            extract(item,root,cache.hub,model_override=model,input_builder=builder)
            report['stages']['REAL_SUBGRAPH_EXTRACTED']='passed' if read_json(out/'fixtures.json') else 'no_supported_contracts'
            if native_dtype==torch.float32:
                variant={k:v.to(torch.bfloat16) if isinstance(v,torch.Tensor) and v.is_floating_point() else v for k,v in first.items()}
                reduced=[v for v in _pytree.tree_flatten(model(**variant))[0] if isinstance(v,torch.Tensor)]
                report['bf16_vs_native_fp32']=[{'shape':list(a.shape),'max_abs':float((a.float()-b.float()).abs().max()) if a.numel() else 0.,'allclose_002':bool(torch.allclose(a.float(),b.float(),atol=.02,rtol=.02))} for a,b in zip(leaves,reduced) if a.shape==b.shape]
    except Exception as exc:
        report.update(error=type(exc).__name__,reason=str(exc)[:1400],traceback=traceback.format_exc()[-4000:])
    write_json(out/'cpu_validation.json',report)
    return 0 if report['stages']['REAL_SUBGRAPH_EXTRACTED']=='passed' else 2


def run(root, previous):
    import fcntl
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_locked(root,previous)


def run_locked(root,previous):
    import fcntl
    from .prefetch import DownloadQueue
    from .pipeline import candidate_jobs
    from .backend import scope
    os.environ['TPL_COLLECTION_STOP_FILE']=str(root/'STOP.json')
    stop=StopControl(root)
    if stop():
        write_json(root/'result.json',{'status':'stopped_by_request','models_attempted':0,'total':26});return 0
    manifest=plan(root,previous);assets(root)
    rows=manifest['models'];history={};old=Path(previous)/'dataset/canonical_contracts.json'
    if old.exists():history=read_json(old)
    reports=[]
    with DownloadQueue(root,[r for r in rows if not terminal(root,r)],None,stop,include_final_test=True) as downloads:
        cursor=0
        while cursor<len(rows) and not stop():
            wave=[];memory=memory_budget();available=(memory['available_bytes'] or 0)-memory['reserve_bytes']
            while cursor<len(rows) and len(wave)<2:
                item=rows[cursor];out=model_dir(root,item)
                if terminal(root,item):
                    reports.append(read_json(out/'validation_result.json'));cursor+=1;continue
                if item['admission']!='allowed':
                    report={'model':item['repo'],'status':'blocked','stages':dict.fromkeys(STAGES,'not_attempted'),'reason':item.get('reason'),'admission':item['admission']}
                    write_json(out/'validation_result.json',report);reports.append(report);cursor+=1;continue
                if wave and item['priority']!=wave[0]['priority']:break
                retained=(out/'cpu_validation.json').exists() and (out/'fixtures.json').exists()
                needed=128*1024**2 if retained else 3*item['expected_download_bytes']+512*1024**2
                if needed>available:
                    if wave:break
                    report={'model':item['repo'],'status':'memory_admission_blocked','requested_host_bytes':needed,'available_after_reserve_bytes':available,'npu_peak_bytes':None}
                    write_json(out/'validation_result.json',report);reports.append(report);cursor+=1;downloads.consumed(item);continue
                downloads.activate(item);wave.append(item);available-=needed;cursor+=1
            # Each thread supervises an independent CPU model process. No GIL-bound model work.
            def prepare(item):
                out=model_dir(root,item);request=out/'request.json';write_json(request,item)
                prior=out/'cpu_validation.json'
                if prior.exists() and read_json(prior).get('stages',{}).get('REAL_SUBGRAPH_EXTRACTED')=='passed' and (out/'fixtures.json').exists():
                    for fixture in read_json(out/'fixtures.json'):
                        if file_digest(fixture['fixture'])!=fixture['fixture_sha256']:raise InputError('retained CPU fixture modified')
                    return {'returncode':0,'status':'reused_immutable_cpu_extraction'}
                cache=downloads.cache_for(item)
                env=dict(os.environ,**cache.environment(),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
                return observe([sys.executable,'-m','tplmachine.research.pretrained26','extract',str(root),'--item',str(request)],out/'cpu.log',timeout=1800,env=env)
            with cf.ThreadPoolExecutor(max_workers=2) as pool:
                prepared=list(pool.map(prepare,wave))
            downloads.wait_for_downloads()
            groups=[];cpu_reports={}
            for item,receipt in zip(wave,prepared):
                out=model_dir(root,item);report=read_json(out/'cpu_validation.json') if (out/'cpu_validation.json').exists() else {'model':item['repo'],'stages':dict.fromkeys(STAGES,'not_attempted')}
                report['cpu_worker']=receipt
                if receipt['returncode']:
                    report['status']='cpu_failed';write_json(out/'validation_result.json',report);reports.append(report);continue
                fixtures=read_json(out/'fixtures.json')
                for row in fixtures:
                    row.update(weights_origin='pretrained',model_revision=item['revision'],inputs_origin=report.get('inputs_origin'),graph_origin='actual_model_execution',validation_scope='exact_stateless_contract',priority=item['priority'],previously_seen=item['previously_seen'])
                    previous_row=history.get(row['query_id'])
                    if previous_row and previous_row['split']!=row['split']:row['split']='reuse_only'
                    else:history.setdefault(row['query_id'],{'split':row['split'],'origins':[{'model':item['repo']}]})
                write_json(out/'fixtures.json',fixtures);write_json(root/'dataset/canonical_contracts.json',history)
                destination=root/'dataset/measurements'/item['repo'].replace('/','--')
                sealed=[{'query_id':w['query_id'],'candidates':[{'rank':i,'candidate_id':j['candidate_id'],'plan':j['plan']} for i,j in enumerate(candidate_jobs(w,destination,6,digest(scope(POLICY['protocol_version']))))]} for w in fixtures]
                seal={'prediction_kind':'existing_typed_rule_order_baseline','learned_predictor_used':False,'labels_used':False,'split':item['split'],'predictions':sealed}
                sealpath=out/'prediction_seal.json'
                if sealpath.exists() and read_json(sealpath)!=seal:raise InputError('pre-label ranking seal changed')
                write_json(sealpath,seal)
                report['stages']['TPL_CANDIDATES_GENERATED']='passed'
                gaps=read_json(out/'support_gaps.json')
                for gap in gaps:
                    reason=gap.get('reason','')
                    if 'not registered' in reason or 'registered semantic translator' in reason:
                        append(root/'reports/FHA_SUPPORT_GAPS.jsonl',{'model':item['repo'],'revision':item['revision'],'source':gap,'classification':'missing_semantic_translation','next':'official SDK then decomposition then reusable TCL; do not infer kernel support from a model-loader failure'})
                groups.append({'item':item,'fixtures':fixtures,'destination':destination})
                cpu_reports[item['repo']]=report
            if groups:
                from .multi_model_queue import measure_models
                config={'measurement_policy':POLICY,'candidates_per_query':6,'prepared_queue_jobs':70,'device_batch_jobs':1,'prepared_queue_bytes':512*1024**2,'window_budget_s':1800,'max_measurements':5000,'device_hard_timeout_s':600}
                results=measure_models(root,groups,config,stop=stop,phase='pretrained26')
                for group in groups:
                    item=group['item'];fixtures=group['fixtures'];destination=group['destination']
                    out=model_dir(root,item);report=cpu_reports[item['repo']]
                    accepted,failed=results[item['repo']]
                    report.update(status='processed',npu_measured_candidates=len(accepted),failed_candidates=len(failed),whole_model_state_validation='not_established' if item['structure'] in ('decoder','moe','ssm','encdec','audio_seq2seq','vlm','video_vlm') else 'not_applicable',fxbex_reload='not_established')
                    for stage in ('NPU_SUBGRAPH_COMPILED','NPU_SUBGRAPH_NUMERICAL_PASSED','NPU_SUBGRAPH_BENCHMARKED'):
                        report['stages'][stage]='passed_for_'+str(len(accepted))+'_candidates' if accepted else 'not_established'
                    observations=[read_json(p) for p in destination.glob('prepared/*/measurement.json')]
                    report['npu_compiled_candidates']=len(list(destination.glob('prepared/*/prepare.json')))
                    report['npu_numerical_pass_candidates']=sum(r.get('numerical_passed') is True and r.get('cpu_routes')==0 and r.get('unknown_graphs')==0 for r in observations)
                    report['stages']['NPU_SUBGRAPH_COMPILED']='passed_for_'+str(report['npu_compiled_candidates'])+'_candidates' if report['npu_compiled_candidates'] else 'not_established'
                    report['stages']['NPU_SUBGRAPH_NUMERICAL_PASSED']='passed_for_'+str(report['npu_numerical_pass_candidates'])+'_candidates' if report['npu_numerical_pass_candidates'] else 'not_established'
                    report['selection_loss']=selection_loss(sealed,accepted)
                    report['stage_scopes']={'subgraph':'stateless tensor contracts only','whole':'exported native-precision forward, state/generation separately unverified'}
                    report['feature_roles']={'X1':'precompile semantic graph/input contract','X2':'precompile typed plan features','postcompile_metadata':'artifact bytes and compiler IR counts; not precompile features','Y':'verified sum(block_elapsed_ns)/sum(block_repeat_count)','feature_engine':'existing research features; no unimplemented v3 capability claimed'}
                    # Whole model attempts are separate, retaining original native precision.
                    if report.get('whole_export')=='passed' and not stop():
                        from fxbex.settings import lock_path
                        lease=lock_path();lease.parent.mkdir(parents=True,exist_ok=True)
                        with lease.open('a') as fd:
                            fcntl.flock(fd,fcntl.LOCK_EX)
                            handle=fd.fileno()
                            env=dict(os.environ,FXBEX_NPU_LOCK_FD=str(handle),RAYON_NUM_THREADS='5')
                            whole=observe([sys.executable,'-m','tplmachine.research.pretrained_whole',str(out/'full_model')],out/'whole.log',timeout=900,env=env,pass_fds=(handle,))
                        report['whole_worker']=whole
                        from .watchdog import device_health
                        health=device_health(whole['pid']);report['whole_device_health']=health
                        if not health['safe_to_admit_next']:raise InputError('whole worker left NPU unhealthy; halt queue')
                        if (out/'full_model/npu_validation.json').exists():
                            data=read_json(out/'full_model/npu_validation.json');report['whole_model']=data
                            for stage in ('NPU_WHOLE_MODEL_COMPILED','NPU_WHOLE_MODEL_EXECUTED','NPU_WHOLE_MODEL_VALIDATED'):
                                report['stages'][stage]=data.get('stages',{}).get(stage,'not_established')
                    remaining=read_json(destination/'pretrained26-result.json')['remaining']
                    report['remaining_candidates']=remaining
                    report['status']='completed_with_gaps' if failed or remaining or report['stages']['NPU_WHOLE_MODEL_VALIDATED']!='passed' else 'stateless_forward_validated'
                    write_json(out/'validation_result.json',report);reports.append(report)
                    if not remaining and report['stages']['NPU_WHOLE_MODEL_VALIDATED']=='passed' and report['whole_model_state_validation'] in ('passed','not_applicable'):
                        write_json(out/'complete.json',{'model':item['repo'],'status':'processed','remaining_candidates':0})
                        cache=downloads.cache_for(item)
                        with cache.lock():cache.cleanup_completed(out/'complete.json')
            cleanup_finished_caches(root,rows)
            # Refill only after all performance windows in this CPU wave finish.
            for item in wave:downloads.consumed(item)
            write_json(root/'progress.json',{'models_finished':len(reports),'total':26,'stop':stop(),'time':time.time()})
            summarize(root,reports)
    result={'status':'stopped_by_request' if stop() else 'queue_exhausted','models_attempted':len(reports),'total':26,'training_performed':False,'llm_calls':0}
    write_json(root/'result.json',result);summarize(root,reports);return 0


def selection_loss(sealed,accepted):
    times={r['candidate_id']:r['duration_mean_ns'] for r in accepted}
    result=[]
    for query in sealed:
        candidates=query['candidates']
        values=[times[c['candidate_id']] for c in candidates if c['candidate_id'] in times]
        if not candidates or not values:continue
        recommended=candidates[0]['candidate_id']
        result.append({'query_id':query['query_id'],'recommended':recommended,
                       'valid_comparisons':len(values),'best_measured_ns':min(values),
                       'regret':times[recommended]/min(values)-1 if recommended in times else None,
                       'status':'measured' if recommended in times else 'recommended_candidate_not_measured'})
    return result


def summarize(root,reports):
    root=Path(root);write_json(root/'reports/model_results.json',reports)
    lines=['# Pretrained 26-model validation','', '| Model | CPU forward | NPU candidates | Whole NPU forward validation | Status / reason |','|---|---|---:|---|---|']
    for r in reports:
        stages=r.get('stages',{});reason=str(r.get('reason',r.get('status','unknown'))).replace('|','/')[:180]
        lines.append('| '+r['model']+' | '+stages.get('PRETRAINED_CPU_FORWARD_PASSED','not_attempted')+' | '+str(r.get('npu_measured_candidates',0))+' | '+stages.get('NPU_WHOLE_MODEL_VALIDATED','not_attempted')+' | '+reason+' |')
    (root/'reports').mkdir(parents=True,exist_ok=True);(root/'reports/MODEL_MATRIX.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','extract']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--item');a=p.parse_args()
    if a.action=='extract':return extract_worker(a.root,a.item)
    if not a.previous:raise InputError('--previous is required')
    try:return run(a.root,a.previous)
    except Exception as exc:
        write_json(Path(a.root)/'result.json',{'status':'safe_stop','error':type(exc).__name__,'reason':str(exc)[:1600],'traceback':traceback.format_exc()[-4000:],'raw_data_preserved':True})
        return 2


if __name__=='__main__':raise SystemExit(main())
