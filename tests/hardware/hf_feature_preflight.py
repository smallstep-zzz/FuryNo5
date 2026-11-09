"""Task-adapter HF graph capture only; no NPU, EDF compilation or support claims."""
import argparse,collections,gc,hashlib,importlib,json,os,time,traceback
from pathlib import Path
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['HF_HUB_OFFLINE']='1'

def headroom():
    root=Path('/sys/fs/cgroup');limit=(root/'memory.max').read_text().strip()
    if limit=='max':return None
    stats=dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
    clean=max(0,int(stats.get('file',0))-sum(int(stats.get(k,0)) for k in ('shmem','file_dirty','file_writeback','unevictable')))
    return int(limit)-int((root/'memory.current').read_text())+clean

def capture(model,args,path,identity):
    import torch
    from tplmachine.aten import RULES
    r=dict(identity,status='capturing',input_shapes=[list(v.shape) for v in args],input_dtypes=[str(v.dtype) for v in args])
    started=time.monotonic()
    try:
        ep=torch.export.export(model.eval().requires_grad_(False),tuple(args),strict=False)
        modules=[(name,module) for name,module in ep.graph_module.named_modules() if isinstance(module,torch.fx.GraphModule)]
        ops=collections.Counter();features={};attributes=[]
        for module_name,module in modules:
            for node in module.graph.nodes:
                if node.op=='get_attr':
                    value=module
                    for part in str(node.target).split('.'):value=getattr(value,part)
                    attributes.append({'module':module_name,'target':str(node.target),'type':type(value).__module__+'.'+type(value).__qualname__})
                if node.op!='call_function':continue
                op=str(node.target);ops[op]+=1
                def meta(value):
                    if isinstance(value,torch.fx.Node):value=value.meta.get('val')
                    if isinstance(value,torch.Tensor):return {'shape':[str(x) for x in value.shape],'dtype':str(value.dtype)}
                    return {'kind':type(value).__name__}
                signature={'op':op,'inputs':[meta(a) for a in node.args],'output':meta(node.meta.get('val'))}
                key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
                if key not in features:features[key]={**signature,'count':0,'node':node.name,'module':module_name,'source':str(node.meta.get('stack_trace',''))[-1200:],'module_stack':str(node.meta.get('nn_module_stack',''))[-500:]}
                features[key]['count']+=1
        r.update(status='captured',root_nodes=len(list(ep.graph.nodes)),nested_graphs=len(modules)-1,operator_counts=dict(ops),unique_features=len(features),get_attrs=attributes[:12],finite_rule_unmatched={k:v for k,v in ops.items() if k not in RULES},support_verdict='unknown; finite-rule absence is not SDK/NPU rejection')
        (path.with_suffix('.features.json')).write_text(json.dumps(list(features.values()),indent=2))
    except BaseException as exc:
        r.update(status='capture_failed',error=type(exc).__name__+': '+str(exc)[:2200],stack_tail=traceback.format_exc()[-3500:])
    r['seconds']=time.monotonic()-started;path.write_text(json.dumps(r,indent=2));print(json.dumps({k:r.get(k) for k in ('component','status','root_nodes','unique_features','seconds','error')}),flush=True)
    return r

def run_detection(source,out,size):
    import torch
    from ultralytics import YOLO
    checkpoints=[p for p in source.glob('*.pt') if p.is_file()]
    if len(checkpoints)!=1:raise ValueError('detection task adapter needs one explicit .pt checkpoint in source')
    loaded=YOLO(str(checkpoints[0]));model=loaded.model.eval()
    # Public export mode removes the training/augmentation outputs and NMS host path.
    for module in model.modules():
        if hasattr(module,'export'):module.export=True
        if hasattr(module,'format'):module.format='torchscript'
        if hasattr(module,'dynamic'):module.dynamic=False
    model=model.float().requires_grad_(False)
    return [capture(model,(torch.zeros(1,3,size,size),),out/'detection.json',{'component':'detection','source':str(source),'scope':'raw detection head; no NMS/postprocess; graph capture only'})]

def diffusion_fixture(source,index,component,size):
    import torch
    import re
    library,name=index[component]
    if library not in ('transformers','diffusers'):raise ValueError('unsupported installed model library')
    cls=getattr(importlib.import_module(library),name)
    opts={'local_files_only':True,'dtype':torch.float32} if library=='transformers' else {'local_files_only':True,'torch_dtype':torch.float32}
    files=[p.name for p in (source/component).glob('*.safetensors')]
    base='model' if library=='transformers' else 'diffusion_pytorch_model'
    if base+'.safetensors' not in files:
        variants=[match[1] for file in files if (match:=re.fullmatch(re.escape(base)+r'\.([^.]+)\.safetensors',file))]
        if len(variants)==1:opts['variant']=variants[0]
    loaded=cls.from_pretrained(source/component,**opts).eval().requires_grad_(False)
    if component=='text_encoder':
        cfg=json.loads((source/'tokenizer/tokenizer_config.json').read_text());length=min(int(cfg.get('model_max_length',77)),512)
        class Text(torch.nn.Module):
            def __init__(self,m):super().__init__();self.model=m
            def forward(self,ids):return self.model(input_ids=ids).last_hidden_state.contiguous()
        model=Text(loaded);args=(torch.ones(1,length,dtype=torch.int32),)
    elif component=='unet':
        cfg=loaded.config
        class Denoiser(torch.nn.Module):
            def __init__(self,m):super().__init__();self.model=m
            def forward(self,latent,timestep,condition):return self.model(latent,timestep,encoder_hidden_states=condition,return_dict=False)[0].contiguous()
        model=Denoiser(loaded);args=(torch.zeros(1,cfg.in_channels,size//8,size//8),torch.tensor(1.),torch.zeros(1,77,cfg.cross_attention_dim))
    else:
        channels=loaded.config.latent_channels
        class Decoder(torch.nn.Module):
            def __init__(self,m):super().__init__();self.model=m
            def forward(self,latent):return self.model.decode(latent,return_dict=False)[0].contiguous()
        model=Decoder(loaded);args=(torch.zeros(1,channels,size//8,size//8),)
    return model,args,{'class':library+'.'+name,'weight_variant':opts.get('variant','default')}

def run_diffusion(source,out,size):
    import torch
    index=json.loads((source/'model_index.json').read_text());rows=[]
    for component in ('text_encoder','unet','vae'):
        available=headroom()
        if available is not None and available<12*1024**3:
            rows.append({'component':component,'status':'deferred_memory','headroom_bytes':available});continue
        model=args=None
        try:
            model,args,info=diffusion_fixture(source,index,component,size)
            row=capture(model,args,out/(component+'.json'),{'component':component,'source':str(source),**info,'scope':'FP32 structural capture; no NPU or numerical acceptance'})
        except BaseException as exc:
            row={'component':component,'status':'load_failed','error':type(exc).__name__+': '+str(exc)[:2200],'stack_tail':traceback.format_exc()[-3500:]}
            (out/(component+'.json')).write_text(json.dumps(row,indent=2))
        rows.append(row);del model,args;torch._dynamo.reset();gc.collect()
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=['detection','diffusion'],required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,default=512);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    import torch,importlib.metadata
    torch.set_num_threads(4);torch.manual_seed(24)
    packages={}
    for name in ('torch','transformers','diffusers','ultralytics','opencv-python-headless','furiosa-torch'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    result={'task':a.task,'source':str(a.source),'packages':packages,'available_bytes':headroom(),'npu_execution':'not_run','compiler':'not_run','rows':[]}
    try:result['rows']=run_detection(a.source,a.out,a.size) if a.task=='detection' else run_diffusion(a.source,a.out,a.size)
    except BaseException as exc:result.update(status='adapter_failed',error=type(exc).__name__+': '+str(exc)[:2000],stack_tail=traceback.format_exc()[-3500:])
    else:result['status']='capture_tasks_completed'
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(a.out/'summary.json',flush=True)
if __name__=='__main__':main()
