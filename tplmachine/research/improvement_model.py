"""Configuration-derived transformer matmul cost corpus; no weights or downloads."""
import hashlib
import os
import tempfile
from pathlib import Path

from ..io import InputError, digest, file_digest, read_json, write_json


def tiny_ve_supported(shape):
    # Finite initialized corpus probes only; never a general ATen runtime rewrite.
    m,k,n=shape
    return 1<=m<=32 and (k,n) in {(8,32),(8,8),(8,4),(16,16),(8,16),(32,8)}


def contracts(config, model, rows):
    cfg = config.get('text_config', config)
    if cfg.get('model_type')=='gpt2':
        cfg=dict(cfg,hidden_size=cfg.get('n_embd'),intermediate_size=cfg.get('n_inner') or 4*cfg.get('n_embd',0),
                 num_hidden_layers=cfg.get('n_layer'),num_attention_heads=cfg.get('n_head'))
    required = ('hidden_size', 'intermediate_size', 'num_hidden_layers')
    if any(type(cfg.get(k)) is not int or cfg[k] < 1 for k in required):
        raise InputError('configuration needs positive projection dimensions; no model-name alias inference')
    h, n, layers = (cfg[k] for k in required)
    if any(cfg.get(key, 1) not in (None, 1) for key in ('num_experts', 'num_local_experts', 'n_routed_experts')):
        raise InputError('dense extractor does not cover MoE total-parameter accounting')
    if type(cfg.get('vocab_size', 0)) is not int or cfg.get('vocab_size', 0) < 0:
        raise InputError('invalid vocabulary dimension')
    model_type = cfg.get('model_type', config.get('model_type'))
    if model_type == 'mamba':
        fields = ('state_size', 'expand', 'time_step_rank', 'conv_kernel')
        if any(type(cfg.get(k)) is not int or cfg[k] < 1 for k in fields):
            raise InputError('Mamba1 needs explicit positive state_size, expand, time_step_rank and conv_kernel')
        state, expand, rank, conv = (cfg[k] for k in fields)
        if n != h * expand:
            raise InputError('Mamba1 intermediate_size must equal hidden_size * expand')
        roles = {'in_proj': (h, 2*n), 'x_proj': (n, rank + 2*state),
                 'dt_proj': (rank, n), 'out_proj': (n, h)}
        # Includes state, convolution, biases and two embedding matrices conservatively.
        upper = layers * (sum(k*out for k, out in roles.values()) + n*state + n*conv + 10*n + 8*h)
    else:
        if isinstance(model_type, str) and model_type.startswith('mamba'):
            raise InputError('only documented Mamba1 projections are covered')
        heads = cfg.get('num_attention_heads')
        if type(heads) is not int or heads < 1:
            raise InputError('configuration needs positive num_attention_heads')
        head = cfg.get('head_dim', h // heads)
        kv = cfg.get('num_key_value_heads', heads)
        if type(head) is not int or head < 1 or type(kv) is not int or not 1 <= kv <= heads:
            raise InputError('invalid attention dimensions')
        if 'head_dim' not in cfg and h % heads:
            raise InputError('nonintegral head dimension requires an explicit head_dim')
        roles = {'up': (h, n), 'down': (n, h), 'q': (h, heads*head),
                 'k': (h, kv*head), 'v': (h, kv*head), 'o': (heads*head, h)}
        if model_type=='gpt2':
            roles={'qkv':(h,3*h),'up':(h,n),'down':(n,h),'o':(h,h)}
        elif model_type != 'phi':
            roles = {'gate': (h, n), **roles}
        upper = layers * (sum(k*out for k, out in roles.values()) + 8*h + 4*n)
    upper += 2 * cfg.get('vocab_size', 0) * h
    if upper > 20_000_000_000:
        raise InputError('configuration upper estimate exceeds20B; large model test not requested')
    if not rows or len(rows) > 32 or any(type(m) is not int or not 1 <= m <= 4096 for m in rows):
        raise InputError('row bucket list must contain1..32 values in1..4096')
    return [{'model': model, 'role': role, 'operator': 'aten.mm.default', 'dtype': 'bfloat16',
             'accumulator_dtype': 'float32', 'output_dtype': 'bfloat16', 'shape': [m,k,out],
             'origin': 'configuration_derived; no traced model or checkpoint weights',
             'config_sha256': digest(config), 'parameter_upper_estimate': upper}
            for m in sorted(set(rows)) for role, (k,out) in roles.items()]


def region_tasks(config,model,mm_tasks):
    """Config-sized synthetic regions, not a claim of model-layer adjacency."""
    cfg=config.get('text_config',config)
    if cfg.get('hidden_act',cfg.get('hidden_activation'))!='silu':return []
    if cfg.get('num_hidden_layers',0)<2:return []
    gates=[t for t in mm_tasks if t['role']=='gate']
    return [dict(t,role='two_block_mlp',operator='region.gated_mlp_pair',blocks=2,
                 origin='configuration-sized synthetic closed MLP pair; not traced adjacent model layers')
            for t in gates]


def generate(config_path, model, data_root, rows):
    import furiosa.tcl as tcl
    from ..aten_kernels import mm
    config=read_json(config_path)
    tasks = contracts(config, model, rows)
    tasks += region_tasks(config,model,tasks)
    root = Path(data_root) / 'sources'
    root.mkdir(parents=True, exist_ok=True)
    generated={}
    for task in tasks:
        m,k,n = task['shape']
        is_region=task['operator']=='region.gated_mlp_pair'
        tiny=not is_region and tiny_ve_supported(task['shape'])
        rule_hash=(digest({name:file_digest(Path(__file__).parents[1]/name) for name in ('mlp_regions.py','mlp_kernels.py')})
                   if is_region else file_digest(Path(__file__).parents[1]/'aten_kernels.py'))
        if tiny:
            rule_hash=digest([rule_hash,file_digest(Path(__file__).with_name('tiny_mm.py'))])
            task.update(implementation='tiny_ve',finite_input_contract=True)
        identity = digest({'rule_sha256': rule_hash,
                           'shape': task['shape'], 'dtype': task['dtype']})
        path = root / (identity + '.tc')
        if identity not in generated:
            if is_region:
                from ..mlp_regions import pair
                source=tcl.specialize_kernel(pair,{'M':m,'H':k,'N':n,'NN':2*n}).dsl
            else:
                kernel=mm
                if tiny:
                    from .tiny_mm import mm as kernel
                source = tcl.specialize_kernel(kernel, {'M':m,'K':k,'N':n}).dsl
            if not path.exists():
                fd,name=tempfile.mkstemp(dir=root,prefix='.tcl-')
                try:
                    with os.fdopen(fd,'w') as stream:stream.write(source)
                    try:os.link(name,path)
                    except FileExistsError:pass
                finally:os.unlink(name)
            if file_digest(path)!=hashlib.sha256(source.encode()).hexdigest():
                raise InputError('retained TCL source differs from the typed generator; preserve and investigate')
            generated[identity]=True
        task['source'] = str(path.resolve())
    return tasks


def run(config_path, model, data_root, report_root, *, rows, workers=4, train=False):
    from ..improvement import Workspace, collect, fit_tool_surrogate
    report_root=Path(report_root)
    if report_root.exists():raise InputError('preserve completed/failed reports; use a new output directory')
    stage='workload_generation'
    try:
        tasks = generate(config_path, model, data_root, rows)
        stage='tool_collection'
        result = collect(tasks, data_root, report_root, workers=workers)
    except Exception as exc:
        failure={'stage':stage,'message':type(exc).__name__+': '+str(exc)[:1200],
                 'sample_key':digest({'config':str(config_path),'model':model,'rows':rows}),
                 'context':{'model':model,'config':str(config_path)}}
        write_json(report_root/'failure.json',failure)
        work=Workspace(data_root)
        try:work.issue(failure);work.report(report_root)
        finally:work.close()
        raise
    result.update(model=model, source_config=str(Path(config_path).resolve()),
                  source_config_sha256=file_digest(config_path),
                  scope='configuration-derived BF16 mm and explicit SiLU closed-region cost corpus; not model conversion/adjacency validation')
    if train:
        try:
            result['surrogate'] = fit_tool_surrogate(data_root, report_root, Path(report_root) / 'models/compiler-estimate')
        except Exception as exc:
            # Keep successful data if optional ML dependencies or fitting fail.
            result['surrogate'] = {'status':'failed', 'error':type(exc).__name__, 'message':str(exc)[:1000],
                                   'hardware_predictor_changed':False}
            work=Workspace(data_root)
            try:work.issue({'stage':'surrogate_training','message':str(exc)[:1000],
                'sample_key':digest({'config':result['source_config_sha256']}),'context':{'model':model}})
            finally:work.close()
        work=Workspace(data_root)
        try:result['feedback']=work.report(Path(report_root)/'post-training')
        finally:work.close()
    write_json(Path(report_root) / 'summary.json', result)
    return result
