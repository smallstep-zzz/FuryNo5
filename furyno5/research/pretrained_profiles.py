"""Public pretrained loaders and recorded input adapters for the fixed follow-up."""
import importlib, json
from pathlib import Path
from ..io import read_json, InputError


def load(item, hub):
    import torch
    backend = item['implementation_library']
    kwargs = dict(revision=item['revision'], cache_dir=str(hub), local_files_only=True)
    if item.get('component'):
        kwargs['subfolder'] = item['component']
    if backend == 'timm':
        import timm
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download
        cfg = item['config']
        model = timm.create_model(cfg['architecture'], pretrained=False,
                                  num_classes=cfg.get('num_classes', 1000))
        file = next(f for f in item['download_files'] if f.endswith('.safetensors'))
        checkpoint = hf_hub_download(item['repo'], file, **kwargs)
        model.load_state_dict(load_file(checkpoint), strict=True)
        from transformers import PretrainedConfig
        model.config = PretrainedConfig(**cfg)
        model.config.image_size = 224
        return model.eval(), {'missing_keys': [], 'strict_state_dict': True}
    cls = getattr(importlib.import_module(backend), item['implementation_class'])
    if backend == 'transformers':
        kwargs.update(trust_remote_code=False, dtype='auto', output_loading_info=True,
                      use_safetensors=item['safetensors'])
        if item['loader'] in ('text', 'causal', 'seq2seq'):
            kwargs['attn_implementation'] = 'eager'
    else:
        dtype = item.get('stored_dtype')
        if dtype in ('float32', 'float16', 'bfloat16'):
            kwargs['torch_dtype'] = getattr(torch, dtype)
        kwargs.update(use_safetensors=item['safetensors'], output_loading_info=True)
    model, loading = cls.from_pretrained(item['repo'], **kwargs)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise InputError('incomplete pretrained state: '+str(loading)[:1000])
    if sum(p.numel() for p in model.parameters()) > 20_000_000_000:
        raise InputError('20B parameter ceiling exceeded')
    return model.eval(), loading


def inputs(item, model, hub, root):
    import torch
    family = item['structure']
    kwargs = dict(revision=item['revision'], cache_dir=str(hub), local_files_only=True,
                  trust_remote_code=False)
    text = 'Explain how careful measurement helps compare different computer implementations. '
    if item['loader'] in ('text', 'causal', 'seq2seq'):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(item['repo'], **kwargs)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise InputError('tokenizer has no padding or EOS token')
            tokenizer.pad_token = tokenizer.eos_token
        def build(dtype, size, batch):
            values = tokenizer([text*32]*batch, max_length=size, truncation=True,
                               padding='max_length', return_tensors='pt')
            values = {k:v for k,v in values.items() if k in ('input_ids','attention_mask')}
            if item['loader'] == 'causal':values['use_cache'] = False
            if item['loader'] == 'seq2seq':
                start = model.config.decoder_start_token_id
                if start is None:start = tokenizer.pad_token_id
                values['decoder_input_ids'] = torch.full((batch,4),start,dtype=torch.int64)
            return values
        return build, 'tokenized_fixed_text'
    if family in ('diffusion_unet', 'diffusion_transformer'):
        def build(dtype,size,batch):
            config = model.config
            spatial = config.sample_size
            spatial = spatial if isinstance(spatial,int) else spatial[0]
            noise = torch.randn(batch,config.in_channels,spatial,spatial,dtype=dtype,
                                generator=torch.Generator().manual_seed(1937))
            if family == 'diffusion_unet':return {'sample':noise,'timestep':torch.tensor(1)}
            return {'hidden_states':noise,'timestep':torch.ones(batch,dtype=torch.int64),
                    'class_labels':torch.zeros(batch,dtype=torch.int64)}
        return build, 'seeded_native_diffusion_noise'
    if family in ('audio_seq2seq','audio_ctc'):
        import soundfile as sf
        from transformers import AutoFeatureExtractor
        samples, rate = sf.read(Path(root)/'assets/audio.flac')
        processor = AutoFeatureExtractor.from_pretrained(item['repo'],**kwargs)
        def build(dtype,size,batch):
            result = processor([samples[:size]]*batch,sampling_rate=rate,return_tensors='pt',padding=True)
            result = {k:(v.to(dtype) if v.is_floating_point() else v) for k,v in result.items()}
            if family == 'audio_seq2seq':
                result['decoder_input_ids'] = torch.full((batch,4),model.config.decoder_start_token_id,dtype=torch.int64)
            return result
        return build, 'recorded_audio'
    from PIL import Image
    image = Image.open(Path(root)/'assets/image.png').convert('RGB')
    if item['implementation_library'] == 'timm':
        from timm.data import create_transform, resolve_model_data_config
        config = resolve_model_data_config(model)
        def build(dtype,size,batch):
            transform = create_transform(**dict(config,input_size=(3,size,size)),is_training=False)
            return {'pixel_values':torch.stack([transform(image)]*batch).to(dtype)}
        # Timm takes a positional image rather than pixel_values.
        class Wrapper(torch.nn.Module):
            def __init__(self, inner):super().__init__();self.inner=inner;self.config=inner.config
            def forward(self,pixel_values):return self.inner(pixel_values)
        model._tpl_timm_wrapper = Wrapper  # caller wraps before capture
        return build, 'recorded_image'
    if family == 'diffusion_vae':
        import numpy as np
        def build(dtype,size,batch):
            array = np.asarray(image.resize((size,size)),dtype='float32')/127.5-1
            tensor = torch.from_numpy(array).permute(2,0,1).contiguous().to(dtype)
            return {'sample':tensor.unsqueeze(0).repeat(batch,1,1,1)}
        return build, 'recorded_image'
    if family in ('vlm','video_vlm'):
        if family == 'video_vlm':raise InputError('recorded video input/state adapter not available; do not substitute repeated images')
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(item['repo'],**kwargs)
        prompt = processor.apply_chat_template([{'role':'user','content':[
            {'type':'image'},{'type':'text','text':'Describe the scene.'}]}],tokenize=False,add_generation_prompt=True)
        def build(dtype,size,batch):
            data = processor(text=[prompt]*batch,images=[image]*batch,return_tensors='pt',padding=True)
            return {k:(v.to(dtype) if v.is_floating_point() else v) for k,v in data.items()}
        return build, 'recorded_image_and_fixed_text'
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(item['repo'],**kwargs)
    def build(dtype,size,batch):
        values = processor(images=[image]*batch,return_tensors='pt')
        return {k:(v.to(dtype) if v.is_floating_point() else v) for k,v in values.items()}
    return build, 'recorded_image_native_processor_resolution'
