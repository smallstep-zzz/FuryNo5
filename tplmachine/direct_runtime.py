"""Explicit model-to-Runnable preparation; no FXB or CPU model fallback."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


def _sdk_versions():
    from importlib.metadata import version
    return {name: version(name) for name in ('torch', 'furiosa-torch', 'furiosa-tcc')}


def _restore_runnable(raw):
    import furiosa.torch as ft
    return ft.ir.Runnable.deserialize(raw)


def prepare_model(model, example_inputs, *, artifact_root, device='furiosa:0', defer_device=False, spatial_convolutions=False, cast_all_activations=False, preserve_ops=(), official_kernels=(), rewrites=()):
    import torch
    import furiosa.torch as ft
    from .edf_export import bind_exported
    from .export import normalize_metadata_assertions
    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    started = time.perf_counter()
    from .public_decompositions import inference_decompositions,lower_boolean_casts,fold_static_frequency_tables
    from torch._decomp import get_decompositions
    decompositions = inference_decompositions(preserve_ops)
    decompositions.update(get_decompositions([torch.ops.aten.linalg_vector_norm.default]))
    from .public_decompositions import inference_batch_norm
    decompositions[torch.ops.aten._native_batch_norm_legit_no_training.default] = inference_batch_norm
    routed_kernels = {}
    if official_kernels:
        # Qualified ops become Furiosa's own TCL kernels before the inference table runs.
        from .official_kernels import route_official_kernels
        model, routed_kernels = route_official_kernels(model, example_inputs, tuple(official_kernels))
    # A routed GraphModule is already eval-exported; TclModule refuses eval().
    exported = torch.export.export(model if routed_kernels else model.eval(), tuple(example_inputs), strict=False)
    folded, frequency_tables = fold_static_frequency_tables(exported)
    if frequency_tables:
        exported = torch.export.export(folded, tuple(example_inputs), strict=False)
    from . import semantic_ops
    semantic=semantic_ops.apply(exported, preserve_ops, rewrites)
    exported = exported.run_decompositions(decompositions)
    boolean_cast_rewrites=lower_boolean_casts(exported)
    convolution_rewrites=0
    if spatial_convolutions:
        from .spatial_convolution import lower_spatial_convolutions
        exported,convolution_rewrites=lower_spatial_convolutions(exported,example_inputs,decompositions)
    normalize_metadata_assertions(exported)
    bindings = bind_exported(exported, tuple(example_inputs))
    export_s = time.perf_counter() - started
    started = time.perf_counter()
    # BF16 models use the official parameter-casting path; FP32 models stay strict.
    allow_parameter_casts=any(v.dtype==torch.bfloat16 for v in model.parameters()) and not any(v.dtype==torch.float32 for v in model.parameters())
    if cast_all_activations and not allow_parameter_casts:raise ValueError('activation casting is explicit BF16-model qualification only')
    options = ft.config.CompilerConfig(implicit_type_casting=allow_parameter_casts, implicit_type_casting_all_activation=cast_all_activations)
    # Preserved ops change the compiled graph without changing bindings: part of the cache key.
    policy={'implicit_type_casting':allow_parameter_casts,'implicit_type_casting_all_activation':cast_all_activations}
    if semantic['preserved_ops']:policy['preserved_ops']=semantic['preserved_ops']
    if official_kernels:policy['official_kernels']=sorted(official_kernels)
    if rewrites:policy['rewrites']=sorted(set(rewrites))
    compatibility=_sdk_versions();compiled=None
    # Reuse only exact source/bindings, SDK and compiler policy; hash every new load.
    for stored in (Path(artifact_root)/'runnable').glob('*/contract.json'):
        old=json.loads(stored.read_text())
        if old.get('bindings')!=bindings.contract or old.get('compatibility')!=compatibility or old.get('compiler_policy')!=policy:continue
        saved=(stored.parent/'model.runnable').read_bytes()
        if hashlib.sha256(saved).hexdigest()!=old['sha256']:raise RuntimeError('retained Runnable integrity conflict')
        compiled=_restore_runnable(saved);break
    reused=compiled is not None
    if not reused:compiled = ft.compiler.compile(exported, options)
    compile_s = time.perf_counter() - started
    raw = bytes(compiled.serialize())
    contract = {'artifact_owner': 'TCLMachine', 'artifact_kind': 'sdk-runnable',
                'sha256': hashlib.sha256(raw).hexdigest(), 'bindings': bindings.contract,
                'compatibility': compatibility,
                'cpu_fallback': False, 'npu_execution': 'not_run',
                'compiler_policy':policy}
    if routed_kernels:contract['official_kernels']=routed_kernels
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    root = Path(artifact_root) / 'runnable' / digest
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'model.runnable'
    # Never relabel SDK Runnable serialization as EDF.
    for destination, content in ((path, raw), (root / 'contract.json',
            (json.dumps(contract, indent=2) + '\n').encode())):
        if destination.exists():
            if destination.read_bytes() != content:
                raise RuntimeError('retained Runnable integrity conflict')
            continue
        fd, staged = tempfile.mkstemp(dir=root)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(content); stream.flush(); os.fsync(stream.fileno())
            try: os.link(staged, destination)
            except FileExistsError:
                if destination.read_bytes() != content: raise RuntimeError('concurrent artifact conflict')
        finally: os.unlink(staged)
    report = dict(contract, artifact_path=str(path.resolve()),convolution_rewrites=convolution_rewrites,boolean_cast_rewrites=boolean_cast_rewrites,
                  static_frequency_tables=frequency_tables,
                  retained_artifact_reused=reused,compiler_called=not reused,
                  export_s=export_s, compile_s=compile_s)
    program = None
    resident = []

    class DirectModel:
        def __init__(self): self.report = report; self.closed = False
        def activate(self):
            nonlocal program,resident
            if self.closed:raise RuntimeError('direct model is closed')
            if program is not None:return self
            started=time.perf_counter()
            candidate=ft.Runnable(compiled).to(device)
            fixed=[v.to(device) if spec['kind']!='user_input' else None
                   for v,spec in zip(bindings.runtime_args,bindings.contract['inputs'])]
            program,resident=candidate,fixed
            report['device_load_s']=time.perf_counter()-started
            return self
        def __call__(self, *args):
            if self.closed: raise RuntimeError('direct model is closed')
            if len(args) != len(example_inputs): raise ValueError('input arity changed')
            self.activate()
            from .edf_export import _tensor
            values = []
            for fixed, spec in zip(resident, bindings.contract['inputs']):
                if spec['kind'] == 'user_input':
                    value = args[spec['user_index']]
                    actual = _tensor(value, spec['name'])
                    if any(actual[k] != spec[k] for k in ('shape', 'dtype', 'stride')):
                        raise ValueError('input contract changed')
                    values.append(value.to(device))
                else: values.append(fixed)
            result = program(*values)
            if not isinstance(result, (list, tuple)): result = [result]
            return tuple(x.cpu() for x in result)
        def export_parts(self):
            """What a package builder needs: the SDK Runnable bytes, the ordered input bindings and the CPU tensors
            of every input in Runnable argument order (weights/buffers; user inputs are placeholders to replace)."""
            if self.closed:raise RuntimeError('direct model is closed')
            return {'runnable':raw,'bindings':bindings.contract,'runtime_args':tuple(bindings.runtime_args)}
        def close(self):
            nonlocal program, resident, compiled, bindings, example_inputs
            resident = []; program = None; compiled = None; bindings = None; example_inputs = (); self.closed = True
        def __enter__(self): return self
        def __exit__(self, *exc): self.close()
    prepared=DirectModel()
    if not defer_device:prepared.activate()
    return prepared
