"""Opt-in torch.library dispatch to prepared public TCL/Runnable kernels.

No ATen override, global backend fallback, automatic CPU computation or inference
compilation. Preparing an admitted graph is explicit and requires the real SDK.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from threading import RLock
from typing import Any
import uuid
import re

from .aten import AtenCandidate, Unsupported, lower_aten_node, tensor_spec


_LOCK = RLock()
_REGISTRATIONS: dict[str, tuple[Any, ...]] = {}


def _release(names):
    with _LOCK:
        for name in names:
            # Dropping the owning public Library removes its registrations.
            _REGISTRATIONS.pop(name, None)


def _is_export_guard(module, node):
    # Torch 2.10 adds this exact guard module during ExportedProgram.module().
    # Preserve it as host shape validation; arbitrary call_module is unsupported.
    from torch.export import _unlift
    guard_type = getattr(_unlift, 'GuardsFn', None)
    return (node.op == 'call_module' and node.target == '_guards_fn'
            and guard_type is not None and type(module.get_submodule(node.target)) is guard_type
            and not node.users and not node.kwargs
            and all(getattr(arg, 'op', None) == 'placeholder' for arg in node.args))


def _state_memory_preflight(exported):
    import torch
    tensors = {}
    for value in (*exported.state_dict.values(), *getattr(exported, 'constants', {}).values()):
        if isinstance(value, torch.Tensor):
            tensors[id(value)] = value
    state_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    if state_bytes <= 64 * 1024**2:
        return {'state_bytes': state_bytes, 'budget_check': 'below_64MiB_threshold'}
    from .research.watchdog import memory_budget
    budget = memory_budget()
    available, reserve = budget.get('available_bytes'), budget.get('reserve_bytes')
    if (type(available) is not int or type(reserve) is not int
            or 3 * state_bytes > available - reserve):
        raise Unsupported('MEMORY_BUDGET', 'insufficient or unknown memory headroom for state copies; preparation not started')
    return {'state_bytes': state_bytes, 'budget_check': 'passed',
            'required_bytes': 3 * state_bytes, 'available_bytes': available, 'reserve_bytes': reserve}


def register_prepared(candidate: AtenCandidate, execute, *, device: str = 'furiosa:0',
                         allow_cpu_reference: bool = False):
    """Register a new namespace op; execute must already be a prepared NPU callable.

    This low-level binding accepts trusted Python callbacks. It does not certify
    their execution device; only official runtime traces establish NPU execution.
    """
    import torch
    if not _runtime_supported(candidate):
        raise Unsupported('RUNTIME_RULE_MISSING', 'only admitted static BF16 dense contractions have a prepared runtime adapter')
    if not callable(execute):
        raise TypeError('execute must be a prepared callable')
    target_device = torch.device(device)
    if target_device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError('device must use the installed PrivateUse1 backend name')
    if target_device.index is None:
        raise ValueError('an explicit device index is required')

    def check(args, *, cpu=False):
        if any(x.requires_grad for x in args):
            raise Unsupported('AUTOGRAD_UNSUPPORTED', 'inference tensors without requires_grad required')
        actual = tuple(tensor_spec(x) for x in args)
        if actual != candidate.inputs:
            raise Unsupported('CONTRACT_MISMATCH', 'shape/dtype/stride differs from prepared kernel')
        expected_device = torch.device('cpu') if cpu else target_device
        if any(x.device != expected_device for x in args):
            raise Unsupported('DEVICE_MISMATCH', f'expected all tensors on {expected_device}')

    def implementation(*args):
        check(args)
        result = execute(*args)
        if (not isinstance(result, torch.Tensor) or tuple(result.shape) != candidate.output_shape
                or result.dtype != args[0].dtype or result.device != target_device):
            raise RuntimeError('prepared kernel returned invalid shape/dtype/device')
        return result

    def meta(*args):
        # FakeTensor uses the Meta implementation for propagation, never compute.
        if tuple(tensor_spec(x) for x in args) != candidate.inputs:
            raise Unsupported('CONTRACT_MISMATCH', 'metadata differs from prepared kernel')
        return args[0].new_empty(candidate.output_shape)

    def reference(*args):
        check(args, cpu=True)
        return (torch.mm(*args) if candidate.kind=='mm' else torch.bmm(*args) if candidate.kind=='bmm' else torch.nn.functional.linear(*args))

    with _LOCK:
        # Unique names prevent replacing somebody else's registration, including
        # a previous preparation for the same shape with a different executable.
        name = candidate.kind + '_' + uuid.uuid4().hex
        library = torch.library.Library('tclmachine', 'FRAGMENT')
        schema_args = 'Tensor a, Tensor b' + (', Tensor bias' if len(candidate.inputs)==3 else '')
        library.define(f'{name}({schema_args}) -> Tensor')
        library.impl(name, implementation, 'PrivateUse1')
        library.impl(name, meta, 'Meta')
        if allow_cpu_reference:
            library.impl(name, reference, 'CPU')
        op = getattr(torch.ops.tclmachine, name).default
        _REGISTRATIONS[name] = (library, execute, op)
    return op


def _runtime_supported(candidate):
    return candidate.target in ('aten.mm.default','aten.matmul.default','aten.bmm.default','aten.linear.default') and candidate.kind in ('mm','bmm','linear','batch_linear')


def register_prepared_mm(candidate: AtenCandidate, execute, **kwargs):
    """Backward-compatible mm-only registration helper."""
    if candidate.target != 'aten.mm.default' or candidate.kind != 'mm':
        raise Unsupported('RUNTIME_RULE_MISSING', 'mm candidate required')
    return register_prepared(candidate, execute, **kwargs)


def _prepare_mm(candidate: AtenCandidate, *, device: str, compiler_config=None):
    return _prepare_kernel(candidate, device=device, compiler_config=compiler_config)


def _prepare_kernel(candidate: AtenCandidate, *, device: str, compiler_config=None):
    import torch
    import furiosa.torch as ft
    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    if candidate.kind == 'mm':
        from .aten_kernels import mm as kernel
    elif candidate.kind=='bmm':
        from .aten_kernels import bmm as kernel
    elif candidate.kind=='batch_linear':
        if len(candidate.inputs)==3:
            from .aten_kernels import batch_linear_bias as kernel
        else:
            from .aten_kernels import batch_linear as kernel
    elif len(candidate.inputs)==3:
        from .research.tcl_linear import linear_bias as kernel
    else:
        from .aten_kernels import linear as kernel

    class KernelModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kernel = ft.TclModule(kernel)

        def forward(self, *args):
            return self.kernel(*args)[0]

    fixtures = tuple(torch.empty(s.shape, dtype=torch.bfloat16) for s in candidate.inputs)
    exported = torch.export.export(KernelModule(), fixtures, strict=False).run_decompositions()
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(exported)
    if compiler_config is None:
        compiler_config = ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel)
    compiled = ft.compiler.compile(exported, compiler_config)
    runnable = ft.Runnable(compiled).to(device)

    def execute(*args):
        output = runnable(*args)
        return output[0] if isinstance(output, (tuple, list)) else output

    return execute


@dataclass
class PreparedGraph:
    module: Any
    report: dict
    _names: tuple[str, ...] = ()
    _closed: bool = False
    _lifecycle_lock: Any = field(default_factory=RLock, repr=False)

    def __call__(self, *args, **kwargs):
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError('prepared graph is closed')
            return self.module(*args, **kwargs)

    def close(self):
        with self._lifecycle_lock:
            if not self._closed:
                _release(self._names)
                self.module = None
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('prepared graph is closed')
        return self

    def __exit__(self, *exc):
        self.close()


def optimize(exported, *, device: str = 'furiosa:0', compiler_config=None,
             allow_cpu_reference: bool = False) -> PreparedGraph:
    """Prepare admitted kernels, then rewrite a copied FX graph to namespace ops.

    Unsupported graphs fail before compilation. Only inference, static contiguous
    BF16 dense 2D/3D contraction graphs are admitted; unused placeholders and lifted parameters remain
    normal PyTorch module bindings. Compilation occurs here, never in forward().
    """
    import torch
    memory_preflight = _state_memory_preflight(exported)
    module = deepcopy(exported.module())
    candidates, guards = [], []
    bound = dict(module.named_parameters()) | dict(module.named_buffers())
    has_bound_tensors = False
    for node in module.graph.nodes:
        if node.op in ('placeholder', 'output'):
            continue
        if node.op == 'get_attr':
            if node.target not in bound or bound[node.target].requires_grad:
                raise Unsupported('BOUND_STATE_UNSUPPORTED', 'only registered frozen inference tensors are supported')
            has_bound_tensors = True
            continue
        if _is_export_guard(module, node):
            guards.append({'node': node.name, 'kind': 'torch_export_input_metadata_guard',
                           'execution': 'host_metadata_validation'})
            continue
        candidate = lower_aten_node(node)
        if not _runtime_supported(candidate):
            raise Unsupported('RUNTIME_RULE_MISSING', f'{candidate.target}: candidate source exists but no runtime adapter')
        candidates.append((node, candidate))
    if not candidates:
        raise Unsupported('NO_RUNTIME_NODES', 'graph contains no supported runtime calls')
    # Validate before touching the SDK or constructing a device context.
    if not isinstance(device, str) or re.fullmatch(r'furiosa:[0-9]+', device) is None:
        raise ValueError('an explicit furiosa device index is required, e.g. furiosa:0')
    records, cache, names = [], {}, []
    try:
        for node, candidate in candidates:
            key = (candidate.target, candidate.inputs, candidate.output_shape)
            if key not in cache:
                prepare = _prepare_mm if candidate.kind == 'mm' else _prepare_kernel
                register = register_prepared_mm if candidate.target == 'aten.mm.default' else register_prepared
                execute = prepare(candidate, device=device, compiler_config=compiler_config)
                cache[key] = register(candidate, execute, device=device,
                                                  allow_cpu_reference=allow_cpu_reference)
                names.append(cache[key]._schema.name.split('::', 1)[1])
            op = cache[key]
            if candidate.target=='aten.linear.default' and len(candidate.inputs)==2:
                node.args=node.args[:2]
            node.target = op
            records.append({'node': node.name, 'original_target': candidate.target,
                            'prepared_target': str(op), 'rule_id': candidate.rule_id,
                            'shape': list(candidate.output_shape)})
        module.graph.lint()
        module.recompile()
        if has_bound_tensors:
            module.to(device)
    except BaseException:
        _release(names)
        raise
    return PreparedGraph(module, {'schema': 'tclmachine.prepared-aten.v1', 'nodes': records,
        'device': device, 'cpu_reference_registered': allow_cpu_reference,
        'compilation': 'completed', 'npu_execution': 'not_run',
        'numerical_vs_npu': 'not_run', 'runtime_compilation': False,
        'memory_preflight': memory_preflight,
        'host_metadata_guards': guards, 'unique_prepared_contracts': len(cache)}, tuple(names))


def prepare_model(model, example_inputs: tuple, **kwargs) -> PreparedGraph:
    import torch
    if not isinstance(example_inputs, tuple):
        raise TypeError('example_inputs must be a tuple')
    exported = torch.export.export(model, example_inputs, strict=False)
    return optimize(exported, **kwargs)
