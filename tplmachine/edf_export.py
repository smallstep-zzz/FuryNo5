"""Offline single-EDF export through the installed public native compiler.

Parameters/buffers remain ordered runtime inputs. No NPU, SDK installation,
checkpoint serialization, official FXB manifest synthesis or model fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from typing import Any
import json
import os
import tempfile
import shutil


class EDFExportError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

    def __reduce__(self):
        # Spawned compiler workers must return the error code and message.
        return type(self), (self.code, *self.args), self.__dict__


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _tensor(value, name):
    import torch
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise EDFExportError('TENSOR_REQUIRED', f'{name}: dense tensor required')
    shape, stride = tuple(value.shape), tuple(value.stride())
    if any(type(n) is not int or n <= 0 for n in shape):
        raise EDFExportError('STATIC_SHAPE_REQUIRED', f'{name}: positive static dimensions required')
    if any(type(n) is not int for n in stride) or not value.is_contiguous():
        raise EDFExportError('LAYOUT_UNSUPPORTED', f'{name}: explicit packing required for noncontiguous tensors')
    if value.device.type != 'cpu':
        raise EDFExportError('HOST_INPUT_REQUIRED', f'{name}: offline compilation expects CPU tensors')
    return {'name': name, 'shape': list(shape), 'dtype': str(value.dtype).removeprefix('torch.'),
            'stride': list(stride)}


@dataclass
class BindingPlan:
    runtime_args: tuple
    contract: dict


def bind_exported(exported, user_inputs: tuple, *, allow_empty_outputs=False) -> BindingPlan:
    """Bind the lifted signature without running the graph or reading tensor values."""
    import torch
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
    from torch.utils import _pytree
    if not isinstance(user_inputs, tuple) or any(not isinstance(x, torch.Tensor) for x in user_inputs):
        raise EDFExportError('FLAT_INPUTS_REQUIRED', 'user_inputs must be a flat tuple of tensors')
    _, provided_spec = _pytree.tree_flatten((user_inputs, {}))
    if exported.call_spec.in_spec != provided_spec:
        raise EDFExportError('INPUT_TREE_UNSUPPORTED', 'captured input tree must match positional tensor tuple without kwargs')
    signature = exported.graph_signature
    if any(s.kind != OutputKind.USER_OUTPUT for s in signature.output_specs):
        raise EDFExportError('MUTATION_UNSUPPORTED', 'state mutation, tokens and other non-user outputs require an explicit adapter')
    placeholders = [n for n in exported.graph.nodes if n.op == 'placeholder']
    if len(placeholders) != len(signature.input_specs):
        raise EDFExportError('SIGNATURE_MISMATCH', 'graph placeholders and exported input signature disagree')
    bound, inputs, user_index = [], [], 0
    for node, spec in zip(placeholders, signature.input_specs):
        if not isinstance(spec.arg, TensorArgument) or node.name != spec.arg.name:
            raise EDFExportError('BINDING_UNSUPPORTED', 'only explicitly named tensor arguments are supported')
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            state = exported.state_dict
            if spec.kind == InputKind.BUFFER and spec.persistent is False:
                state = exported.constants
            if spec.target not in state:
                raise EDFExportError('STATE_BINDING_MISSING', f'missing external checkpoint binding: {spec.target}')
            value = state[spec.target]
            binding = {'kind': 'parameter' if spec.kind == InputKind.PARAMETER else 'buffer', 'target': spec.target}
        elif spec.kind == InputKind.CONSTANT_TENSOR and str(spec.target).endswith('._dfg_tensor'):
            continue  # an official TclModule's kernel graph: the SDK compiler embeds it, it is not a runtime argument
        elif spec.kind == InputKind.USER_INPUT:
            if user_index >= len(user_inputs):
                raise EDFExportError('INPUT_ARITY', 'missing user tensor input')
            value = user_inputs[user_index]
            binding = {'kind': 'user_input', 'user_index': user_index}
            user_index += 1
        else:
            raise EDFExportError('BINDING_UNSUPPORTED', f'{spec.kind}: constants/Python state need an explicit binder')
        actual, captured = _tensor(value, node.name), _tensor(node.meta.get('val'), node.name)
        if actual != captured:
            raise EDFExportError('INPUT_CONTRACT_MISMATCH', f'{node.name}: supplied tensor metadata differs from capture')
        inputs.append(actual | binding)
        bound.append(value)
    if user_index != len(user_inputs):
        raise EDFExportError('INPUT_ARITY', 'too many user tensor inputs')
    outputs = []
    nodes = {n.name: n for n in exported.graph.nodes}
    for spec in signature.output_specs:
        if not isinstance(spec.arg, TensorArgument) or spec.arg.name not in nodes:
            raise EDFExportError('OUTPUT_UNSUPPORTED', 'only tensor outputs are supported')
        outputs.append(_tensor(nodes[spec.arg.name].meta.get('val'), spec.arg.name))
    if not outputs and not allow_empty_outputs:
        raise EDFExportError('OUTPUT_UNSUPPORTED', 'at least one tensor output required')
    for node in exported.graph.nodes:
        if node.op not in ('placeholder', 'call_function', 'output'):
            raise EDFExportError('UNLIFTED_GRAPH', f'{node.op}: parameters and buffers must remain lifted')
        if node.op == 'call_function' and getattr(getattr(node.target, '_schema', None), 'is_mutable', False):
            raise EDFExportError('MUTATION_UNSUPPORTED', 'mutable operators require an explicit state adapter')
    classes = sorted({str(entry[1]) for n in exported.graph.nodes
                      for entry in n.meta.get('nn_module_stack', {}).values()
                      if isinstance(entry, tuple) and len(entry) > 1})
    source = {'kind': 'torch.export.ExportedProgram', 'torch_version': torch.__version__,
              'graph_sha256': sha256(str(exported.graph).encode()).hexdigest(),
              'graph_code_sha256': sha256(exported.graph_module.code.encode()).hexdigest(),
              'binding_metadata_sha256': _digest({'inputs': inputs, 'outputs': outputs}),
              'captured_model_classes': classes, 'checkpoint_values_embedded': False,
              'checkpoint_values_embedded_scope': 'source_graph_only'}
    return BindingPlan(tuple(bound), {'schema': 'tclmachine.edf-export.v1', 'inputs': inputs,
        'outputs': outputs, 'output_tree_spec': _pytree.treespec_dumps(exported.call_spec.out_spec),
        'source_identity': source, 'weights': 'external_checkpoint', 'npu_execution': 'not_run'})


@dataclass
class EDFExport:
    edf_bytes: bytes
    contract: dict

    def retain(self, root=None) -> dict:
        """Retain compiler output in TCLMachine's durable artifact repository."""
        root = Path(root or os.environ.get('TCLMACHINE_ARTIFACT_ROOT',
                    Path.home() / '.local/share/tclmachine/artifacts')) / 'edf'
        root.mkdir(parents=True, exist_ok=True)
        identity = _digest(self.contract)
        destination = root / identity
        staged = Path(tempfile.mkdtemp(prefix='.staging-', dir=root))
        try:
            (staged / 'model.edf').write_bytes(self.edf_bytes)
            (staged / 'contract.json').write_text(json.dumps(self.contract, indent=2) + '\n')
            for name in ('model.edf', 'contract.json'):
                with (staged / name).open('rb') as stream:
                    os.fsync(stream.fileno())
            try:
                os.rename(staged, destination)
            except OSError:
                if not destination.is_dir():
                    raise
                if ((destination / 'model.edf').read_bytes() != self.edf_bytes or
                        json.loads((destination / 'contract.json').read_text()) != self.contract):
                    raise EDFExportError('ARTIFACT_CONFLICT', 'retained EDF or contract is corrupt')
            fd = os.open(root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            if staged.exists():
                shutil.rmtree(staged)
        return {'edf_path': str((destination / 'model.edf').resolve()),
                'contract_path': str((destination / 'contract.json').resolve()),
                'artifact_owner': 'TCLMachine', 'artifact_id': identity}

    def write(self, path: str | Path) -> dict:
        """Write only EDF bytes, exclusively. The caller owns package construction."""
        path = Path(path)
        with path.open('xb') as stream:
            stream.write(self.edf_bytes)
        return self.contract | {'edf_path': str(path.resolve())}


def export_edf(exported, user_inputs: tuple, *, config: dict | None = None,
               target_npu: str = 'renegade', enable_cache: bool = False,
               abi_reader=None, compiler=None, edf_loader=None, artifact_root=None) -> EDFExport:
    """Compile a supported static exported graph into exactly one genuine EDF.

    Injectable compiler/loader/ABI readers are trusted adapters for SDK integration
    and offline tests. Opaque public loader ABI is retained without parsing repr.
    Exact logical/physical coherence remains unknown without an explicit reader.
    """
    try:
        recorded_config = json.loads(json.dumps(config, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise EDFExportError('CONFIG_UNSERIALIZABLE', 'compiler config must have a lossless JSON representation') from exc
    if (config is not None and not isinstance(config, dict)) or recorded_config != config:
        raise EDFExportError('CONFIG_UNSERIALIZABLE', 'compiler config must be a JSON object or None')
    from .graph_capture import normalize_exported
    exported=normalize_exported(exported)
    plan = bind_exported(exported, user_inputs)
    if compiler is None:
        try:
            from furiosa.native_common.compiler import compile as compiler
        except ImportError:
            compiler = None
        if compiler is None:
            from .tcl_edf import export_single_aten
            return export_single_aten(exported,user_inputs,config=config,target_npu=target_npu,
                enable_cache=enable_cache,artifact_root=artifact_root,edf_loader=edf_loader,abi_reader=abi_reader)
    if edf_loader is None:
        try:
            from furiosa.torch.ir import Runnable
            edf_loader = Runnable.from_serialized_edf
        except (ImportError, AttributeError) as exc:
            raise EDFExportError('SDK_API_UNAVAILABLE',
                'EDF export requires Runnable.from_serialized_edf for ABI verification') from exc
    result = compiler(exported.graph_module, plan.runtime_args, target_npu=target_npu,
                      target_ir='edf', config=config, enable_cache=enable_cache)
    graphs = getattr(result, 'graphs', None)
    if not isinstance(graphs, (list, tuple)) or len(graphs) != 1:
        raise EDFExportError('SINGLE_EDF_REQUIRED', 'compiler must return exactly one CompiledGraph; multi-graph assembly is unsupported')
    graph = graphs[0]
    if not callable(getattr(graph, 'is_edf', None)) or graph.is_edf() is not True:
        raise EDFExportError('NON_EDF_GRAPH', 'compiler returned a CPU/non-EDF graph')
    raw = bytes(graph.serialize())
    if not raw:
        raise EDFExportError('EMPTY_EDF', 'compiler returned an empty EDF')
    runnable = edf_loader(raw)
    fusion = getattr(runnable, 'expected_num_fusion', None)
    if fusion is not None and (type(fusion) is not int or fusion < 1):
        raise EDFExportError('ABI_METADATA_UNSUPPORTED', 'public expected_num_fusion must be a positive integer')
    abi = {'inputs': [str(x) for x in runnable.input_dram_shapes],
           'outputs': [str(x) for x in runnable.output_dram_shapes]}
    if len(abi['inputs']) != len(plan.runtime_args) or len(abi['outputs']) != len(plan.contract['outputs']):
        raise EDFExportError('ABI_ARITY_MISMATCH', 'public EDF ABI differs from ordered runtime input/output binding count')
    abi['arity_verified'] = True
    abi['logical_to_physical_metadata'] = 'unknown'
    if abi_reader is not None:
        physical = abi_reader(runnable)
        for direction in ('inputs', 'outputs'):
            expected = [{k: s[k] for k in ('shape', 'dtype', 'stride')} for s in plan.contract[direction]]
            if physical.get(direction) != expected:
                raise EDFExportError('ABI_METADATA_MISMATCH', f'{direction}: explicit ABI reader differs from logical tensor contract')
        abi['logical_to_physical_metadata'] = 'verified_by_explicit_reader'
    versions = {}
    for package in ('torch', 'furiosa-torch', 'furiosa-tcc'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    graph_metadata = getattr(result, 'graph_metadata', None)
    if graph_metadata is not None and not isinstance(graph_metadata, str):
        raise EDFExportError('GRAPH_METADATA_UNSUPPORTED', 'public compiler graph_metadata must be text or None')
    contract = plan.contract | {'edf_sha256': sha256(raw).hexdigest(), 'edf_bytes': len(raw),
        'abi': abi, 'compatibility': versions, 'target_npu': target_npu,
        'compiler_config': recorded_config,
        'compiler_api': 'furiosa.native_common.compiler.compile', 'graph_metadata': graph_metadata,
        'expected_num_fusion': fusion, 'validation': {'external_weight_variation': 'not_tested'},
        'compilation': 'completed', 'runtime_device_loaded': False, 'cache_enabled': enable_cache}
    result = EDFExport(raw, contract)
    retained = result.retain(artifact_root)
    result.contract = contract | retained
    return result
