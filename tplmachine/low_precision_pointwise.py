"""Opt-in frozen BF16 pointwise normalization; no runtime route selection."""


from functools import lru_cache


def _scalar_candidate(scalar):
    # Signed zeros compare equal in Python; preserve their signs in cache keys.
    key = scalar.hex() if type(scalar) is float else str(scalar)
    return _prove_scalar(type(scalar).__name__, key)


@lru_cache(maxsize=128)
def _prove_scalar(kind, key):
    """Prove wrapped-scalar semantics on every BF16 bit pattern on this Torch."""
    import torch
    scalar = float.fromhex(key) if kind == 'float' else int(key)
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    reference = torch.ops.aten.mul.Tensor(values, scalar)
    reference_nan = torch.isnan(reference)
    candidates = (('full', scalar),
                  ('bf16', torch.tensor(scalar, dtype=torch.bfloat16).float().item()))
    for kind, candidate in candidates:
        actual = torch.ops.aten.mul.Tensor(values.float(), candidate).to(torch.bfloat16)
        if (torch.equal(reference_nan, torch.isnan(actual))
                and torch.equal(reference.view(torch.int16)[~reference_nan],
                                actual.view(torch.int16)[~reference_nan])):
            deviations = int(((reference.view(torch.int16) != actual.view(torch.int16)) & reference_nan).sum())
            return candidate, kind, deviations
    return None


@lru_cache(maxsize=1)
def _silu_proof():
    """Return installed-CPU SiLU equivalence and observed NaN payload changes."""
    import torch
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    reference = torch.ops.aten.silu.default(values)
    actual = torch.ops.aten.silu.default(values.float()).to(torch.bfloat16)
    mask = torch.isnan(reference)
    exact = (torch.equal(mask, torch.isnan(actual))
             and torch.equal(reference.view(torch.int16)[~mask], actual.view(torch.int16)[~mask]))
    deviations = int(((reference.view(torch.int16) != actual.view(torch.int16)) & mask).sum())
    return exact, deviations


@lru_cache(maxsize=2)
def _gelu_proof(approximate):
    """Prove each GELU mode separately in the installed Torch process."""
    import torch
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    reference = torch.ops.aten.gelu.default(values, approximate=approximate)
    actual = torch.ops.aten.gelu.default(values.float(), approximate=approximate).to(torch.bfloat16)
    mask = torch.isnan(reference)
    exact = (torch.equal(mask, torch.isnan(actual))
             and torch.equal(reference.view(torch.int16)[~mask], actual.view(torch.int16)[~mask]))
    deviations = int(((reference.view(torch.int16) != actual.view(torch.int16)) & mask).sum())
    return exact, deviations


def normalize_frozen_bf16_pointwise(source, *, include_scalars=False, include_subtractions=False,
                                    include_unary_activations=False):
    """Return a graph copy sharing state, and a rewrite/skip summary.

    Each accepted operation has explicit FP32 operands and an immediate BF16
    write. ``include_scalars`` additionally admits finite Python mul scalars
    only after exhaustive BF16-domain proof on the installed CPU Torch.
    ``include_subtractions`` admits BF16 tensor sub (alpha=1) and unary neg.
    ``include_unary_activations`` admits SiLU/GELU only after exhaustive CPU proof.
    Tensor metadata (``meta['val']``) is required. Layouts that cannot
    be proven identical are left unchanged. NaN payloads are not guaranteed.
    """
    import copy
    import math
    import operator
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.export.graph_signature import OutputKind
    from torch.fx import Graph, GraphModule, Node
    from torch.fx.passes.shape_prop import _extract_tensor_metadata

    if isinstance(source, torch.export.ExportedProgram):
        if any(s.kind != OutputKind.USER_OUTPUT for s in source.graph_signature.output_specs):
            raise ValueError('Mutable exported graphs are unsupported')
        source = source.module()
    if not isinstance(source, GraphModule):
        raise TypeError('Expected an FX GraphModule or ExportedProgram')
    for value in list(source.parameters()) + list(source.buffers()):
        if value.requires_grad:
            raise ValueError('Frozen state required')
    for node in source.graph.nodes:
        value = node.meta.get('val')
        if ((isinstance(value, torch.Tensor) and value.requires_grad)
                or getattr(node.meta.get('tensor_meta'), 'requires_grad', False)):
            raise ValueError('Grad graphs are unsupported')
        if node.op == 'placeholder' and not isinstance(value, torch.Tensor):
            raise ValueError('Frozen tensor input metadata required')
        if node.op == 'get_attr':
            value = source
            for atom in str(node.target).split('.'):
                value = getattr(value, atom)
            if isinstance(value, torch.Tensor) and value.requires_grad:
                raise ValueError('Frozen constants required')
        elif node.op == 'call_function':
            schema = getattr(node.target, '_schema', None)
            if schema is None and node.target is not operator.getitem:
                raise ValueError('Only pure ATen graphs are supported')
            if (getattr(schema, 'is_mutable', False)
                    or any('nondeterministic' in str(tag) for tag in getattr(node.target, 'tags', ()))):
                raise ValueError('Mutable or stateful graphs are unsupported')
        elif node.op not in ('placeholder', 'output'):
            raise ValueError('Only pure ATen graphs are supported')

    graph, remap = Graph(), {}
    for node in source.graph.nodes:
        remap[node] = graph.node_copy(node, lambda arg: remap[arg])
        remap[node].meta = dict(node.meta)
    graph._codegen = copy.copy(source.graph._codegen)
    result = GraphModule(source, graph)
    for name in ('_in_spec', '_out_spec'):
        if hasattr(source, name):
            setattr(result, name, getattr(source, name))
    summary = {'rewritten': [], 'skipped': [], 'nan_payloads': 'not guaranteed'}
    aten = torch.ops.aten
    targets = (aten.add.Tensor, aten.mul.Tensor)
    if include_subtractions:
        targets += (aten.sub.Tensor, aten.neg.default)
    if include_unary_activations:
        targets += (aten.silu.default, aten.gelu.default)
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in targets:
            continue
        args = node.args
        reason = None
        scalar_proof = None
        scalar_case = (include_scalars and node.target == aten.mul.Tensor and len(args) == 2
                       and sum(isinstance(a, Node) for a in args) == 1
                       and all(isinstance(a, Node) or (type(a) in (int, float) and math.isfinite(a))
                               for a in args) and not node.kwargs)
        arity = 1 if node.target in (aten.neg.default, aten.silu.default, aten.gelu.default) else 2
        allowed_options = {'approximate'} if node.target == aten.gelu.default else {'alpha'}
        if (len(args) != arity or (not scalar_case and not all(isinstance(a, Node) for a in args))
                or set(node.kwargs) - allowed_options
                or node.kwargs.get('alpha', 1) != 1
                or (node.target == aten.gelu.default
                    and node.kwargs.get('approximate', 'none') not in ('none', 'tanh'))
                or (node.target in (aten.mul.Tensor, aten.neg.default, aten.silu.default) and node.kwargs)):
            reason = 'non-tensor operands or unsupported options'
        values = [a.meta.get('val') for a in args if isinstance(a, Node)] if reason is None else []
        expected = node.meta.get('val')
        if reason is None and not all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16
                                      and v.layout == torch.strided for v in values + [expected]):
            reason = 'requires BF16 tensor operand/output metadata'
        activation_proof = None
        if reason is None and node.target == aten.silu.default:
            activation_proof = _silu_proof()
            if not activation_proof[0]:
                reason = 'SiLU exhaustive BF16 CPU equivalence failed'
        if reason is None and node.target == aten.gelu.default:
            activation_proof = _gelu_proof(node.kwargs.get('approximate', 'none'))
            if not activation_proof[0]:
                reason = 'GELU exhaustive BF16 CPU equivalence failed'
        if reason is None and scalar_case:
            scalar = next(a for a in args if not isinstance(a, Node))
            scalar_proof = _scalar_candidate(scalar)
            if scalar_proof is None:
                reason = 'scalar has no exhaustive bit-exact FP32 candidate'
        if reason is None:
            # Probe only metadata: no real input/state execution or weight copies.
            try:
                with FakeTensorMode(allow_non_fake_inputs=True) as mode:
                    inputs = [mode.from_tensor(v) for v in values]
                    promoted = [aten._to_copy.default(v, dtype=torch.float32) for v in inputs]
                    promoted_args = iter(promoted)
                    compute_args = [next(promoted_args) if isinstance(a, Node) else scalar_proof[0]
                                    for a in args]
                    computed = node.target(*compute_args, **node.kwargs)
                    written = aten._to_copy.default(computed, dtype=torch.bfloat16)
                if (tuple(written.shape) != tuple(expected.shape)
                        or tuple(written.stride()) != tuple(expected.stride())
                        or written.storage_offset() != expected.storage_offset()):
                    reason = 'output layout differs'
            except Exception as error:
                reason = 'layout not proven: ' + type(error).__name__
        if reason is not None:
            summary['skipped'].append({'node': node.name, 'reason': reason})
            continue
        with graph.inserting_before(node):
            operands = []
            promoted_values = iter(promoted)
            for old in args:
                if not isinstance(old, Node):
                    operands.append(scalar_proof[0])
                    continue
                value = next(promoted_values)
                cast = graph.call_function(aten._to_copy.default, (old,), {'dtype': torch.float32})
                cast.meta = dict(old.meta, val=value, tensor_meta=_extract_tensor_metadata(value))
                operands.append(cast)
            compute = graph.call_function(node.target, tuple(operands), dict(node.kwargs))
            compute.meta = dict(node.meta, val=computed, tensor_meta=_extract_tensor_metadata(computed))
            write = graph.call_function(aten._to_copy.default, (compute,), {'dtype': torch.bfloat16})
            write.meta = dict(node.meta)
        node.replace_all_uses_with(write)
        entry = {'node': node.name, 'operator': str(node.target)}
        if scalar_proof is not None:
            entry.update(scalar_candidate=scalar_proof[1], scalar_value=scalar_proof[0],
                         exhaustive_bf16_patterns=65536, nan_payload_differences=scalar_proof[2])
        if activation_proof is not None:
            entry.update(exhaustive_bf16_patterns=65536,
                         nan_payload_differences=activation_proof[1])
        summary['rewritten'].append(entry)
        graph.erase_node(node)
    graph.lint()
    result.recompile()
    return result, summary
