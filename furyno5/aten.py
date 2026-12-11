"""Finite, metadata-only ATen -> public TCL candidates; no SDK imports or execution.

Inspired by the supplied aten2tcl prototype. Admission is separate from SDK
compilation, dispatcher registration and measured NPU acceptance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import re


class Unsupported(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]


@dataclass(frozen=True)
class AtenCandidate:
    target: str
    rule_id: str
    kind: str
    kernel_name: str
    inputs: tuple[TensorSpec, ...]
    output_shape: tuple[int, ...]
    source: str


# These are candidate rules, not a hardware support/acceptance registry.
RULES = {
    'aten.mm.default': 'bf16_dense_mm_v1',
    'aten.bmm.default': 'bf16_dense_bmm_v1',
    'aten.matmul.default': 'bf16_dense_matmul_v1',
    'aten.linear.default': 'bf16_dense_linear_fused_bias_v1',
}


def tensor_spec(value: Any) -> TensorSpec:
    import torch
    if not isinstance(value, torch.Tensor):
        raise Unsupported('NON_TENSOR_OPERAND', 'expected a tensor operand')
    if value.layout != torch.strided:
        raise Unsupported('LAYOUT_UNSUPPORTED', 'dense strided tensors required')
    shape, strides = tuple(value.shape), tuple(value.stride())
    if not shape or any(type(d) is not int or d < 1 for d in shape):
        raise Unsupported('DYNAMIC_SHAPE', 'positive static dimensions required')
    if len(strides) != len(shape) or any(type(s) is not int for s in strides):
        raise Unsupported('STRIDE_UNKNOWN', 'static rank-matched strides required')
    if value.dtype != torch.bfloat16:
        raise Unsupported('DTYPE_UNSUPPORTED', 'BF16 required; implicit casts are forbidden')
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size != 1 and stride != expected:
            raise Unsupported('NONCONTIGUOUS', 'explicit packing rule required for noncontiguous inputs')
        expected *= size
    return TensorSpec(shape, str(value.dtype), strides)


def _source(kind: str, name: str, bias: bool) -> str:
    # Match the public Tensor/contract(to=...) API used by research/tcl_linear.py.
    batch = kind in ('bmm', 'batch_linear')
    linear = kind in ('linear', 'batch_linear')
    left = '[B, M, K]' if batch else '[M, K]'
    right = '[N, K]' if linear else ('[B, K, N]' if batch else '[K, N]')
    output = '[B, M, N]' if batch else '[M, N]'
    extra = ', bias' if bias else ''
    bias_arg = ', bias: tcl.Tensor[tcl.bf16, [N]]' if bias else ''
    addition = '    accum = tcl.operation.addf(accum, bias)\n' if bias else ''
    return (
        '"""Generated candidate; SDK compilation/NPU correctness not established."""\n'
        'from __future__ import annotations\nimport furiosa.tcl as tcl\n\n'
        '@tcl.tensor_operation\n'
        f'def contraction(lhs, rhs{extra}, to):\n'
        '    accum = tcl.operation.contract(lhs, rhs, to=to)\n'
        f'{addition}'
        '    return tcl.commit.typecast(accum, tcl.bf16)\n\n'
        '@tcl.kernel\n'
        f'def {name}(lhs: tcl.Tensor[tcl.bf16, {left}], '
        f'rhs: tcl.Tensor[tcl.bf16, {right}]{bias_arg}) -> tcl.Tensor[tcl.bf16, {output}]:\n'
        f'    return contraction(lhs, rhs{extra}, {output})\n'
    )


def plan_aten_call(target: Any, args: tuple, kwargs: dict | None = None,
                   *, name: str = 'kernel') -> AtenCandidate:
    """Validate metadata without invoking the operator or moving any tensor."""
    target = str(target)
    if target not in RULES:
        raise Unsupported('NO_TCL_RULE', f'no rule for {target}')
    if kwargs:
        raise Unsupported('KWARGS_UNSUPPORTED', 'normalized positional operands required')
    linear = target == 'aten.linear.default'
    if len(args) not in ((2, 3) if linear else (2,)):
        raise Unsupported('ARITY', 'unexpected operand count')
    operands = args if len(args) == 2 or args[2] is not None else args[:2]
    inputs = tuple(tensor_spec(x) for x in operands)
    if len({str(x.device) for x in operands}) != 1:
        raise Unsupported('DEVICE_MISMATCH', 'operands must be on one device')
    a, b = (s.shape for s in inputs[:2])
    bias = len(inputs) == 3
    if linear and len(a) in (2, 3) and len(b) == 2:
        n, k = b
        if a[-1] != k or (bias and inputs[2].shape != (n,)):
            raise Unsupported('DIM_MISMATCH', 'linear weight/bias dimensions do not match')
        output = (*a[:-1], n)
        kind = 'linear' if len(a) == 2 else 'batch_linear'
    elif target != 'aten.linear.default' and len(a) == len(b) == 2 and target != 'aten.bmm.default':
        m, k = a
        kb, n = b
        if k != kb:
            raise Unsupported('DIM_MISMATCH', 'contraction dimensions do not match')
        output, kind = (m, n), 'mm'
    elif target in ('aten.bmm.default', 'aten.matmul.default') and len(a) == len(b) == 3:
        batch, m, k = a
        other_batch, kb, n = b
        if batch != other_batch or k != kb:
            raise Unsupported('DIM_MISMATCH', 'equal batch/contraction dimensions required; no broadcasting')
        output, kind = (batch, m, n), 'bmm'
    else:
        raise Unsupported('RANK_UNSUPPORTED', 'only 2D/3D dense contractions have candidate rules')
    kernel_name = 'aten_' + re.sub('[^a-zA-Z0-9_]', '_', name)
    return AtenCandidate(target, RULES[target], kind, kernel_name, inputs, output,
                         _source(kind, kernel_name, bias))


def lower_aten_node(node: Any) -> AtenCandidate:
    import torch
    if node.op != 'call_function' or not isinstance(node.target, torch._ops.OpOverload):
        raise Unsupported('NON_ATEN_NODE', 'an ATen OpOverload call_function node is required')
    args = tuple(x.meta.get('val') if isinstance(x, torch.fx.Node) else x for x in node.args)
    candidate = plan_aten_call(node.target, args, node.kwargs, name=node.name)
    output = tensor_spec(node.meta.get('val'))
    if output.shape != candidate.output_shape:
        raise Unsupported('OUTPUT_MISMATCH', 'captured output metadata disagrees with rule')
    return candidate


def plan_exported(exported: Any) -> dict:
    """Read captured metadata only; never import a model file or execute FX code."""
    records = []
    for node in exported.graph.nodes:
        if node.op in ('placeholder', 'output'):
            continue
        record = {'node': node.name, 'target': str(node.target)}
        try:
            candidate = lower_aten_node(node)
        except Unsupported as exc:
            record.update(status='UNSUPPORTED', reason_code=exc.code, reason=str(exc))
        else:
            record.update(status='CANDIDATE_NOT_COMPILED', candidate=asdict(candidate))
        records.append(record)
    inputs = [dict(kind=str(x.kind), target=x.target, argument=str(x.arg))
              for x in exported.graph_signature.input_specs]
    return {'schema': 'tclmachine.aten-plan.v1', 'nodes': records,
            'graph_input_bindings': inputs, 'npu_execution': 'not_run',
            'full_graph_executable': False,
            'candidate_count': sum(r['status'] == 'CANDIDATE_NOT_COMPILED' for r in records)}


analyze_exported = plan_exported


def write_plan(exported: Any, destination: str | Path) -> dict:
    """Create a data-only JSON plan exclusively; never overwrite existing evidence."""
    plan = plan_exported(exported)
    with Path(destination).open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    return plan
