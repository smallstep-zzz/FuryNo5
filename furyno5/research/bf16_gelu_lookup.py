"""Opt-in exact BF16 GELU candidate for the tested CPU reference and RNGD SDK."""
from __future__ import annotations

from pathlib import Path

_PATTERNS = 1 << 16
_GATHER_ROW = 32


def compile_bf16_gelu_lookup(elements, *, artifact_root):
    """Prepare a public TCL gather with a bounded static input size."""
    if type(elements) is not int or not 32 <= elements <= _PATTERNS:
        raise ValueError('lookup expects 32 to 65536 contiguous elements')
    import furiosa.tcl as tcl

    from ..tcl_compiler import compile_source

    @tcl.tensor_operation
    def bit_index(x):
        bits = tcl.operation.reinterpret_as_int(tcl.fetch.typecast(x, tcl.f32))
        return tcl.commit.typecast(tcl.operation.shr_logical(bits, 16), tcl.i32)

    @tcl.kernel
    def gelu_lookup(x: tcl.bf16[N], table: tcl.bf16[T, D]) -> tcl.bf16[N]:
        indices: tcl.i32[N] = bit_index(x)
        gathered: tcl.bf16[N, D] = tcl.gather(table, indices, axis=T)
        result: tcl.bf16[N] = tcl.slice(gathered, D, 0)
        return result

    source = tcl.specialize_kernel(gelu_lookup, {'N': elements, 'T': _PATTERNS, 'D': _GATHER_ROW}).dsl
    value = {'shape': [elements], 'stride': [1], 'dtype': 'bfloat16'}
    table = {'shape': [_PATTERNS, _GATHER_ROW], 'stride': [_GATHER_ROW, 1], 'dtype': 'bfloat16'}
    inputs = [value | {'name': 'x', 'kind': 'user_input', 'user_index': 0},
              table | {'name': 'table', 'kind': 'user_input', 'user_index': 1}]
    return compile_source(source, {'inputs': inputs, 'outputs': [value | {'name': 'result'}],
                          'source_identity': {'kind': 'research-bf16-gelu-lookup'}},
                          artifact_root=artifact_root).contract


def load_bf16_gelu_lookup(contract, device='furiosa:0'):
    """Load the candidate and upload the invariant table once under the caller's NPU lock."""
    import torch
    import furiosa.torch as sdk

    device = torch.device(device)
    if device.type != 'furiosa' or sdk.config.get_cpu_fallback():
        raise ValueError('lookup requires RNGD with CPU fallback disabled')
    elements = contract['inputs'][0]['shape'][0]
    patterns = torch.arange(_PATTERNS, dtype=torch.int32, device='cpu').short().view(torch.bfloat16)
    # SDK 2026.4 gather requires an inner row axis with room for alignment.
    table = torch.nn.functional.gelu(patterns).view(-1, 1).expand(-1, _GATHER_ROW).contiguous().to(device)
    raw = Path(contract['edf_path']).read_bytes()
    kernel = sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(raw)).to(device)

    def run(value):
        if (value.device != device or value.dtype != torch.bfloat16
                or value.numel() != elements or not value.is_contiguous()
                or sdk.config.get_cpu_fallback()):
            raise ValueError('expected prepared contiguous device BF16 input with fallback disabled')
        output, = kernel(value.view(-1), table)
        return output.view(value.shape)

    return run
