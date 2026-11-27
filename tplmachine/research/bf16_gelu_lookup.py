"""Opt-in BF16 GELU lookup candidate for the tested CPU reference and RNGD SDK."""
from __future__ import annotations

from pathlib import Path

_PATTERNS = 1 << 16
_GATHER_ROW = 32


def _mode(approximate):
    if approximate not in ('none', 'tanh'):
        raise ValueError("approximate must be 'none' or 'tanh'")
    return approximate


def bf16_gelu_oracle(approximate='none'):
    """Original CPU PyTorch outputs, indexed by all 65536 BF16 bit patterns.

    No formula substitution or nonfinite sanitization: signed zeros, infinities
    and NaNs follow the installed CPU PyTorch implementation.
    """
    approximate = _mode(approximate)
    import torch

    patterns = torch.arange(_PATTERNS, dtype=torch.int32, device='cpu').short().view(torch.bfloat16)
    return torch.nn.functional.gelu(patterns, approximate=approximate)


def _encoding(input_encoding):
    if input_encoding not in ('bf16', 'packed_i32'):
        raise ValueError("input_encoding must be 'bf16' or 'packed_i32'")
    return input_encoding


def compile_bf16_gelu_lookup(elements, *, artifact_root, approximate='none', input_encoding='bf16'):
    """Prepare a public TCL gather with a bounded static input size."""
    approximate = _mode(approximate)
    input_encoding = _encoding(input_encoding)
    if type(elements) is not int or not 32 <= elements <= 64 * 4096:
        raise ValueError('lookup expects 32 to 262144 contiguous elements')
    if input_encoding == 'packed_i32' and elements % 2:
        raise ValueError('packed_i32 lookup requires an even BF16 element count')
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

    @tcl.tensor_operation
    def low_index(word):
        return tcl.commit.typecast(tcl.operation.bit_andi(word, 65535), tcl.i32)

    @tcl.tensor_operation
    def high_index(word):
        return tcl.commit.typecast(tcl.operation.shr_logical(word, 16), tcl.i32)

    @tcl.kernel
    def packed_lookup(x: tcl.i32[M], table: tcl.bf16[T, D], N: tcl.Axis, C: tcl.Axis) -> tcl.bf16[N]:
        low_indices: tcl.i32[M] = low_index(x)
        high_indices: tcl.i32[M] = high_index(x)
        low_rows: tcl.bf16[M, D] = tcl.gather(table, low_indices, axis=T)
        high_rows: tcl.bf16[M, D] = tcl.gather(table, high_indices, axis=T)
        low: tcl.bf16[M] = tcl.slice(low_rows, D, 0)
        high: tcl.bf16[M] = tcl.slice(high_rows, D, 0)
        pairs: tcl.bf16[M, C] = tcl.concat([low, high], output_axis_at=(C, 1))
        result: tcl.bf16[N] = tcl.reshape(pairs)
        return result

    sizes = {'N': elements, 'T': _PATTERNS, 'D': _GATHER_ROW}
    kernel = gelu_lookup
    if input_encoding == 'packed_i32':
        kernel = packed_lookup
        sizes.update(M=elements // 2, C=2)
    source = tcl.specialize_kernel(kernel, sizes).dsl
    value = {'shape': [elements], 'stride': [1], 'dtype': 'bfloat16'}
    table = {'shape': [_PATTERNS, _GATHER_ROW], 'stride': [_GATHER_ROW, 1], 'dtype': 'bfloat16'}
    encoded = value if input_encoding == 'bf16' else {'shape': [elements // 2], 'stride': [1], 'dtype': 'int32'}
    inputs = [encoded | {'name': 'x', 'kind': 'user_input', 'user_index': 0},
              table | {'name': 'table', 'kind': 'user_input', 'user_index': 1}]
    return compile_source(source, {'inputs': inputs, 'outputs': [value | {'name': 'result'}],
                          'source_identity': {'kind': 'research-bf16-gelu-lookup', 'approximate': approximate,
                                              'input_encoding': input_encoding},
                          'gelu_lookup': {'approximate': approximate, 'patterns': _PATTERNS,
                                          'elements': elements, 'input_encoding': input_encoding,
                                          'gather_row': _GATHER_ROW, 'oracle': 'cpu-torch-gelu'}},
                          artifact_root=artifact_root).contract


def load_bf16_gelu_lookup(contract, device='furiosa:0'):
    """Load the candidate and upload the invariant table once under the caller's NPU lock."""
    metadata = contract.get('gelu_lookup', {})
    approximate = _mode(metadata.get('approximate', 'none'))
    input_encoding = _encoding(metadata.get('input_encoding', 'bf16'))
    import torch
    import furiosa.torch as sdk

    device = torch.device(device)
    if device.type != 'furiosa' or sdk.config.get_cpu_fallback():
        raise ValueError('lookup requires RNGD with CPU fallback disabled')
    elements = metadata['elements'] if input_encoding == 'packed_i32' else metadata.get('elements', contract['inputs'][0]['shape'][0])
    # SDK 2026.4 gather requires an inner row axis with room for alignment.
    table = bf16_gelu_oracle(approximate).view(-1, 1).expand(-1, _GATHER_ROW).contiguous().to(device)
    raw = Path(contract['edf_path']).read_bytes()
    kernel = sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(raw)).to(device)

    def run(value):
        if (value.device != device or value.dtype != torch.bfloat16
                or value.numel() != elements or not value.is_contiguous()
                or sdk.config.get_cpu_fallback()):
            raise ValueError('expected prepared contiguous device BF16 input with fallback disabled')
        encoded = value.contiguous().view(torch.int32).view(-1) if input_encoding == 'packed_i32' else value.view(-1)
        output, = kernel(encoded, table)
        return output.view(value.shape)

    return run


def npu_validation_argv(artifact_root, *, approximate='none', input_encoding='bf16', python='python'):
    """Bounded research gate; returning argv never constitutes NPU acceptance."""
    return [str(python), '-m', 'tplmachine.research.bf16_gelu_lookup',
            '--validate-npu', '--artifact-root', str(artifact_root),
            '--approximate', _mode(approximate), '--input-encoding', _encoding(input_encoding)]


def _persist_validation_failure(root, reports):
    import json

    (Path(root) / 'validation.json').write_text(json.dumps(reports, indent=2))
    raise RuntimeError('lookup numerical/official trace gate failed; see validation.json')


def _validate_npu(artifact_root, approximate, input_encoding='bf16'):
    import json
    import time
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import npu_lock
    from ..evidence import coverage

    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    oracle = bf16_gelu_oracle(approximate)
    patterns = torch.arange(_PATTERNS, dtype=torch.int32).short().view(torch.bfloat16)
    reports = []
    with npu_lock(), torch.inference_mode():
        for shape in ((_PATTERNS,), (64, 4096)):
            count = 1
            for dim in shape:
                count *= dim
            contract = compile_bf16_gelu_lookup(count, artifact_root=root, approximate=approximate, input_encoding=input_encoding)
            run = load_bf16_gelu_lookup(contract)
            value = patterns.repeat(count // _PATTERNS).reshape(shape).to('furiosa:0')
            expected = oracle.repeat(count // _PATTERNS).reshape(shape)
            stream = sdk.current_stream(torch.device('furiosa:0'))
            stream.synchronize()
            trace = root / f'trace-{count}.json'
            with Profiler(str(trace)):
                actual = run(value)
                stream.synchronize()
            events = json.loads(trace.read_text()).get('traceEvents', [])
            cov = coverage(events, 1)
            cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
            got = actual.cpu()
            # Finite outputs include signed-zero bit identity; NaN payloads are
            # not stable across BF16 -> F32 -> BF16 indexing on the SDK path.
            same = (got.view(torch.int16) == expected.view(torch.int16)) | (got.isnan() & expected.isnan())
            mismatch = ~same
            failed = bool(mismatch.any()) or cpu or cov['unknown_graphs'] or not cov['npu_tasks']
            if failed:
                first = None
                if bool(mismatch.any()):
                    index = int(mismatch.flatten().nonzero()[0, 0])
                    first = dict(index=index, input_bits=index % _PATTERNS,
                                 expected_bits=int(expected.flatten().view(torch.int16)[index]) & 65535,
                                 actual_bits=int(got.flatten().view(torch.int16)[index]) & 65535)
                finite = expected.isfinite()
                report = dict(shape=list(shape), approximate=approximate, input_encoding=input_encoding, coverage=cov,
                              cpu_routes=cpu, trace=str(trace), passed=False,
                              mismatch_count=int(mismatch.sum()), first_mismatch=first,
                              finite_mismatch_count=int((mismatch & finite).sum()),
                              nonfinite_mismatch_count=int((mismatch & ~finite).sum()),
                              signed_zero_mismatch_count=int((mismatch & (expected == 0) & (got == 0)).sum()),
                              nonfinite_policy='NaN classification; infinity bits exact',
                              signed_zero_policy='exact BF16 output bits')
                _persist_validation_failure(root, reports + [report])
            samples = []
            for _ in range(5):
                begin = time.perf_counter_ns()
                run(value)
                stream.synchronize()
                samples.append(time.perf_counter_ns() - begin)
            reports.append(dict(shape=list(shape), approximate=approximate, input_encoding=input_encoding, coverage=cov,
                                cpu_routes=cpu, duration_ns=samples, trace=str(trace)))
    (root / 'validation.json').write_text(json.dumps(reports, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-npu', action='store_true', required=True)
    parser.add_argument('--artifact-root', required=True)
    parser.add_argument('--approximate', choices=('none', 'tanh'), default='none')
    parser.add_argument('--input-encoding', choices=('bf16', 'packed_i32'), default='bf16')
    args = parser.parse_args()
    _validate_npu(args.artifact_root, args.approximate, args.input_encoding)
