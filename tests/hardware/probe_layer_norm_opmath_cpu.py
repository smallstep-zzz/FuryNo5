"""Record CPU counterexamples to native LayerNorm FP32 operand promotion.

Exit zero means evidence was recorded, not that the candidate was accepted.
No SDK, NPU, model weights, or production normalization pass is involved.
"""
import argparse
import json
from pathlib import Path

import torch


def main(output):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    cases = []
    try:
        for shape in ((4, 8), (64, 1024)):
            for eps in (1e-6, 1e-5):
                for affine in (False, True):
                    generator = torch.Generator().manual_seed(0)
                    x = torch.randn(shape, generator=generator).bfloat16()
                    weight = torch.randn(shape[-1], generator=generator).bfloat16() if affine else None
                    bias = torch.randn(shape[-1], generator=generator).bfloat16() if affine else None
                    for name, values in (('random', x), ('near_constant', x * 0.0078125 + 1),
                                         ('large', x * 1e18)):
                        expected = torch.ops.aten.layer_norm.default(
                            values, [shape[-1]], weight, bias, eps, True)
                        actual = torch.ops.aten.layer_norm.default(
                            values.float(), [shape[-1]],
                            weight.float() if weight is not None else None,
                            bias.float() if bias is not None else None, eps, True).bfloat16()
                        mismatch = ((expected.view(torch.int16) != actual.view(torch.int16))
                                    & ~torch.isnan(expected))
                        count = int(mismatch.sum())
                        first = None
                        if count:
                            coordinate = mismatch.nonzero()[0].tolist()
                            index = tuple(coordinate)
                            first = {'coordinate': coordinate, 'reference': expected[index].item(),
                                     'candidate': actual[index].item(),
                                     'reference_bits_int16': expected.view(torch.int16)[index].item(),
                                     'candidate_bits_int16': actual.view(torch.int16)[index].item()}
                        cases.append({'shape': list(shape), 'eps': eps, 'affine': affine,
                                      'input_case': name, 'non_nan_bit_mismatches': count,
                                      'nan_positions_equal': torch.equal(torch.isnan(expected), torch.isnan(actual)),
                                      'layout_equal': (expected.shape == actual.shape
                                                       and expected.stride() == actual.stride()
                                                       and expected.storage_offset() == actual.storage_offset()),
                                      'first_difference': first})
    finally:
        torch.set_num_threads(previous_threads)
    failed = sum(c['non_nan_bit_mismatches'] != 0 or not c['nan_positions_equal']
                 or not c['layout_equal'] for c in cases)
    report = {'schema': 'furyno5.layernorm-opmath-cpu-diagnostic.v1',
              'hypothesis': 'FP32 input and affine operands for the same aten.layer_norm.default, then immediate BF16 write',
              'torch_version': str(torch.__version__), 'cpu_threads': 2, 'seed': 0,
              'dtype': 'bfloat16', 'cudnn_enable': True,
              'input_generation': {'random': 'randn(shape).bfloat16()',
                                   'near_constant': 'random * 0.0078125 + 1',
                                   'large': 'random * 1e18',
                                   'affine': 'weight and bias: subsequent randn(normalized_shape).bfloat16() draws'},
              'cases_checked': len(cases), 'cases_failed': failed,
              'candidate_status': 'rejected' if failed else 'cpu_cases_only_passed',
              'compile_abi': 'not_run', 'npu': 'not_run',
              'exit_zero_means': 'evidence recorded; does not certify candidate acceptance',
              'cases': cases}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output), 'cases_checked': len(cases),
                      'cases_failed': failed, 'candidate_status': report['candidate_status']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
