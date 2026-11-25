"""Compile the dense BF16 V-slice/head-transpose of FLUX.2 as one row gather."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

LAYOUT_KERNEL = '7a8eaaa121270ad1982f404c'
TOKENS, HEADS, WIDTH = 1152, 24, 128


def main():
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import build_layout

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tokens, heads, width = TOKENS, HEADS, WIDTH
    channels = 3 * heads * width
    x = {'shape': [1, tokens, channels], 'stride': [tokens * channels, channels, 1], 'dtype': 'bfloat16'}
    y = {'shape': [1, heads, tokens, width],
         'stride': [heads * tokens * width, tokens * width, width, 1], 'dtype': 'bfloat16'}
    contract = {'inputs': [dict(x, name='x', kind='user_input', user_index=0)],
                'outputs': [dict(y, name='y')], 'tcl_rule': 'bf16_qkv_value_head_row_gather_v1',
                'source_identity': {'kind': 'bf16-qkv-value-head-row-gather',
                                    'tokens': tokens, 'heads': heads, 'width': width}}
    program = build_layout(x['shape'], x['dtype'], [
        {'op': 'slice', 'dim': 2, 'start': 2 * heads * width, 'end': channels, 'step': 1},
        {'op': 'contiguous'},
        {'op': 'view', 'shape': [1, tokens, heads, width]},
        {'op': 'permute', 'dims': [0, 2, 1, 3]},
        {'op': 'contiguous'},
    ])
    assert tuple(y['shape']) == program.output_shape and tuple(y['stride']) == program.output_stride
    source = program.dsl
    (args.output / 'layout.tc').write_text(source)
    start = perf_counter()
    artifact = compile_source(source, contract, artifact_root=args.output.parent / 'tcl-cache')
    result = artifact.contract | {'compile_seconds': perf_counter() - start}
    (args.output / 'contract.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('edf_path','edf_sha256','abi','compile_seconds')}), flush=True)


if __name__ == '__main__':
    main()
