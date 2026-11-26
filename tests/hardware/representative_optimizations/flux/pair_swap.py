"""Compile a static BF16 signed permutation on adjacent channels."""
import argparse
import json
from pathlib import Path
from time import perf_counter


def source(rows, width):
    if rows < 1 or width < 2 or width % 2:
        raise ValueError("A positive row count and even head width are required")
    return f"""def swap_pairs<R={rows}, D={width}, H={width//2}, P=2, U=1>(
    x: [R, D]/bf16, H: Axis, P: Axis, U: Axis
) -> [R, D]/bf16:
    assert R == {rows}
    assert D == {width}
    assert H == {width//2}
    assert P == 2
    assert U == 1
    paired: [R, H, P]/bf16 = reshape(x)
    even: [R, H, U]/bf16 = slice(paired, P, 0)
    odd: [R, H, U]/bf16 = slice(paired, P, 1)
    neg: [R, H, U]/bf16 = tk.Elementwise(
        %0 = read(odd)
        %1 = ve.exec(f0.0 - %0)
        write.to([R, H, U]/bf16)
    )
    ordered: [R, H, P]/bf16 = concat([neg, even])
    y: [R, D]/bf16 = reshape(ordered)
    return y
"""


def main():
    from tplmachine.tcl_compiler import compile_source

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--rows', type=int, default=27648)
    cli.add_argument('--width', type=int, default=128)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # Leave the same ordinary row-major result contract as the old rotate GEMM.
    layout = {'shape': [args.rows, args.width], 'stride': [args.width, 1], 'dtype': 'bfloat16'}
    contract = {'inputs': [dict(layout, name='x', kind='user_input', user_index=0)],
                'outputs': [dict(layout, name='y')], 'tcl_rule': 'bf16_interleaved_signed_pair_swap_v1',
                'source_identity': {'kind': 'bf16-interleaved-signed-pair-swap',
                                    'rows': args.rows, 'width': args.width}}
    tcl = source(args.rows, args.width)
    (args.output / 'swap.tc').write_text(tcl)
    start = perf_counter()
    artifact = compile_source(tcl, contract, artifact_root=args.output.parent / 'tcl-cache')
    result = artifact.contract | {'compile_seconds': perf_counter() - start}
    (args.output / 'contract.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('edf_path','edf_sha256','abi','compile_seconds')}), flush=True)


if __name__ == '__main__':
    main()
