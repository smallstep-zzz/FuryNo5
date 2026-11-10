"""CPU-only public TCL compilation and official EDF-loader ABI check. No NPU run."""
import argparse
import json
from pathlib import Path
import time
import traceback

from tplmachine.functional_updates import build_functional_update, compile_functional_update
from tplmachine.tcl_layout import _strides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = [('copy', (2, 8), (2, 8), 'bfloat16', {}),
             ('select_scatter', (2, 5, 8), (2, 8), 'bfloat16', {'dim': 1, 'index': 2}),
             ('slice_scatter', (2, 5, 8), (2, 2, 8), 'float32', {'dim': 1, 'start': 1, 'end': 3}),
             ('select_scatter', (1, 16, 1, 64, 64), (1, 16, 1, 64), 'float32', {'dim': 3, 'index': 0}),
             ('slice_scatter', (1, 16, 1, 64, 64), (1, 16, 1, 1, 64), 'float32', {'dim': 3, 'start': 0, 'end': 1})]
    rows = []
    for i, (operation, dest, src, dtype, attrs) in enumerate(cases):
        root = args.out / f'{i}-{operation}'
        root.mkdir()
        specs = [{'shape': list(s), 'dtype': dtype, 'stride': list(_strides(s))} for s in (dest, src)]
        program = build_functional_update(operation, specs, attrs)
        (root / 'source.tc').write_text(program.dsl)
        row = {'operation': operation, 'specs': specs, 'attributes': attrs,
               'status': 'failed', 'npu_execution': 'not_run', 'numerical_validation': 'not_run'}
        start = time.perf_counter()
        try:
            contract = compile_functional_update(specs, {'operation': operation, 'attributes': attrs},
                                                 artifact_root=root / 'artifacts')
            import furiosa.torch as sdk
            runnable = sdk.ir.Runnable.from_serialized_edf(Path(contract['edf_path']).read_bytes())
            def host_specs(shapes):
                return [{'shape': list(s.host_sizes), 'stride': list(s.host_strides),
                         'dtype': str(s.dtype).removeprefix('torch.')} for s in shapes]
            host_abi = {'inputs': host_specs(runnable.input_dram_shapes),
                        'outputs': host_specs(runnable.output_dram_shapes)}
            expected = {'inputs': specs, 'outputs': [{k: v for k, v in contract['outputs'][0].items() if k in ('shape', 'stride', 'dtype')}]}
            if host_abi != expected:
                raise ValueError(f'external host ABI differs: {host_abi} != {expected}')
            row.update(status='compiled_and_loaded', abi=contract['abi'],
                       external_host_abi=host_abi, external_host_abi_verified=True,
                       edf_path=contract['edf_path'], edf_sha256=contract['edf_sha256'],
                       compatibility=contract['compatibility'])
        except Exception as exc:
            row.update(error=str(exc)[-1800:], error_code=getattr(exc, 'code', None))
            (root / 'failure.txt').write_text(traceback.format_exc())
        row['elapsed_s'] = time.perf_counter()-start
        rows.append(row)
        (args.out / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    return int(any(row['status'] == 'failed' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
