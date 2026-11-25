"""Link a same-ABI V-head gather into 20 sites of a pinned FLUX.2 denoiser."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_rotate_candidate import BASELINE_SHA
from value_layout import LAYOUT_KERNEL


def main():
    from fxbex.execution_fxb import _archive_plan
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.kernel_replacement import _assert_compatible

    cli = ArgumentParser(description=__doc__)
    for arg in ('baseline', 'replacement', 'output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    assert sha256(args.baseline.read_bytes()).hexdigest() == BASELINE_SHA
    replacement = json.loads(args.replacement.read_text())
    edf = Path(replacement['edf_path'])
    assert sha256(edf.read_bytes()).hexdigest() == replacement['edf_sha256']
    output = args.output.absolute()
    assert not output.exists()
    with ZipFile(args.baseline) as archive, TemporaryDirectory(dir=output.parent) as scratch:
        plan = _archive_plan(archive)
        _assert_compatible(plan, LAYOUT_KERNEL, replacement)
        checkpoint = plan['source_metadata']['checkpoint']['package_tensors']
        derived = archive.read(checkpoint['member'])
        assert sha256(derived).hexdigest() == checkpoint['sha256']
        counts = Counter(s['kernel'] for e in plan['entries'].values() for s in e['steps'])
        assert counts[LAYOUT_KERNEL] == 20
        root = Path(scratch)
        for i,(name, k) in enumerate(plan['kernels'].items()):
            member = k.pop('member')
            if name == LAYOUT_KERNEL:
                k.update(edf_path=str(edf), edf_sha256=replacement['edf_sha256'], abi=replacement['abi'])
            else:
                raw = archive.read(member)
                assert sha256(raw).hexdigest() == k['edf_sha256']
                target = root / f'{i:04d}.edf'
                target.write_bytes(raw)
                k['edf_path'] = str(target)
        export_execution_plan(plan, output, extra_members={checkpoint['member']: derived})
    print(json.dumps({'replaced_calls': counts[LAYOUT_KERNEL],
                      'sha256': sha256(output.read_bytes()).hexdigest()}), flush=True)


if __name__ == '__main__':
    main()
