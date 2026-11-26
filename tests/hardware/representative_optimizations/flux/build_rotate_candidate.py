"""Replace proven constant-rotation sites in one pinned FLUX.2 denoiser FXBX."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from bench_rotate import matrix, ROTATION_KERNEL

BASELINE_SHA = 'b351b58aec7a93c17e15ab66cb62b6837c8c59f5bd3bbc2819a38633e18a0148'
CAST_KERNEL = "876b5f2e61f8401a00ab18e9"
BASE_BUFFER = 'b_rotation'


def sha(data):
    return sha256(data).hexdigest()


def main():
    import torch
    from fxbex.execution_fxb import _archive_plan
    from safetensors.torch import load, save
    from tplmachine.fxb_export.execution_fxb import export_execution_plan

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('baseline', type=Path)
    cli.add_argument('replacement', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    assert sha(args.baseline.read_bytes()) == BASELINE_SHA
    candidate = json.loads(args.replacement.read_text())
    candidate_path = Path(candidate['edf_path'])
    assert sha(candidate_path.read_bytes()) == candidate['edf_sha256']
    output = args.output.absolute()
    assert not output.exists()
    with ZipFile(args.baseline) as archive, TemporaryDirectory(dir=output.parent) as files:
        root = Path(files)
        plan = _archive_plan(archive)
        assert plan['compiler_identity'] == candidate['compiler_identity']
        assert plan['compatibility'] == candidate['compatibility']
        assert plan['device_config'] == {'fusion': 8, 'mesh': 'single'}
        assert set(plan['entries']) == {'forward'}
        entry = plan['entries']['forward']
        assert not entry['state_updates']
        recipe = plan['kernels']
        # Prove that the removed operand is a fixed signed permutation.
        buffer = plan['tensors'][BASE_BUFFER]
        checkpoint = plan['source_metadata']['checkpoint']
        package = checkpoint['package_tensors']
        raw = archive.read(package['member'])
        assert sha(raw) == package['sha256']
        tensors = load(raw)
        assert buffer['kind'] == 'buffer' and buffer['package_tensor'] and buffer['target'] == 'rotation'
        assert torch.equal(tensors['rotation'], matrix(128).float())
        steps = entry['steps']
        uses = Counter(k for step in steps for k in step['inputs'])
        uses.update(entry['outputs'])
        matched = 0
        result = []
        new_id = candidate['edf_sha256'][:24]
        removed_tensors = {BASE_BUFFER}
        fragment = (CAST_KERNEL, ROTATION_KERNEL)
        i = 0
        while i < len(steps):
            subchain = steps[i:i + len(fragment)]
            if tuple(s['kernel'] for s in subchain) != fragment:
                result.append(steps[i])
                i += 1
                continue
            cast, rotate = subchain
            assert cast['inputs'] == [BASE_BUFFER] and cast['outputs'] == [rotate['inputs'][1]]
            scope = rotate.get('scope')
            assert scope and all(s.get('scope') == scope for s in subchain)
            outputs = subchain[-1]['outputs']
            removed = {k for s in subchain[:-1] for k in s['outputs']}
            own_uses = Counter(k for step in subchain for k in step['inputs'])
            assert all(uses[k] == own_uses[k] for k in removed)
            inputs = rotate['inputs'][:1]
            input_specs = recipe[ROTATION_KERNEL]['abi']['inputs'][:1]
            assert all(k not in removed for k in inputs)
            assert candidate['abi']['inputs'] == input_specs
            assert candidate['abi']['outputs'] == recipe[subchain[-1]['kernel']]['abi']['outputs']
            result.append({'kernel': new_id, 'inputs': inputs, 'outputs': outputs, 'scope': scope})
            matched += 1
            i += len(subchain)
            removed_tensors.update(removed)
        assert matched == 50
        assert not any(k in removed_tensors for step in result for k in step['inputs'] + step['outputs'])
        for k in removed_tensors:
            del plan['tensors'][k]
        entry['steps'] = result
        all_used = {s['kernel'] for s in result}
        for name in list(recipe):
            if name not in all_used:
                del recipe[name]
                continue
            kernel = recipe[name]
            edf = archive.read(kernel.pop('member'))
            assert sha(edf) == kernel['edf_sha256']
            target = root / f'{name}.edf'
            target.write_bytes(edf)
            kernel['edf_path'] = str(target)
        recipe[new_id] = {k: candidate[k] for k in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
        recipe[new_id]['execution_kind'] = 'npu_compute'
        del tensors['rotation']
        payload = save(tensors)
        package['targets'] = sorted(tensors)
        package['sha256'] = sha(payload)
        export_execution_plan(plan, output, extra_members={package['member']: payload})
    print(json.dumps({'baseline_steps': len(steps), 'candidate_steps': len(result),
                      'matched': matched, 'sha256': sha(output.read_bytes())}), flush=True)


if __name__ == '__main__':
    main()
