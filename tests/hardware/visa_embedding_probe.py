"""Validate a generated RNGD gather on the first real embedding in a trusted export."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from tplmachine.io import InputError, file_digest, read_json, write_json
from tplmachine.visa_row_gather import RowGather, generate


def prepare(capture, fixtures, output, cases):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    export = torch.export.load(capture)
    embedding = next(node for node in export.graph.nodes if node.target == torch.ops.aten.embedding.default)
    table_node, index_node = embedding.args[:2]
    signature = {spec.arg.name: spec for spec in export.graph_signature.input_specs}
    binding = signature[table_node.name]
    tensor = export.state_dict.get(binding.target)
    if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.is_contiguous()
            or tensor.dtype not in (torch.bfloat16, torch.float32)):
        raise InputError('The captured embedding table requires dense BF16 or FP32 storage')
    inputs = [spec.arg.name for spec in export.graph_signature.input_specs if spec.kind.name == 'USER_INPUT']
    port = inputs.index(index_node.name)
    samples = load_file(str(fixtures), device='cpu')
    if len(cases) != 2 or len(set(cases)) != 2:
        raise InputError('Two distinct frozen fixture case names are required')
    first = samples[f'{cases[0]}_x{port}']
    if list(first.shape) != list(index_node.meta['val'].shape) or first.dtype not in (torch.int32, torch.int64):
        raise InputError('Fixture index ABI differs from the captured embedding')
    spec = RowGather(*tensor.shape, first.numel(), 'bf16' if tensor.dtype == torch.bfloat16 else 'fp32')
    output.mkdir(parents=True, exist_ok=False)
    report = generate(spec, output/'project')
    table_path = output/'table.bin'
    with table_path.open('xb') as stream:
        tensor.detach().view(torch.uint8).numpy().tofile(stream)
    receipts = []
    for slot, name in enumerate(cases):
        indices = samples[f'{name}_x{port}']
        if indices.shape != first.shape or indices.dtype != first.dtype:
            raise InputError('Inconsistent captured index fixture ABI')
        indices = indices.to(torch.int64).contiguous()
        if torch.any(indices < 0) or torch.any(indices >= spec.rows):
            raise InputError('Fixture contains an out-of-range embedding token')
        ids, expected = output/f'ids-{slot}.bin', output/f'expected-{slot}.bin'
        indices.numpy().astype('<i8', copy=False).tofile(ids)
        with torch.inference_mode():
            value = torch.nn.functional.embedding(indices, tensor)
        value.view(torch.uint8).numpy().tofile(expected)
        receipts.append({'sample': slot, 'case': name, 'input_sha256': file_digest(ids), 'expected_sha256': file_digest(expected),
                         'shape': list(value.shape), 'elements': value.numel()})
    report.update(capture_sha256=file_digest(capture), fixture_sha256=file_digest(fixtures),
                  table_sha256=file_digest(table_path), tensor=binding.target, original_node=embedding.name,
                  captured_index_shape=list(first.shape), fixtures=receipts)
    write_json(output/'probe.json', report)


def compile_probe(root, cargo, *, memory_limit):
    from tplmachine.compile_job import run_compiler
    from tplmachine.visa_v2 import OPT_VERSION

    project = root/'project'
    probe = read_json(root/'probe.json')
    if any(file_digest(project/path) != probe[key] for path, key in (
            ('src/lib.rs', 'device_source_sha256'), ('src/gather.rs', 'host_source_sha256'))):
        raise InputError('Generated embedding source changed before compile')
    version = subprocess.check_output([cargo, 'furiosa-opt', '--version'], cwd=project, text=True, timeout=15).strip()
    if OPT_VERSION not in version.split():
        raise InputError(f'Expected Furiosa Opt {OPT_VERSION}, observed {version}')
    env = dict(os.environ, CARGO_TARGET_DIR=str(project/'target'), FURIOSA_OPT_OUT_DIR=str(root/'official-linked'))
    with (root/'link.log').open('xb') as log:
        code = run_compiler([cargo, 'furiosa-opt', 'build', '--release', '--bin', 'fury-visa-gather'],
                            log=log, env=env, timeout=None, memory_limit=0, split_seconds=0,
                            cgroup_memory_limit=memory_limit, cwd=project)
    report = {'status': 'failed' if code else 'linked_not_executed', 'returncode': code, 'toolchain': version,
              'device_source_sha256': probe['device_source_sha256'], 'host_source_sha256': probe['host_source_sha256']}
    if not code:
        report['runner_sha256'] = file_digest(project/'target/release/fury-visa-gather')
    write_json(root/'compile.json', report)
    return code


def run_probe(root):
    from fxbex.settings import npu_lock
    from tplmachine.research.npu_lease import external_owners

    runner = root/'project/target/release/fury-visa-gather'
    table = root/'table.bin'
    report = read_json(root/'probe.json')
    compiled = read_json(root/'compile.json')
    if file_digest(table) != report['table_sha256'] or file_digest(runner) != compiled['runner_sha256']:
        raise InputError('Embedding probe artifacts changed')
    if any(compiled.get(key) != report[key] for key in ('device_source_sha256', 'host_source_sha256')):
        raise InputError('Linked embedding runner has different source provenance')
    for fixture in report['fixtures']:
        i = fixture['sample']
        for prefix, key in [('ids', 'input_sha256'), ('expected', 'expected_sha256')]:
            if file_digest(root/f'{prefix}-{i}.bin') != fixture[key]:
                raise InputError('Embedding fixture changed')
    profile = root/'profile.jsonl'
    env = dict(os.environ, FURIOSA_OPT_PROFILE='info')
    with npu_lock() as fd:
        if owners := external_owners():
            raise RuntimeError(f'NPU is in use: {owners}')
        env['FXBEX_NPU_LOCK_FD'] = str(fd)
        result = subprocess.run([str(runner), str(table), str(root), str(root/'npu-outputs'), str(profile)],
                                env=env, pass_fds=(fd,), capture_output=True, text=True, timeout=180)
    (root/'run.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    native = json.loads(result.stdout)
    entry = 'fury_visa_gather::lookup'
    spans = [event.get('span', {}) for line in profile.read_text().splitlines()
             if (event := json.loads(line)).get('target') == 'span::npu']
    exact = [span for span in spans if span.get('ph') == 'Complete' and span.get('kernel') == entry
             and span.get('end_bound') == 'exact' and type(span.get('dur')) is int and span['dur'] > 0]
    cluster_pairs = [sorted(span['tid'] for span in exact[i:i+2] if span.get('tid') in (0, 1))
                     for i in range(0, len(exact), 2)]
    if (native.get('backend'), native.get('completed'), native.get('fixtures'), native.get('entry')) != (
            'furiosa-opt-rt', True, 2, entry) or cluster_pairs != [[0, 1], [0, 1]] or len(exact) != 4:
        raise InputError('Missing official two-fixture, two-cluster lookup execution proof')
    width = 2 if report['dtype'] == 'bf16' else 4
    for row in report['fixtures']:
        i = row['sample']
        expected = (root/f'expected-{i}.bin').read_bytes()
        output = root/'npu-outputs'/f'rows-{i}.bin'
        actual = output.read_bytes()
        if len(actual) != len(expected):
            raise InputError('Unexpected NPU embedding output size')
        row.update(output_sha256=file_digest(output),
                   bitwise_mismatches=sum(actual[j:j+width] != expected[j:j+width]
                                          for j in range(0, len(expected), width)))
    report.update(status='passed' if all(row['bitwise_mismatches'] == 0 for row in report['fixtures']) else 'failed',
                  scope='isolated original ATen embedding only', backend='furiosa-opt-rt',
                  cpu_fallback_count=0, official_spans=exact, profile_sha256=file_digest(profile),
                  runner_sha256=compiled['runner_sha256'])
    write_json(root/'result.json', report)
    return int(report['status'] != 'passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    gen = sub.add_parser('prepare')
    gen.add_argument('capture', type=Path)
    gen.add_argument('fixtures', type=Path)
    gen.add_argument('output', type=Path)
    gen.add_argument('--cases', nargs=2, default=('0', '1'))
    build = sub.add_parser('compile')
    build.add_argument('root', type=Path)
    build.add_argument('--cargo', default='cargo')
    build.add_argument('--memory-limit-bytes', default=77_000_000_000, type=int)
    run = sub.add_parser('run')
    run.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.capture, args.fixtures, args.output.resolve(), args.cases)
        return 0
    if args.action == 'compile':
        return compile_probe(args.root.resolve(strict=True), args.cargo, memory_limit=args.memory_limit_bytes)
    return run_probe(args.root.resolve(strict=True))


if __name__ == '__main__':
    raise SystemExit(main())
