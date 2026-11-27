"""Self-contained fxbX packaging for the FuryNo5vISA resident graph runner."""

import base64
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile

from .io import InputError, file_digest, read_json, write_json


class VisaGraphAdapter:
    """Dispatch a sealed graph with one native process and device-resident edges."""

    PLAN = 'visa/graph.json'
    RUNNER = 'visa/runner'
    REGISTRY = 'visa/registry/registry.json'
    ENTRY = 'furyno5.visa-graph.v1'

    @staticmethod
    def preflight(root, *, weights_dir=None):
        root = Path(root)
        if weights_dir is not None:
            raise ValueError('FuryNo5vISA graph packages carry their immutable weights')
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise RuntimeError('FuryNo5vISA graph runner requires Linux x86-64')
        plan = json.loads((root/VisaGraphAdapter.PLAN).read_text())
        if plan.get('schema') != VisaGraphAdapter.ENTRY:
            raise ValueError('Unexpected FuryNo5vISA graph plan')
        names = {*plan['inputs'], *plan['outputs'], *plan['values']}
        if any(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) is None for name in names):
            raise ValueError('Invalid graph tensor identifier')
        for name, value in plan['values'].items():
            shape = value['shape']
            if len(shape) != 2 or any(type(size) is not int or not 0 < size <= 1024 for size in shape):
                raise ValueError(f'Invalid BF16 graph tensor shape: {name}')
            if value['source'] == 'constant':
                path = root/'visa/weights'/f'{name}.bf16'
                if path.is_symlink() or not path.is_file() or path.stat().st_size != 2 * shape[0] * shape[1]:
                    raise ValueError(f'Invalid graph constant: {name}')
        return plan

    def __init__(self, root, report_dir, stack, *, weights_dir=None):
        self.root = Path(root)
        self.report_dir = Path(report_dir)
        self.plan = self.preflight(root, weights_dir=weights_dir)
        self.kernel_count = len(json.loads((self.root/self.REGISTRY).read_text())['entries'])
        self.runner = self.root/self.RUNNER
        if self.runner.is_symlink() or not self.runner.is_file():
            raise ValueError('Missing graph native runner')
        self.runner.chmod(0o700)

    @staticmethod
    def sample(shape, seed):
        words = bytearray(2 * shape[0] * shape[1])
        values = (0xbc80, 0xbc00, 0, 0x3c00, 0x3c80)
        for index in range(shape[0] * shape[1]):
            seed = (1664525 * seed + 1013904223) & 0xffffffff
            struct.pack_into('<H', words, 2 * index, values[(seed >> 16) % len(values)])
        return bytes(words)

    def predict(self, payload):
        if not isinstance(payload, dict) or set(payload) - {'inputs', 'seed', 'return_output'}:
            raise ValueError('Expected input tensors or a sample seed')
        seed = payload.get('seed', 1)
        explicit = payload.get('inputs')
        include = payload.get('return_output', False)
        if type(seed) is not int or not 0 <= seed < 2**32 or type(include) is not bool:
            raise ValueError('Expected a 32-bit unsigned seed and boolean return_output')
        if 'inputs' in payload and ('seed' in payload or not isinstance(explicit, dict)
                                    or set(explicit) != set(self.plan['inputs'])):
            raise ValueError('Supply every input tensor, or a seed')
        with tempfile.TemporaryDirectory(prefix='furyno5visa-', dir=self.report_dir) as tmp:
            work = Path(tmp)
            inputs, outputs = work/'inputs', work/'outputs'
            inputs.mkdir()
            outputs.mkdir()
            for constant in (self.root/'visa/weights').glob('*.bf16'):
                (inputs/constant.name).symlink_to(constant)
            for index, name in enumerate(self.plan['inputs']):
                shape = self.plan['values'][name]['shape']
                size = 2 * shape[0] * shape[1]
                if explicit is None:
                    data = self.sample(shape, (seed + index) & 0xffffffff)
                else:
                    value = explicit[name]
                    if not isinstance(value, str) or len(value) != 4 * ((size + 2) // 3):
                        raise ValueError(f'{name} must be base64 for {size} BF16 bytes')
                    data = base64.b64decode(value, validate=True)
                if len(data) != size:
                    raise ValueError(f'{name} must contain {size} BF16 bytes')
                (inputs/f'{name}.bf16').write_bytes(data)
            result = subprocess.run([str(self.runner), 'run', '--input-dir', str(inputs),
                                     '--output-dir', str(outputs)], cwd=work,
                                    capture_output=True, text=True, timeout=120)
            if result.returncode:
                raise RuntimeError(f'Graph runner exited {result.returncode}: {result.stderr[-2000:]}')
            if len(result.stdout) > 32768:
                raise RuntimeError('Unexpected graph runner output')
            native = json.loads(result.stdout)
            if (native.get('completed') is not True or native.get('backend') != 'furiosa-opt-rt'
                    or native.get('kernels') != self.kernel_count or native.get('intermediate_host_transfers') != 0):
                raise RuntimeError('Graph runner did not complete a device request')
            values = {}
            for name in self.plan['outputs']:
                path = outputs/f'{name}.bf16'
                shape = self.plan['values'][name]['shape']
                if path.is_symlink() or path.stat().st_size != 2 * shape[0] * shape[1]:
                    raise RuntimeError(f'Invalid output buffer: {name}')
                data = path.read_bytes()
                row = {'shape': shape, 'dtype': 'bfloat16', 'sha256': hashlib.sha256(data).hexdigest()}
                if include:
                    row['base64'] = base64.b64encode(data).decode('ascii')
                values[name] = row
        return {'backend': 'furiosa-opt-rt', 'completed': True, 'outputs': values,
                'runtime_steps': self.kernel_count, 'semantic_steps': len(self.plan['steps'])}


def _sealed_copy(root, stage, source, relative, expected):
    src = root/source
    if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(root):
        raise InputError(f'Invalid sealed file: {source}')
    dst = stage/relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if file_digest(dst) != expected:
        raise InputError(f'Graph artifact changed after preparation: {source}')


def _memory_plan(plan):
    sizes = {name: 2 * value['shape'][0] * value['shape'][1] for name, value in plan['values'].items()}
    # The native runner keeps external buffers resident across graph calls.
    live = {name for name, value in plan['values'].items() if value['source'] != 'kernel'}
    resident = sum(sizes[name] for name in live)
    peak = resident
    for step in plan['steps']:
        live.add(step['output'])
        peak = max(peak, sum(sizes[name] for name in live))
        live.difference_update(name for name in step['release'] if plan['values'][name]['source'] == 'kernel')
    return {'kind': 'static-logical-only', 'resident_external_bytes': resident,
            'peak_graph_value_bytes': peak, 'physical_allocated_bytes': None}


def build_package(build_dir, output, *, tcl_observation=None):
    from .fxb_export.package import build
    from .visa_graph import tcl_baseline

    root = Path(build_dir).resolve(strict=True)
    report = read_json(root/'build.json')
    if report.get('schema') != 'furyno5.visa-graph-build.v1' or report.get('status') != 'linked_not_executed':
        raise InputError('Compile the graph before packaging')
    compiled = report['compiled_files']
    sources = report['sources']
    with tempfile.TemporaryDirectory(prefix='furyno5visa-package-') as tmp:
        stage = Path(tmp)
        sealed = {'plan.json': VisaGraphAdapter.PLAN, 'project/target/release/fury-visa-graph': VisaGraphAdapter.RUNNER}
        sealed.update({name: 'visa/'+name for name in sources if name.startswith('weights/')})
        sealed.update({name: 'visa/source/'+Path(name).name for name in sources
                       if re.fullmatch(r'project/src/kernel_[0-9]+\.rs', name)})
        sealed.update({name: 'visa/'+name.removeprefix('compiled/') for name in compiled if name.startswith('compiled/')})
        fingerprints = {**sources, **compiled}
        for source, relative in sealed.items():
            _sealed_copy(root, stage, source, relative, fingerprints[source])
        plan = read_json(stage/VisaGraphAdapter.PLAN)
        write_json(stage/'visa/build.json', report)
        if tcl_observation is not None:
            observation = read_json(tcl_observation)
            baseline = stage/'visa/baseline.tc'
            baseline.write_text(tcl_baseline(plan).dsl)
            if (observation.get('schema') != 'furyno5.visa-tcl-observation.v1'
                    or observation.get('source', {}).get('sha256') != file_digest(baseline)):
                raise InputError('TCC observation does not match the graph comparison TCL')
            write_json(stage/'visa/tcl-observation.json', observation)
        # Package only the class and its standard-library imports.
        adapter = stage/'python/furyno5_visa_graph'
        adapter.mkdir(parents=True)
        (adapter/'__init__.py').write_text('')
        (adapter/'adapter.py').write_text(
            'import base64, hashlib, json, platform, re, struct, subprocess, tempfile\n'
            'from pathlib import Path\n\n'+inspect.getsource(VisaGraphAdapter))
        tensors = {name: {'shape': value['shape'], 'dtype': 'bfloat16', 'encoding': 'base64-little-endian'}
                   for name, value in plan['values'].items()}
        write_json(stage/'manifest.json', {
            'model': {'name': 'FuryNo5vISA BF16 graph'},
            'compatibility': {'hardware': 'rngd', 'fusion': 8, 'host': 'linux-x86_64', 'packages': {}},
            'runtime': {'adapter': 'experimental_visa_graph', 'bundled_python': {
                'entrypoint': 'furyno5_visa_graph.adapter:VisaGraphAdapter', 'root': 'python',
                'packages': ['furyno5_visa_graph']}},
            'io_contract': {'schema_version': 1, 'method': 'predict',
                            'inputs': {'seed': {'type': 'integer'}, 'inputs': {'type': 'object',
                                       'properties': {k: tensors[k] for k in plan['inputs']}},
                                       'return_output': {'type': 'boolean'}},
                            'outputs': {'outputs': {'type': 'object',
                                        'properties': {k: tensors[k] for k in plan['outputs']}}},
                            'example_input': {'seed': 1}},
        })
        groups = report['generated']['kernels']
        by_step = {logical: row for row in groups for logical in row.get('logical_steps', [row['step']])}
        steps = [{**step, 'artifact': 'visa/registry/'+by_step[step['id']]['image'],
                  'runtime_entry': by_step[step['id']]['entry'], 'device': 'npu'} for step in plan['steps']]
        write_json(stage/'execution_plan.json', {'format': 'furyno5-visa-graph-v1',
                                                  'backend': 'furiosa-opt-rt', 'steps': steps,
                                                  'dispatch_entries': groups})
        weights = [{'path': 'visa/'+name, 'sha256': fingerprints[name]}
                   for name in sealed if name.startswith('weights/')]
        write_json(stage/'weights_index.json', {'weights': weights})
        write_json(stage/'memory_plan.json', _memory_plan(plan))
        write_json(stage/'runtime_config.json', {'backend': 'furiosa-opt-rt', 'cpu_fallback': False,
                                                 'plan': VisaGraphAdapter.PLAN, 'runner': VisaGraphAdapter.RUNNER})
        package = build(stage, output, standalone=True)
    return {'status': 'packaged', 'path': str(package), 'sha256': file_digest(package)}


def validate_package(package, *, exported, runtime_python, output):
    import torch
    from fxbex.package import extract
    from torch.utils._pytree import tree_flatten

    package = Path(package).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime_python = Path(runtime_python).absolute()
    report = {'schema': 'furyno5.visa-graph-validation.v1', 'status': 'running',
              'package_sha256': file_digest(package), 'fixtures': []}
    try:
        with extract(package) as root:
            plan = read_json(root/VisaGraphAdapter.PLAN)
            kernel_count = len(read_json(root/VisaGraphAdapter.REGISTRY)['entries'])
            if file_digest(exported) != read_json(root/'visa/build.json')['export_sha256']:
                raise InputError('CPU oracle requires the exact exported program used for the build')
        reference = torch.export.load(exported).module()
        for seed in (1, 2):
            work = output/f'seed-{seed}'
            work.mkdir()
            request, response = work/'input.json', work/'output.json'
            write_json(request, {'seed': seed, 'return_output': True})
            command = [str(runtime_python), '-I', '-m', 'fxbx', 'predict', str(package), '--input', str(request),
                       '--output', str(response), '--report-dir', str(work/'consumer')]
            with (work/'consumer.log').open('wb') as log:
                subprocess.run(command, cwd=work, env=dict(os.environ, FXBEX_WORKER_PYTHON=str(runtime_python)),
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            result = read_json(response)
            if (result.get('backend'), result.get('completed'), result.get('runtime_steps')) != (
                    'furiosa-opt-rt', True, kernel_count) or set(result['outputs']) != set(plan['outputs']):
                raise InputError('Packaged graph returned the wrong completion contract')
            inputs = []
            for index, name in enumerate(plan['inputs']):
                shape = plan['values'][name]['shape']
                data = VisaGraphAdapter.sample(shape, seed + index)
                inputs.append(torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape))
            with torch.inference_mode():
                expected = tree_flatten(reference(*inputs))[0]
            fixture = {'seed': seed, 'outputs': {}}
            report['fixtures'].append(fixture)
            for name, oracle in zip(plan['outputs'], expected, strict=True):
                row = result['outputs'][name]
                data = base64.b64decode(row['base64'], validate=True)
                if hashlib.sha256(data).hexdigest() != row['sha256'] or row['shape'] != list(oracle.shape):
                    raise InputError(f'Invalid packaged output for {name}')
                actual = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(oracle.shape)
                bitwise = int(torch.count_nonzero(actual.view(torch.int16) != oracle.contiguous().view(torch.int16)))
                mismatch = int(torch.count_nonzero(actual != oracle))
                fixture['outputs'][name] = {'elements': actual.numel(), 'numeric_mismatches': mismatch,
                                             'bitwise_mismatches': bitwise, 'sha256': row['sha256']}
                if mismatch:
                    raise InputError(f'{name} differs from the original CPU graph in {mismatch} elements')
        if file_digest(package) != report['package_sha256']:
            raise InputError('Package changed during independent validation')
        report['status'] = 'passed'
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        report.update(status='failed', error=str(error))
    write_json(output/'result.json', report)
    return report
