"""Self-contained fxbX packaging for the FuryNo5vISA resident graph runner."""

import base64
import hashlib
import inspect
import json
from math import prod
import os
from pathlib import Path
import platform
import re
import select
import shutil
import struct
import subprocess
import tempfile
import threading
import time

from .io import MAX_BYTES, InputError, file_digest, read_json, write_json
from .visa_package import _decode_bf16_buffer, _linked_image_fingerprint, _verify_linked_images


class _ResidentGraphRunner:
    MAX_LINE_BYTES = 32768

    def __init__(self, runner, weights, report_dir):
        self.stderr = report_dir/'visa-graph.stderr'
        with self.stderr.open('wb') as errors:
            self.worker = subprocess.Popen([str(runner), 'serve', '--weights-dir', str(weights)],
                                           cwd=runner.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=errors, bufsize=0)
        self.pending = b''
        self.lock = threading.Lock()

    def failure(self):
        with self.stderr.open('rb') as errors:
            errors.seek(max(0, self.stderr.stat().st_size - 2000))
            detail = errors.read(2000).decode('utf-8', errors='replace').strip()
        return RuntimeError(f'Resident graph runner ended before replying: {detail}')

    @staticmethod
    def remaining(deadline):
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('Resident graph runner timed out')
        return seconds

    def receive(self, deadline):
        fd = self.worker.stdout.fileno()
        while b'\n' not in self.pending:
            if len(self.pending) > self.MAX_LINE_BYTES:
                raise RuntimeError('Resident graph runner reply exceeds the protocol limit')
            if not select.select([fd], [], [], self.remaining(deadline))[0]:
                raise TimeoutError('Resident graph runner timed out')
            block = os.read(fd, min(4096, self.MAX_LINE_BYTES + 1 - len(self.pending)))
            if not block:
                raise self.failure()
            self.pending += block
        line, _, self.pending = self.pending.partition(b'\n')
        result = json.loads(line)
        if not isinstance(result, dict):
            raise RuntimeError('Unexpected resident graph runner reply')
        return result

    def wait_until_ready(self):
        if self.receive(time.monotonic() + 180).get('ready') is not True:
            raise RuntimeError('Unexpected resident graph runner handshake')

    def request(self, inputs, outputs):
        data = memoryview((json.dumps({'input_dir': str(inputs), 'output_dir': str(outputs)})+'\n').encode())
        if len(data) > self.MAX_LINE_BYTES:
            raise ValueError('Resident graph runner request exceeds the protocol limit')
        with self.lock:
            deadline = time.monotonic() + 120
            fd = self.worker.stdin.fileno()
            os.set_blocking(fd, False)
            try:
                while data:
                    if not select.select([], [fd], [], self.remaining(deadline))[1]:
                        raise TimeoutError('Resident graph runner timed out')
                    try:
                        data = data[os.write(fd, data):]
                    except BlockingIOError:
                        continue
            except BrokenPipeError:
                raise self.failure() from None
            reply = self.receive(deadline)
            if 'request_error' in reply:
                raise RuntimeError(f'Resident graph runner rejected request: {reply["request_error"]}')
            return reply

    def close(self):
        self.worker.stdin.close()
        try:
            self.worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait(timeout=5)
        finally:
            self.worker.stdout.close()


class VisaGraphAdapter:
    """Dispatch a sealed graph with one native process and device-resident edges."""

    PLAN = 'visa/graph.json'
    BUILD = 'visa/build.json'
    RUNNER = 'visa/runner'
    REGISTRY = 'visa/registry/registry.json'
    ENTRY = 'furyno5.visa-graph.v1'
    IMAGE_FORMAT = 'furiosa-opt-image-v0.10.0'
    DTYPES = {'bf16': ('bfloat16', 2), 'fp32': ('float32', 4), 'int32': ('int32', 4),
              'int64': ('int64', 8), 'bool': ('bool', 1)}

    @staticmethod
    def tensor_dtype(value):
        return value.get('dtype', 'bf16')

    @staticmethod
    def tensor_file(name, value):
        return f'{name}.{VisaGraphAdapter.tensor_dtype(value)}'

    @staticmethod
    def tensor_nbytes(value):
        dtype = VisaGraphAdapter.tensor_dtype(value)
        shape = value['shape']
        if dtype not in VisaGraphAdapter.DTYPES or not isinstance(shape, list) or any(
                type(size) is not int or size <= 0 for size in shape):
            raise ValueError('Expected a static graph tensor with a supported dtype')
        return prod(shape) * VisaGraphAdapter.DTYPES[dtype][1]

    @staticmethod
    def check_runner(root, groups):
        expected = []
        for group in groups:
            step, entry, image = (group[key] for key in ('step', 'entry', 'image'))
            if (re.fullmatch(r'kernel_[0-9]+', step) is None or image != step + '.bin'
                    or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*', entry) is None):
                raise ValueError('Invalid graph runner registry binding')
            expected.append({'step': step, 'image': image, 'entry': entry,
                             'key': [], 'image_format': VisaGraphAdapter.IMAGE_FORMAT})
        if (not expected or len({row['entry'] for row in expected}) != len(expected)
                or len({row['step'] for row in expected}) != len(expected)):
            raise ValueError('Missing or repeated graph runner registry bindings')
        runner = root/VisaGraphAdapter.RUNNER
        registry = root/VisaGraphAdapter.REGISTRY
        files = [runner, registry, *(registry.parent/row['image'] for row in expected)]
        for path in files:
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f'Missing graph runner artifact: {path.name}')
        if registry.stat().st_size > 1024**2 or json.loads(registry.read_text()) != {
            'schema': 'furyno5.visa-graph-registry.v1', 'entries': expected,
        }:
            raise ValueError('Graph runner registry differs from the sealed dispatch entries')
        images = {str(index).encode('ascii'): _linked_image_fingerprint(registry.parent/row['image'])
                  for index, row in enumerate(sorted(expected, key=lambda row: row['entry']))}
        _verify_linked_images(runner, images)

    @staticmethod
    def preflight(root, *, weights_dir=None):
        root = Path(root)
        if weights_dir is not None:
            raise ValueError('FuryNo5vISA graph packages carry their immutable weights')
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise RuntimeError('FuryNo5vISA graph runner requires Linux x86-64')
        plan = json.loads((root/VisaGraphAdapter.PLAN).read_text())
        VisaGraphAdapter.check_plan(root, plan)
        report = json.loads((root/VisaGraphAdapter.BUILD).read_text())
        VisaGraphAdapter.resident_protocol(report)
        groups = report['generated']['kernels']
        execution = json.loads((root/'execution_plan.json').read_text())
        if execution.get('dispatch_entries', groups) != groups:
            raise ValueError('Graph execution plan differs from the sealed dispatch entries')
        VisaGraphAdapter.check_runner(root, groups)
        return plan

    @staticmethod
    def resident_protocol(report):
        version = report['generated'].get('resident_protocol', 0)
        if type(version) is not int or version not in (0, 1):
            raise ValueError('Unsupported resident graph runner protocol')
        return version

    @staticmethod
    def check_plan(root, plan):
        if plan.get('schema') != VisaGraphAdapter.ENTRY:
            raise ValueError('Unexpected FuryNo5vISA graph plan')
        names = {*plan['inputs'], *plan['outputs'], *plan['values']}
        if any(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) is None for name in names):
            raise ValueError('Invalid graph tensor identifier')
        for name, value in plan['values'].items():
            size = VisaGraphAdapter.tensor_nbytes(value)
            if value['source'] == 'constant':
                path = root/'visa/weights'/VisaGraphAdapter.tensor_file(name, value)
                if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                    raise ValueError(f'Invalid graph constant: {name}')

    def __init__(self, root, report_dir, stack, *, weights_dir=None):
        self.root = Path(root).resolve()
        self.report_dir = Path(report_dir).resolve()
        self.plan = self.preflight(self.root, weights_dir=weights_dir)
        self.kernel_count = len(json.loads((self.root/self.REGISTRY).read_text())['entries'])
        self.runner = self.root/self.RUNNER
        self.runner.chmod(0o700)
        self.resident = None
        if self.resident_protocol(json.loads((self.root/self.BUILD).read_text())) == 1:
            self.resident = _ResidentGraphRunner(self.runner, self.root/'visa/weights', self.report_dir)
            # Session closes the process before releasing the shared RNGD lease.
            stack.callback(self.resident.close)
            self.resident.wait_until_ready()

    @staticmethod
    def sample(shape, seed, dtype='bf16'):
        count = prod(shape)
        if dtype in ('int32', 'int64'):
            # Zero is a valid index for any nonempty table.
            return bytes(VisaGraphAdapter.DTYPES[dtype][1] * count)
        if dtype == 'bool':
            return bytes((1,)) * count
        size = VisaGraphAdapter.DTYPES[dtype][1]
        words = bytearray(size * count)
        if dtype == 'bf16':
            values, format_ = (0xbc80, 0xbc00, 0, 0x3c00, 0x3c80), '<H'
        else:
            values, format_ = (-1/64, -1/128, 0.0, 1/128, 1/64), '<f'
        for index in range(count):
            seed = (1664525 * seed + 1013904223) & 0xffffffff
            struct.pack_into(format_, words, size * index, values[(seed >> 16) % len(values)])
        return bytes(words)

    @staticmethod
    def decode_input(name, encoded, value):
        dtype = VisaGraphAdapter.tensor_dtype(value)
        size = VisaGraphAdapter.tensor_nbytes(value)
        if dtype == 'bf16':
            return _decode_bf16_buffer(encoded, name, size)
        if not isinstance(encoded, str) or len(encoded) != 4 * ((size + 2) // 3):
            raise ValueError(f'{name} must be base64 for exactly {size} {dtype} bytes')
        decoded = base64.b64decode(encoded, validate=True)
        if len(decoded) != size:
            raise ValueError(f'{name} must contain exactly {size} {dtype} bytes')
        if dtype == 'bool' and decoded.translate(None, b'\0\1'):
            raise ValueError(f'{name} must contain only boolean 0 and 1 bytes')
        if dtype == 'fp32' and any(word & 0x7f800000 == 0x7f800000
                                  for (word,) in struct.iter_unpack('<I', decoded)):
            raise ValueError(f'{name} must contain only finite FP32 values')
        return decoded

    def input_buffers(self, payload, *, materialize_samples=True):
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
        if explicit is None and not materialize_samples:
            return None
        buffers = {}
        for index, name in enumerate(self.plan['inputs']):
            value = self.plan['values'][name]
            if explicit is None:
                buffers[name] = self.sample(value['shape'], (seed + index) & 0xffffffff,
                                            self.tensor_dtype(value))
            else:
                buffers[name] = self.decode_input(name, explicit[name], value)
        if explicit is not None:
            self.check_embedding_indices(buffers)
        return buffers

    def check_embedding_indices(self, buffers):
        for step in self.plan['steps']:
            if step.get('op') != 'embedding':
                continue
            table, ids = step['inputs']
            if ids in buffers:
                values = self.plan['values']
                rows = values[table]['shape'][0]
                index_format = '<i' if self.tensor_dtype(values[ids]) == 'int32' else '<q'
                if any(index < 0 or index >= rows for (index,) in struct.iter_unpack(index_format, buffers[ids])):
                    raise ValueError(f'{ids} must contain embedding indices in [0, {rows}) for {table}')

    def validate_predict_inputs(self, payload):
        self.input_buffers(payload, materialize_samples=False)

    def predict(self, payload):
        buffers = self.input_buffers(payload)
        include = payload.get('return_output', False)
        with tempfile.TemporaryDirectory(prefix='furyno5visa-', dir=self.report_dir) as tmp:
            work = Path(tmp)
            inputs, outputs = work/'inputs', work/'outputs'
            inputs.mkdir()
            outputs.mkdir()
            for name, data in buffers.items():
                (inputs/self.tensor_file(name, self.plan['values'][name])).write_bytes(data)
            if self.resident is None:
                native = self.run_once(inputs, outputs)
            else:
                native = self.resident.request(inputs, outputs)
            if (native.get('completed') is not True or native.get('backend') != 'furiosa-opt-rt'
                    or native.get('kernels') != self.kernel_count or native.get('intermediate_host_transfers') != 0):
                raise RuntimeError('Graph runner did not complete a device request')
            values = {}
            for name in self.plan['outputs']:
                value = self.plan['values'][name]
                path = outputs/self.tensor_file(name, value)
                if path.is_symlink() or path.stat().st_size != self.tensor_nbytes(value):
                    raise RuntimeError(f'Invalid output buffer: {name}')
                data = path.read_bytes()
                row = {'shape': value['shape'], 'dtype': self.DTYPES[self.tensor_dtype(value)][0],
                       'sha256': hashlib.sha256(data).hexdigest()}
                if include:
                    row['base64'] = base64.b64encode(data).decode('ascii')
                values[name] = row
        return {'backend': 'furiosa-opt-rt', 'completed': True, 'outputs': values,
                'runtime_steps': self.kernel_count, 'semantic_steps': len(self.plan['steps'])}

    def run_once(self, inputs, outputs):
        for name, value in self.plan['values'].items():
            if value['source'] == 'constant':
                filename = self.tensor_file(name, value)
                (inputs/filename).symlink_to(self.root/'visa/weights'/filename)
        result = subprocess.run([str(self.runner), 'run', '--input-dir', str(inputs),
                                 '--output-dir', str(outputs)], cwd=inputs.parent,
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f'Graph runner exited {result.returncode}: {result.stderr[-2000:]}')
        if len(result.stdout) > 32768:
            raise RuntimeError('Unexpected graph runner output')
        return json.loads(result.stdout)


def _sealed_copy(root, stage, source, relative, expected):
    src = root/source
    destination = Path(relative)
    if (src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(root)
            or destination.is_absolute() or '..' in destination.parts):
        raise InputError(f'Invalid sealed file: {source}')
    dst = stage/destination
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if file_digest(dst) != expected:
        raise InputError(f'Graph artifact changed after preparation: {source}')


def _memory_plan(plan):
    sizes = {name: VisaGraphAdapter.tensor_nbytes(value) for name, value in plan['values'].items()}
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
    VisaGraphAdapter.resident_protocol(report)
    compiled = report['compiled_files']
    sources = report['sources']
    groups = report['generated']['kernels']
    with tempfile.TemporaryDirectory(prefix='furyno5visa-package-') as tmp:
        stage = Path(tmp)
        sealed = {'plan.json': VisaGraphAdapter.PLAN, 'project/target/release/fury-visa-graph': VisaGraphAdapter.RUNNER}
        sealed.update({name: 'visa/'+name for name in sources if name.startswith('weights/')})
        sealed.update({name: 'visa/source/'+Path(name).name for name in sources
                       if re.fullmatch(r'project/src/kernel_[0-9]+\.rs', name)})
        sealed.update({name: 'visa/'+name.removeprefix('compiled/') for name in compiled if name.startswith('compiled/')})
        fingerprints = {**sources, **compiled}
        if not {'plan.json', 'compiled/registry/registry.json',
                'project/target/release/fury-visa-graph'} <= fingerprints.keys():
            raise InputError('Graph runner, plan, and registry must be sealed in the build receipt')
        for source, relative in sealed.items():
            _sealed_copy(root, stage, source, relative, fingerprints[source])
        plan = read_json(stage/VisaGraphAdapter.PLAN)
        VisaGraphAdapter.check_plan(stage, plan)
        VisaGraphAdapter.check_runner(stage, groups)
        write_json(stage/VisaGraphAdapter.BUILD, report)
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
            'import base64, hashlib, json, os, platform, re, select, struct, subprocess, tempfile, threading, time\n'
            'from math import prod\nfrom pathlib import Path\n\n'+inspect.getsource(_decode_bf16_buffer)
            +'\n\n'+inspect.getsource(_linked_image_fingerprint)
            +'\n\n'+inspect.getsource(_verify_linked_images)
            +'\n\n'+inspect.getsource(_ResidentGraphRunner)
            +'\n\n'+inspect.getsource(VisaGraphAdapter))
        tensors = {name: {'shape': value['shape'],
                          'dtype': VisaGraphAdapter.DTYPES[VisaGraphAdapter.tensor_dtype(value)][0],
                          'encoding': 'base64-little-endian'}
                   for name, value in plan['values'].items()}
        write_json(stage/'manifest.json', {
            'model': {'name': 'FuryNo5vISA graph'},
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
        dispatch = [(step, row) for row in groups for step in row.get('logical_steps', [row['step']])]
        by_step = dict(dispatch)
        if len(by_step) != len(dispatch) or set(by_step) != {step['id'] for step in plan['steps']}:
            raise InputError('Graph runner dispatch must cover each logical step exactly once')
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


def _validation_response_limit(plan):
    encoded = 0
    for name in plan['outputs']:
        value = plan['values'][name]
        size = VisaGraphAdapter.tensor_nbytes(value)
        encoded += 4 * ((size + 2) // 3) + len(name) + 64 * len(value['shape']) + 512
    return max(MAX_BYTES, encoded + 4096)


def validate_package(package, *, exported, runtime_python, output):
    import torch
    from fxbex.package import extract
    from torch.utils._pytree import tree_flatten

    package = Path(package).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime_python = Path(runtime_python).absolute()
    dtypes = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'int32': torch.int32,
              'int64': torch.int64, 'bool': torch.bool}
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
            result = read_json(response, max_bytes=_validation_response_limit(plan))
            if (result.get('backend'), result.get('completed'), result.get('runtime_steps')) != (
                    'furiosa-opt-rt', True, kernel_count) or set(result['outputs']) != set(plan['outputs']):
                raise InputError('Packaged graph returned the wrong completion contract')
            inputs = []
            for index, name in enumerate(plan['inputs']):
                value = plan['values'][name]
                dtype = VisaGraphAdapter.tensor_dtype(value)
                data = VisaGraphAdapter.sample(value['shape'], seed + index, dtype)
                inputs.append(torch.frombuffer(bytearray(data), dtype=dtypes[dtype]).reshape(value['shape']))
            with torch.inference_mode():
                expected = tree_flatten(reference(*inputs))[0]
            fixture = {'seed': seed, 'outputs': {}}
            report['fixtures'].append(fixture)
            for name, oracle in zip(plan['outputs'], expected, strict=True):
                row = result['outputs'][name]
                value = plan['values'][name]
                dtype = VisaGraphAdapter.tensor_dtype(value)
                data = base64.b64decode(row['base64'], validate=True)
                if (len(data) != VisaGraphAdapter.tensor_nbytes(value)
                        or hashlib.sha256(data).hexdigest() != row['sha256']
                        or row['shape'] != value['shape'] or row['shape'] != list(oracle.shape)
                        or oracle.dtype != dtypes[dtype] or row['dtype'] != VisaGraphAdapter.DTYPES[dtype][0]):
                    raise InputError(f'Invalid packaged output for {name}')
                actual = torch.frombuffer(bytearray(data), dtype=dtypes[dtype]).reshape(oracle.shape)
                byte_rows = actual.reshape(-1).view(torch.uint8).reshape(-1, actual.element_size())
                oracle_bytes = oracle.contiguous().reshape(-1).view(torch.uint8).reshape_as(byte_rows)
                bitwise = int(torch.count_nonzero(torch.any(byte_rows != oracle_bytes, dim=1)))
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
