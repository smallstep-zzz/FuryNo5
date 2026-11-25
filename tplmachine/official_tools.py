"""Optional official-tool observations. Estimates never become hardware labels."""
import csv
import os
import re
import shutil
from collections import Counter
from pathlib import Path
import subprocess

from .io import InputError, digest, file_digest, write_json


def capabilities(executable='furiosa-tcc'):
    path = shutil.which(executable)
    if not path:
        return {'available': False, 'evaluate_tcl': False, 'reason': 'compiler not found'}
    version = subprocess.run([path, '--version'], capture_output=True, text=True, timeout=10)
    help_ = subprocess.run([path, '--help'], capture_output=True, text=True, timeout=10)
    text = help_.stdout + help_.stderr
    return {'available': version.returncode == 0 and help_.returncode == 0,
            'executable': str(Path(path).resolve()), 'executable_sha256': file_digest(path),
            'version': (version.stdout + version.stderr).strip()[:1000],
            'help_sha256': digest(text), 'evaluate_tcl': '--evaluate-tcl' in text,
            'parser_schema': 'positive-cycles-or-unmodeled-zero.v2',
            'tcl_plot': '--tcl-plot' in text, 'observation': 'capability probe; not successful evaluation'}


def parse_cycles(text):
    # Installed compiler returns one integer; do not guess from a warning/log number.
    if not re.fullmatch(r'\s*[1-9][0-9]*\s*', text):
        raise InputError('unknown evaluate-tcl output format')
    value = int(text)
    if value > 2**63 - 1:
        raise InputError('estimated cycle count exceeds bound')
    return value


def evaluate(source, tool, output, *, target='renegade-8pe', timeout=120, compile_threads=None):
    from .research.watchdog import observe, cpu_budget
    source, output = Path(source), Path(output)
    if not tool.get('available') or not tool.get('evaluate_tcl'):
        raise InputError('installed compiler does not expose evaluate-tcl')
    if source.stat().st_size > 1024**2 or not re.fullmatch(r'renegade-[A-Za-z0-9-]+', target):
        raise InputError('bounded TCL source and explicit renegade target required')
    command = [tool['executable'], '--evaluate-tcl', '--target-npu', target, str(source)]
    output.mkdir(parents=True, exist_ok=False)
    threads=cpu_budget()['compile_threads'] if compile_threads is None else compile_threads
    if type(threads) is not int or not 1 <= threads <= 16:
        raise InputError('compile_threads must be1..16')
    env=dict(os.environ,RAYON_NUM_THREADS=str(threads),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    receipt = observe(command, output / 'evaluate.log', timeout=timeout,env=env)
    with (output / 'evaluate.log').open('rb') as stream:
        raw = stream.read(1024**2 + 1)
    result = {'schema': 'tclmachine.tool-observation.v1', 'mode': 'improvement',
              'source_kind': 'compiler_estimate', 'unit': 'cycles',
              'tcl_sha256': file_digest(source), 'tool': tool, 'target': target,
              'status': 'failed', 'hardware_measured': False, 'npu_execution': 'not_requested',
              'selector_label_eligible': False, 'estimated_cycles': None,
              'receipt': receipt, 'raw_output_sha256': file_digest(output / 'evaluate.log')}
    if receipt['returncode'] == 0 and len(raw) <= 1024**2:
        try:
            text = raw.decode()
            if text.strip() == '0':
                result.update(status='unmodeled', reported_cycles=0,
                              message='Official evaluator returned0 cycles; execution cost is not established, not free execution')
            else:
                result['estimated_cycles'] = parse_cycles(text)
                result['status'] = 'estimated'
        except (InputError, UnicodeError) as exc:
            result['message'] = str(exc)
    else:
        result['message'] = raw.decode(errors='replace')[-1500:]
    write_json(output / 'observation.json', result)
    return result


def edf_csv(path):
    """Keep individual profiler observations; same name may describe many EDFs."""
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise InputError('EDF profile exceeds 64MiB import bound')
    names, devices, count, invalid, cycle_sum = Counter(), Counter(), 0, 0, 0
    fields = None
    with path.open(newline='') as stream:
        import itertools
        reader = csv.reader(stream)
        first = next(reader, [])
        if {'device', 'name', 'cycle'} <= set(first):
            fields = first;source_format = 'headered_device_name_cycle'
            rows = reader
        elif (len(first) == 3 and re.fullmatch(r'ClusterId\(npu\d+pe\d+-\d+\)', first[0])
                and first[1] and re.fullmatch(r'[1-9][0-9]*', first[2])):
            fields = ['device','name','cycle'];source_format = 'observed_2026_4_headerless_cluster'
            rows = itertools.chain([first], reader)
        else:
            raise InputError('unrecognized EDF CSV schema; retain raw file and report adapter gap')
        for values in rows:
            row = dict(zip(fields, values))
            try:
                cycles = int(row['cycle'])
                device = row['device']
                valid_device = (bool(re.fullmatch(r'ClusterId\(npu\d+pe\d+-\d+\)', device))
                    if source_format == 'observed_2026_4_headerless_cluster' else int(device) >= 100_000_000)
                if len(values) != len(fields) or cycles <= 0 or not valid_device or not row['name']:
                    raise ValueError('invalid device observation')
            except (ValueError, TypeError, KeyError):
                invalid += 1
                continue
            count += 1
            cycle_sum += cycles
            names[row['name']] += 1
            devices[str(device)] += 1
    return {'schema': 'tclmachine.edf-profile.v1', 'source_kind': 'hardware_profile',
            'unit': 'cycles', 'path': str(path.resolve()), 'sha256': file_digest(path),
            'fields': fields, 'source_format': source_format, 'observations': count, 'invalid_rows': invalid,
            'program_labels': dict(names), 'devices': dict(devices),
            'sum_task_cycles': cycle_sum, 'sum_is_wall_latency': False,
            'exact_edf_identity': 'unknown', 'selector_label_eligible': False,
            'scope': 'raw program observations; mixed startup/requests unless independently isolated'}
