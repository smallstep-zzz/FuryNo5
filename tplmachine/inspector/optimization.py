"""Read bounded, package-hash-bound FHA experiment receipts; never execute code."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .mapping import digest


def file_hash(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            result.update(block)
    return result.hexdigest()


def read_optimization(package, *, receipt=None):
    sidecar = Path(receipt) if receipt is not None else Path(str(package)+'.optimization.json')
    if not sidecar.exists() and not sidecar.is_symlink():
        return None
    try:
        if sidecar.is_symlink() or sidecar.stat().st_size > 32768:
            raise ValueError('Optimization receipt symlink/size rejected')
        def invalid_constant(value):
            raise ValueError('Non-finite JSON value')
        record = json.loads(sidecar.read_bytes(), parse_constant=invalid_constant)
        if record.get('schema') != 'fha.inspector-optimization.v1' or record.get('source') != 'FHA':
            raise ValueError('Unknown optimization receipt schema/source')
        artifact = record['artifact_sha256']
        baseline = record['baseline_sha256']
        if any(not isinstance(v,str) or not re.fullmatch('[a-f0-9]{64}',v) for v in (artifact,baseline)):
            raise ValueError('Invalid artifact SHA-256')
        if file_hash(package) != artifact:
            raise ValueError('Optimization receipt belongs to another package')
        verification, review, summary = record['verification'], record['review'], record['summary']
        if (verification['artifact'] != artifact or verification['baseline_artifact'] != baseline
                or review['candidate']['artifact'] != artifact or review['baseline']['artifact'] != baseline
                or summary['candidate_sha256'] != artifact or summary['baseline_sha256'] != baseline):
            raise ValueError('Optimization evidence artifact bindings differ')
        if (verification['status'] != 'passed' or verification['numerical_pass'] is not True
                or any(type(verification[key]) is not int or verification[key] != 0
                       for key in ('unknown_graphs','cpu_model_ops','compiler_calls'))):
            raise ValueError('FHA numerical/NPU verification did not pass')
        if (type(verification['npu_tasks']) is not int or verification['npu_tasks'] <= 0
                or not re.fullmatch('[a-f0-9]{64}',verification.get('trace_sha256') or '')):
            raise ValueError('FHA official trace evidence is missing')
        expected, confirmed = verification['expected_graphs'], verification['confirmed_graphs']
        if type(expected) is not int or type(confirmed) is not int or not 0 < expected == confirmed:
            raise ValueError('FHA NPU graph coverage is incomplete')
        fixtures = verification['fixtures']
        if not isinstance(fixtures,list) or not fixtures:
            raise ValueError('FHA output comparison is incomplete')
        mode = verification.get('numerical_mode','exact_outputs_and_pixels')
        if mode == 'exact_outputs_and_pixels':
            if any(row.get('output_equal') is not True or row.get('pixels_equal') is not True for row in fixtures):
                raise ValueError('FHA output comparison is incomplete')
        elif mode == 'fixed_reference_gates':
            contract = verification['numerical_contract']
            outputs = contract['outputs']
            if (contract['policy'] != 'unchanged pre-existing baseline gates'
                    or not isinstance(contract['reference'],str) or not contract['reference'].strip()
                    or not re.fullmatch('[a-f0-9]{64}',contract['source_sha256'])
                    or not isinstance(outputs,dict) or not 0 < len(outputs) <= 16):
                raise ValueError('FHA fixed reference contract is incomplete')
            for gate in outputs.values():
                if (not isinstance(gate,dict) or set(gate) not in ({'atol','rtol'},{'relative_l2'})
                        or any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in gate.values())):
                    raise ValueError('Invalid fixed reference tolerance')
            gate_id = digest(contract)
            if (summary.get('numerical_contract') != contract
                    or review.get('profile',{}).get('numerical_contract_sha256') != gate_id
                    or any(row.get('reference_passed') is not True or row.get('gate_sha256') != gate_id
                           or any(not re.fullmatch('[a-f0-9]{64}',row.get(key) or '')
                                  for key in ('input_sha256','reference_sha256','candidate_output_sha256'))
                           for row in fixtures)):
                raise ValueError('FHA fixed reference bindings differ')
        else:
            raise ValueError('Unknown FHA numerical comparison mode')
        if review['decision'] not in ('prefer_candidate','keep_baseline','overlap_remeasure_or_keep_baseline'):
            raise ValueError('Unknown or unverified comparison decision')
        if review['baseline'].get('verified') is not True or review['candidate'].get('verified') is not True:
            raise ValueError('Comparison contains an unverified artifact')
        selected = artifact if review['decision'] == 'prefer_candidate' else baseline
        if review['selected']['artifact'] != selected:
            raise ValueError('Selected artifact contradicts the comparison decision')
        return {'status':'matched','id':digest(record)[:20],'record':record,
                'meaning':'host-owned FHA receipt matched to exact package; independent of current trace-to-region coverage'}
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as error:
        return {'status':'invalid','error':str(error)[:200]}


def write_optimization(package, record):
    """Host-side FHA integration; validate first and atomically retain one receipt."""
    sidecar = Path(str(package)+'.optimization.json')
    raw = json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if len(raw) > 32768:
        raise ValueError('Optimization receipt exceeds 32 KiB')
    with tempfile.NamedTemporaryFile(dir=sidecar.parent, prefix='.optimization-') as staged:
        staged.write(raw);staged.flush()
        result = read_optimization(package,receipt=staged.name)
        if result['status'] != 'matched':
            raise ValueError(result['error'])
        os.link(staged.name,sidecar)
    return {'path':str(sidecar),'id':result['id'],'status':'matched'}
