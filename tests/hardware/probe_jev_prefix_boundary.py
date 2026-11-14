"""JEV block-0 decay fixture and two resident calls to the exact Full64 scan."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from tests.hardware.probe_prefix_scan_accuracy import compensated_fp32, exact_mask, oracle_cases, serial_fp64
from tests.hardware.probe_prefix_scan_accuracy import SHAPE as BAND

SHAPE = (1, 32, 1, 64)
PROMPT = ('[kind] noul\n[state] Customer wants a refund.\n'
          '[question] Is a refund requested?\n[options]\nfalse\ntrue\n[decision]:')


def spec(shape):
    from tplmachine.tcl_layout import _strides

    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'}


def checkpoint_fixture(snapshot):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    from torch.nn import functional as F

    config = json.loads((snapshot / 'config.json').read_text())
    adapter = json.loads((snapshot / 'adapter/adapter_config.json').read_text())
    if (config['layer_types'][0] != 'linear_attention' or config['linear_num_value_heads'] != 32
            or adapter['modules_to_save'] or adapter['target_parameters']
            or set(adapter['target_modules']) & {'embed_tokens', 'input_layernorm', 'in_proj_a', 'A_log', 'dt_bias'}):
        raise ValueError('Fixture requires the original unadapted JEV block-0 decay weights')
    encoded = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)(
        PROMPT, return_tensors='pt', add_special_tokens=False)
    ids = encoded['input_ids']
    if ids.shape != (1, 34) or not bool(encoded['attention_mask'].all()):
        raise ValueError('Expected the original fully valid 34-token prompt')
    names = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
    prefix = 'model.layers.0.linear_attn.'

    def load(key, *, selected=False):
        with safe_open(str(snapshot / names[key]), framework='pt', device='cpu') as handle:
            if selected:
                table = handle.get_slice(key)
                return torch.stack([table[index] for index in ids[0].tolist()]).bfloat16().unsqueeze(0)
            return handle.get_tensor(key).bfloat16()

    embed = load('model.embed_tokens.weight', selected=True)
    norm = Qwen3_5RMSNorm(config['hidden_size'], eps=config['rms_norm_eps'])
    norm.weight.copy_(load('model.layers.0.input_layernorm.weight'))
    a = F.linear(norm(embed), load(prefix + 'in_proj_a.weight')).float()
    a_log = load(prefix + 'A_log').float()
    decay = -a_log.exp() * F.softplus(a + load(prefix + 'dt_bias'))
    value = F.pad(decay.transpose(1, 2).contiguous(), (0, 30)).reshape(SHAPE)
    return value, a_log, sha256(ids.int().numpy().tobytes()).hexdigest()


def cpu_diagnostics(value):
    from tplmachine.fp64_scan_integer import evaluate_integer_scan

    expected = value.cumsum(dim=3)
    accumulator = torch.zeros(SHAPE[:-1])
    serial32 = torch.empty_like(value)
    for index in range(SHAPE[-1]):
        accumulator = accumulator + value[..., index]
        serial32[..., index] = accumulator
    methods = {'serial_fp32': serial32, 'compensated_fp32': compensated_fp32(value),
               'serial_fp64': serial_fp64(value), 'integer_fp64': evaluate_integer_scan(value)}
    return {name: int((~exact_mask(result, expected)).sum()) for name, result in methods.items()}


def prepare(out, producer_plan):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.concat_rules import build_concat
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import build_layout

    plan = json.loads(producer_plan.read_text())
    original = plan['entries']['forward']
    identity = plan['source_identity']
    band_shape = list(BAND)
    if (identity.get('kind') != 'research-resident-integer-fp64-cumsum'
            or identity.get('shape') != band_shape or identity.get('dim') != 3
            or original['inputs'] != ['x'] or len(original['steps']) != 898
            or original['outputs'][0] != 'y'
            or any(plan['tensors'][name]['shape'] != band_shape or
                   plan['tensors'][name]['dtype'] != 'float32' for name in ('x', 'y'))):
        raise ValueError('Expected the retained Full64 producer plan')
    out.mkdir(parents=True, exist_ok=False)
    original_tensors = plan['tensors']
    plan['tensors'] = {'x': spec(SHAPE) | {'kind': 'user_input'}}
    plan['source_metadata'] = {'architecture': 'JEVBlock0PrefixFixture'}
    plan['source_identity'] = identity | {'shape': list(SHAPE), 'head_bands': 2,
                                         'retained_plan_sha256': sha256(producer_plan.read_bytes()).hexdigest()}
    steps = []

    def glue(name, source, inputs, result, shape):
        output_spec = spec(shape)
        contract = compile_source(source, {
            'inputs': [plan['tensors'][value] | {'name': f'p{i}', 'kind': 'user_input', 'user_index': i}
                       for i, value in enumerate(inputs)],
            'outputs': [output_spec | {'name': 'y'}],
            'source_identity': {'kind': 'research-prefix-head-band-layout', 'name': name},
        }, artifact_root=out / 'artifacts').contract
        if any(contract[key] != plan[key] for key in ('compatibility', 'compiler_identity')):
            raise ValueError('Head layout and retained scan compiler identities differ')
        plan['kernels'][name] = {key: contract[key] for key in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
        plan['tensors'][result] = output_spec | {'kind': 'intermediate'}
        steps.append({'kernel': name, 'inputs': inputs, 'outputs': [result]})

    for start in (0, 16):
        band = f'h{start}_'
        sliced = build_layout(SHAPE, 'float32', [{'op': 'slice', 'dim': 1, 'start': start, 'end': start + 16}])
        glue(f'slice_{start}', sliced.dsl, ['x'], band + 'x', BAND)
        for name, tensor in original_tensors.items():
            if name != 'x':
                plan['tensors'][band + name] = tensor
        for step in original['steps']:
            steps.append(step | {k: [band + value for value in step[k]] for k in ('inputs', 'outputs')})
    joined = build_concat([spec(BAND), spec(BAND)], {'dim': 1})
    glue('join_heads', joined.dsl, ['h0_y', 'h16_y'], 'y', SHAPE)
    plan['entries'] = {'forward': {'inputs': ['x'], 'outputs': ['y'], 'state_updates': {}, 'steps': steps}}
    export_execution_plan(plan, out / 'model.fxb')
    (out / 'model.plan.json').write_text(json.dumps(plan, indent=2) + '\n')


def run(out, value):
    import os
    from fxbx import GraphFXB
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.verified_worker import trace_evidence

    os.environ['FXBX_TRACE_STEPS'] = '1'
    plan = json.loads((out / 'model.plan.json').read_text())
    adversarial = dict(oracle_cases())
    stress = torch.cat((adversarial['cancellation'], adversarial['overflow_recover']), dim=1)
    rows = []
    with GraphFXB(out / 'model.fxb') as runtime:
        for name, inp in (('block0', value), ('block0_reordered_heads', value.flip(1)), ('adversarial', stress)):
            expected = inp.cumsum(dim=3)
            trace = out / f'{name}.trace.json'
            start = perf_counter()
            with Profiler(str(trace)):
                actual, = runtime.predict((inp,))
            seconds = perf_counter() - start
            if actual.shape != expected.shape or actual.dtype != torch.float32:
                raise ValueError('JEV prefix output ABI differs')
            events = json.loads(trace.read_text())['traceEvents']
            evidence = trace_evidence(events, 'forward', plan['entries']['forward'])
            rows.append({'case': name, 'bit_mismatches': int((~exact_mask(actual, expected)).sum()),
                         'npu_steps': len(evidence['npu_steps']), 'cpu_routes': evidence['cpu_routes'],
                         'seconds': seconds})
        passed = not get_cpu_fallback() and all(not row['bit_mismatches'] for row in rows)
    report = {'passed': passed, 'cases': rows}
    (out / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return int(not passed)


@torch.no_grad()
def main():
    from tplmachine.exp_family import validate_exp_family

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('cpu', 'prepare', 'run'), default='cpu')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--fixture', type=Path, help='CPU phase writes a new fixture; run phase reads it')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--full64-plan', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == 'prepare':
        if not (args.out and args.full64_plan):
            parser.error('prepare requires --full64-plan and --out')
        prepare(args.out, args.full64_plan)
        return 0
    if args.phase == 'run':
        if not args.out or (args.snapshot is None) == (args.fixture is None):
            parser.error('run requires --out and exactly one of --snapshot or --fixture')
        if args.fixture is None:
            value, _, _ = checkpoint_fixture(args.snapshot)
        else:
            value = torch.load(args.fixture, weights_only=True, map_location='cpu')['value']
            if value.dtype != torch.float32 or tuple(value.shape) != SHAPE or not value.is_contiguous():
                raise ValueError('Invalid transferred JEV prefix tensor contract')
        return run(args.out, value)
    if args.snapshot is None:
        parser.error('cpu requires --snapshot')
    value, a_log, ids_digest = checkpoint_fixture(args.snapshot)
    expected = value.cumsum(dim=3)
    pair = (expected.unsqueeze(4) - expected.unsqueeze(3)).masked_fill(
        torch.ones(64, 64, dtype=torch.bool).triu(1), -float('inf'))
    exp_inputs = {'A_log': a_log, 'pairwise_decay': pair, 'cumulative_decay': expected}
    report = {'revision': args.snapshot.name, 'ids_sha256': ids_digest, 'scan': spec(SHAPE) | {'dim': 3},
              'decay_min': float(value.min()), 'decay_max': float(value.max()),
              'prefix_bit_mismatches': cpu_diagnostics(value), 'exp': {}}
    for name, x in exp_inputs.items():
        metadata = spec(x.shape) | {'stride': list(x.stride())}
        try:
            validate_exp_family([metadata], {'operation': 'exp'})
            status = 'metadata_admitted'
        except ValueError as error:
            status = str(error)
        y = x.exp()
        report['exp'][name] = metadata | {'status': status,
            'positive_subnormals': int(((y > 0) & (y < torch.finfo(torch.float32).tiny)).sum())}
    print(json.dumps(report), flush=True)
    if args.fixture:
        with args.fixture.open('xb') as stream:
            torch.save({'value': value, 'revision': args.snapshot.name, 'ids_sha256': ids_digest}, stream)
    return int(any(report['prefix_bit_mismatches'][name] for name in ('serial_fp64', 'integer_fp64')))


if __name__ == '__main__':
    raise SystemExit(main())
