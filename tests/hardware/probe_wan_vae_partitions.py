"""Capture real Wan VAE decoder frontiers and optionally compile isolated stages."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

import torch


class CachedDecoderStage(torch.nn.Module):
    def __init__(self, stage, cache, *, first, up):
        super().__init__()
        self.stage = stage
        self.layout = tuple(None if item is None else item if isinstance(item, str) else 'tensor'
                            for item in cache)
        self.first = first
        self.up = up

    def forward(self, x, *saved):
        values = iter(saved)
        cache = [next(values) if item == 'tensor' else item for item in self.layout]
        cursor = [0]
        options = {'feat_cache': cache, 'feat_idx': cursor}
        if self.up:
            options['first_chunk'] = self.first
        output = self.stage(x, **options)
        return (output, *(value for value in cache if isinstance(value, torch.Tensor)))


class PrefixZeros(torch.nn.Module):
    def forward(self, x):
        zeros = x.new_zeros((1, 48, 2, 8, 8))
        return torch.cat((zeros, x), dim=2)


class PaddedConv(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        return torch.nn.functional.conv3d(x, self.conv.weight, self.conv.bias, padding=(0, 1, 1))


def capture_frontiers(model, latent, names):
    calls = {name: [] for name in names}
    hooks = []
    for name in names:
        module = model.decoder.get_submodule(name)
        if name == 'conv_in':
            def conv_hook(stage, inputs, output):
                calls['conv_in'].append((stage, inputs, (output,)))
            hooks.append(module.register_forward_hook(conv_hook))
            continue

        def hook(stage, inputs, kwargs, output, *, name=name):
            # The pre-hook retains the original cache slots for this chunk.
            x, previous, first, begin = calls[name][-1]
            end = kwargs['feat_idx'][0]
            cache = kwargs['feat_cache'][begin:end]
            wrapper = CachedDecoderStage(stage, previous[:end-begin], first=first, up=name.startswith('up_blocks.'))
            saved = tuple(v for v in previous[:end-begin] if isinstance(v, torch.Tensor))
            expected = (output, *(v for v in cache if isinstance(v, torch.Tensor)))
            calls[name][-1] = (wrapper, (x, *saved), expected)

        def before(stage, inputs, kwargs, *, name=name):
            begin = kwargs['feat_idx'][0]
            calls[name].append((inputs[0], tuple(kwargs['feat_cache'][begin:]),
                                kwargs.get('first_chunk', False), begin))

        hooks.append(module.register_forward_pre_hook(before, with_kwargs=True))
        hooks.append(module.register_forward_hook(hook, with_kwargs=True))
    try:
        model.decode(latent, return_dict=False)
    finally:
        for handle in hooks:
            handle.remove()
    if any(len(stages) != latent.shape[2] for stages in calls.values()):
        raise ValueError('Expected one decoder-stage invocation per latent chunk')
    return calls


def specs(values):
    return [{'shape': list(v.shape), 'dtype': str(v.dtype), 'stride': list(v.stride())}
            for v in values if isinstance(v, torch.Tensor)]


def compile_one(module, values, expected, name, out, sdk, decomposition):
    from torch._decomp import get_decompositions
    from tplmachine.export import normalize_metadata_assertions

    start = perf_counter()
    table = torch.export.default_decompositions() if decomposition == 'full' else {}
    if decomposition != 'native':
        table.update(get_decompositions([torch.ops.aten.linalg_vector_norm.default]))
    exported = torch.export.export(module, values, strict=False)
    if table:
        exported = exported.run_decompositions(table)
    normalize_metadata_assertions(exported)
    graph = str(exported.graph)
    (out / f'{name}.graph.txt').write_text(graph + '\n')
    actual = exported.module()(*values)
    if isinstance(actual, torch.Tensor):
        actual = (actual,)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    row = {'operators': dict(Counter(str(n.target) for n in exported.graph.nodes if n.op == 'call_function')),
           'capture_seconds': perf_counter() - start, 'cpu_exact': True}
    if sdk is None:
        return row
    print(json.dumps({'compiling': name, **row}), flush=True)
    start = perf_counter()
    try:
        options = sdk.config.CompilerConfig(tactic_hint=sdk.config.TacticHintConfig.ForVisionModel)
        compiled = sdk.compiler.compile(exported, options, task_name=f'wan_vae_{name}')
        if compiled.expected_num_fusion != 8:
            raise ValueError(f'Unexpected fusion {compiled.expected_num_fusion}')
        (out / f'{name}.runnable').write_bytes(bytes(compiled.serialize()))
        row['compile'] = 'passed'
    except Exception as error:
        (out / f'{name}.failure.txt').write_text(str(error) + '\n')
        row['compile'] = 'failed'
        row['first_failure'] = str(error).split('Caused by:')[-1].strip()[:1300]
    row['compile_seconds'] = perf_counter() - start
    return row


def replay_first_conv(sdk, out, compiled_root, first, conv):
    from furiosa.torch.export import ExportedProgramWeight
    from furiosa.torch.profiler import Profiler, RecordFunction
    from fxbex.settings import npu_lock
    from tplmachine.constant_padding import compile_padding

    first = first.contiguous()
    projection, pad = PaddedConv(conv), PrefixZeros()
    example = pad(first)
    exported = torch.export.export(projection, (example,), strict=False).run_decompositions()
    arguments = ExportedProgramWeight(exported).flatten_inputs((example,), {}, preserve_zero_tensors=True)
    positions = [i for i, spec in enumerate(exported.graph_signature.input_specs) if spec.kind.name == 'USER_INPUT']
    if len(positions) != 1:
        raise ValueError('expected one spatial convolution input')
    position = positions[0]
    spec = specs((first,))[0] | {'dtype': 'bfloat16'}
    contract = compile_padding([spec], {'padding': [0, 0, 0, 0, 2, 0], 'value': 0.},
                               artifact_root=out/'artifacts')
    prefix = sdk.ir.Runnable.from_serialized_edf(Path(contract['edf_path']).read_bytes())
    spatial = sdk.ir.Runnable.deserialize((compiled_root/'conv_in_spatial_conv-chunk0.runnable').read_bytes())
    if prefix.expected_num_fusion != 8 or spatial.expected_num_fusion != 8:
        raise ValueError('Wan convolution stages require fusion 8')
    device = torch.device('furiosa:0')
    rows = []
    with npu_lock(), torch.inference_mode():
        prefix, spatial = (sdk.Runnable(program).to(device) for program in (prefix, spatial))
        resident = [value.to(device) if i != position else None for i, value in enumerate(arguments)]
        for i, value in enumerate((first, first.flip(-1).contiguous(), -first)):
            expected_prefix = pad(value)
            expected = projection(expected_prefix)
            staged = value.to(device)
            for attempt in range(4):
                trace = out/f'{i}-{attempt}.trace.json'
                with Profiler(str(trace)):
                    with RecordFunction('wan_vae::tcl_prefix', propagate=True):
                        padded, = prefix(staged)
                    resident[position] = padded
                    with RecordFunction('wan_vae::spatial', propagate=True):
                        actual, = spatial(*resident)
                    sdk.current_stream(device).synchronize()
                names = [e.get('name', '') for e in json.loads(trace.read_text())['traceEvents']]
                tasks = {tag: sum(f'::Task::wan_vae::{tag}' in name for name in names)
                         for tag in ('tcl_prefix', 'spatial')}
                cpu_routes = sum('run_by_cpu' in name for name in names)
                if all(tasks.values()) or cpu_routes:
                    break
            actual = actual.cpu()
            rows.append({'tasks': tasks, 'cpu_routes': cpu_routes, 'trace': trace.name,
                         'prefix_exact': torch.equal(padded.cpu(), expected_prefix),
                         'max_abs': float((actual.float() - expected.float()).abs().max()),
                         'outside': int((~torch.isclose(actual, expected, atol=.02, rtol=.02)).sum())})
    passed = not sdk.config.get_cpu_fallback() and all(
        row['prefix_exact'] and not row['outside'] and not row['cpu_routes'] and all(row['tasks'].values())
        for row in rows)
    report = {'passed': passed, 'cases': rows}
    (out/'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return int(not passed)


@torch.no_grad()
def main():
    from diffusers import AutoencoderKLWan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('conv_in', 'mid_block', 'up_blocks.0', 'up_blocks.1',
                                          'up_blocks.2', 'up_blocks.3'), action='append')
    parser.add_argument('--chunk', type=int, choices=(0, 1), action='append')
    parser.add_argument('--decomposition', choices=('native', 'norm', 'full'), default='norm')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--split-first-conv', action='store_true')
    parser.add_argument('--replay-first-conv', type=Path, metavar='COMPILED_DIR')
    args = parser.parse_args()
    if args.replay_first_conv:
        if args.compile or args.stage or args.chunk or args.split_first_conv:
            parser.error('--replay-first-conv uses the already compiled first convolution')
        os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    names = ['conv_in'] if args.replay_first_conv else args.stage or ['conv_in', 'mid_block', 'up_blocks.0']
    chunks = [0] if args.replay_first_conv else args.chunk or [0, 1]
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    model = AutoencoderKLWan.from_pretrained(args.snapshot / 'vae', local_files_only=True,
                                            torch_dtype=torch.bfloat16).eval().requires_grad_(False)
    if model.config.z_dim != 48 or model.use_tiling or model.use_slicing:
        raise ValueError('Expected the un-tiled Wan 2.2 TI2V-5B decoder')
    latent = torch.randn((1, 48, 2, 8, 8), dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(29))
    calls = capture_frontiers(model, latent, names)
    if args.replay_first_conv:
        import furiosa.torch as sdk
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        sdk.config.set_cpu_fallback(False)
        conv, (first, _), _ = calls['conv_in'][0]
        return replay_first_conv(sdk, args.out, args.replay_first_conv, first, conv)
    if args.split_first_conv:
        if names != ['conv_in'] or chunks != [0] or args.decomposition != 'full':
            parser.error('--split-first-conv requires --stage conv_in --chunk 0 --decomposition full')
        conv, (first, _), expected = calls.pop('conv_in')[0]
        if (tuple(first.shape) != (1, 48, 1, 8, 8)
                or conv.stride != (1, 1, 1) or conv.dilation != (1, 1, 1)
                or conv.groups != 1 or conv.kernel_size != (3, 3, 3)):
            raise ValueError('Unexpected first-chunk causal projection geometry')
        pad = PrefixZeros()
        padded = pad(first)
        calls['conv_in_time_prefix'] = [(pad, (first,), (padded,))]
        calls['conv_in_spatial_conv'] = [(PaddedConv(conv), (padded,), expected)]
    sdk = None
    if args.compile:
        import furiosa.torch as sdk
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        sdk.config.set_cpu_fallback(False)
    report = {'revision': args.snapshot.name, 'latent': specs((latent,))[0], 'stages': {},
              'decomposition': args.decomposition,
              'activation_source': 'checkpoint decoder on deterministic synthetic latent',
              'npu_execution': 'untested'}
    for name, stages in calls.items():
        for chunk in chunks:
            label = f'{name}-chunk{chunk}'
            module, values, expected = stages[chunk]
            row = {'inputs': specs(values), 'outputs': specs(expected)}
            try:
                row.update(compile_one(module, values, expected, label, args.out, sdk, args.decomposition))
            except Exception as error:
                row.update(cpu_exact=False, first_failure=str(error)[-1300:])
                (args.out / f'{label}.failure.txt').write_text(str(error) + '\n')
            report['stages'][label] = row
            (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({label: row}), flush=True)
    return int(any(not row['cpu_exact'] or row.get('compile') == 'failed'
                   for row in report['stages'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
