"""Validate a nonzero-offset contiguous channel view as a coarse Conv input.

This constructed layout neighbor is not an actual whole CSP/model acceptance run.
"""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep
import traceback


FIXTURE_SHA256 = '0538796427c055ae954c3333651545ae0d431543e99c294908e5065e1021cbcd'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='preflight', scope='constructed channel-view layout neighbor; not whole CSP/model acceptance',
                  fixture_sha256=FIXTURE_SHA256, atol=1e-4, rtol=1e-4,
                  compiler_submissions=0, outer_runtime_calls_per_inference=1)

    def save():
        staged = args.output/'result.json.tmp'
        staged.write_text(json.dumps(report, indent=2)+'\n')
        staged.replace(args.output/'result.json')

    save()
    phase = 'compile'
    try:
        digest = sha256()
        with args.fixture.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
        if digest.hexdigest() != FIXTURE_SHA256:
            raise ValueError('Fixture SHA256 does not match the retained second-Conv fixture')
        import torch
        from safetensors.torch import load_file
        from tplmachine.public_decompositions import inference_decompositions
        from tplmachine.spatial_convolution import _coarse_dense_specs, lower_coarse_spatial_convolutions
        from tplmachine.tcl_conv2d import conv2d_geometry, conv2d_request

        torch.set_num_threads(2)
        values = load_file(str(args.fixture), device='cpu')
        shapes = dict(weight=(32, 16, 3, 3), bias=(32,), bus_input=(1, 16, 320, 320),
                      mirrored_bus_input=(1, 16, 320, 320))
        if any(name not in values or tuple(values[name].shape) != shape
               or values[name].dtype != torch.float32 or not values[name].is_contiguous()
               for name, shape in shapes.items()):
            raise ValueError('Retained fixture shape/dtype/layout differs from this diagnostic')

        def parent(x):
            return torch.cat([x[:, :, ::2, ::2].contiguous(),
                              x[:, :, 1::2, 1::2].contiguous()], dim=1)

        inputs = [parent(values[name]) for name in ('bus_input', 'mirrored_bus_input')]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 8, 3, padding=1)
                with torch.no_grad():
                    self.conv.weight.copy_(values['weight'][:8])
                    self.conv.bias.copy_(values['bias'][:8])

            def forward(self, x):
                return self.conv(x[:, 16:])

        model = Model().eval().requires_grad_(False)
        with torch.no_grad():
            references = [model(x).detach().clone() for x in inputs]

        def metadata(value):
            return dict(shape=list(value.shape), stride=list(value.stride()),
                        storage_offset=value.storage_offset(), contiguous=value.is_contiguous())

        expected_view = dict(shape=[1, 16, 160, 160], stride=[819200, 25600, 160, 1],
                             storage_offset=409600, contiguous=True)
        actual_views = [metadata(x[:, 16:]) for x in inputs]
        if any(view != expected_view for view in actual_views):
            raise ValueError(f'Constructed view differs: {actual_views}')
        decompositions = inference_decompositions()
        graph = torch.export.export(model, (inputs[0],), strict=False).run_decompositions(decompositions)
        (args.output/'captured.py').write_text(graph.graph_module.code)
        conv_nodes = [n for n in graph.graph.nodes if n.op == 'call_function'
                      and n.target in (torch.ops.aten.conv2d.default, torch.ops.aten.convolution.default)]
        if len(conv_nodes) != 1:
            raise ValueError('Expected exactly one captured convolution')
        operands, attrs = conv2d_request(conv_nodes[0])
        captured = [operand.meta['val'] for operand in operands]
        before = [metadata(value) for value in captured]
        if before[0] != expected_view:
            raise ValueError(f'Export lost the intended view metadata: {before[0]}')
        original_specs = [dict(shape=m['shape'], stride=m['stride'], dtype='float32') for m in before]
        try:
            conv2d_geometry(original_specs, attrs)
        except ValueError as error:
            if 'positive static dense tensors' not in str(error):
                raise
            old_rejection = str(error)
        else:
            raise ValueError('Original geometry unexpectedly admitted the noncanonical batch stride')
        canonical_specs = _coarse_dense_specs(captured)
        conv2d_geometry(canonical_specs, attrs)
        if any(operand.meta.get('val') is not value
               for operand, value in zip(operands, captured, strict=True)):
            raise ValueError('Temporary specs replaced captured node metadata')
        after = [metadata(operand.meta['val']) for operand in operands]
        if before != after or canonical_specs[0]['stride'] != [409600, 25600, 160, 1]:
            raise ValueError('Temporary specs changed the captured view or canonicalized incorrectly')
        for old, new in zip(original_specs, canonical_specs, strict=True):
            if old['shape'] != new['shape'] or any(size != 1 and a != b
                    for size, a, b in zip(old['shape'], old['stride'], new['stride'], strict=True)):
                raise ValueError('Canonicalization changed an active stride')
        details = dict(parent=[metadata(x) for x in inputs], cpu_views=actual_views,
                       captured_before=before, captured_after=after,
                       original_specs=original_specs, canonical_specs=canonical_specs,
                       original_geometry_rejection=old_rejection)
        (args.output/'metadata.json').write_text(json.dumps(details, indent=2)+'\n')
        report.update(cpu_oracle='frozen_before_SDK_import', metadata_check='passed')
        save()

        import furiosa.torch as sdk
        from furiosa.torch.profiler import Profiler
        from fxbex.settings import npu_lock, delegate_npu_lock
        from tplmachine.evidence import coverage

        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        report['compiler_options'] = dict(implicit_type_casting=False,
            implicit_type_casting_all_activation=False, fusion=8, mesh='Single', cpu_fallback=False)

        def execute():
            nonlocal phase, graph, model, operands
            lowered = compiled = device_input = actual = expected = None
            resident = []
            device = torch.device('furiosa:0')
            try:
                report['status'] = 'compiling'
                save()
                lowered, changes = lower_coarse_spatial_convolutions(graph, (inputs[0],), decompositions)
                if len(changes) != 1:
                    raise ValueError(f'Expected exactly one coarse rewrite, received {len(changes)}')
                report['rewrites'] = changes
                (args.output/'prepared.py').write_text(lowered.graph_module.code)
                report['compiler_submissions'] += 1
                compiled = sdk.CompileModule.from_exported(lowered, compiler_config=sdk.config.CompilerConfig(
                    implicit_type_casting=False, implicit_type_casting_all_activation=False))
                phase = 'runtime'
                report['status'] = 'runtime_validation'
                save()
                compiled.to(device)
                resident = [x.to(device) for x in inputs]
                checks = []
                for device_input, expected in zip(resident, references, strict=True):
                    actual = compiled(device_input).cpu()
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
                    checks.append(float((actual-expected).abs().max()))
                trace_path = args.output/'trace.json'
                with Profiler(str(trace_path)):
                    sleep(.08)
                    actual = compiled(resident[0]).cpu()
                    sdk.current_stream(device).synchronize()
                    sleep(.03)
                events = json.loads(trace_path.read_text())['traceEvents']
                evidence = coverage(events, 1)
                cpu_count = sum(e.get('name') == 'run_by_cpu' for e in events)
                report.update(trace=evidence, cpu_fallback=cpu_count, max_abs=checks)
                if not evidence['npu_tasks'] or evidence['unknown_graphs'] or cpu_count:
                    raise RuntimeError('Official trace failed NPU coverage/fallback gates')
                torch.testing.assert_close(actual, references[0], atol=1e-4, rtol=1e-4)
                report['status'] = 'passed'
            finally:
                lowered = compiled = device_input = actual = expected = graph = model = None
                resident.clear()
                values.clear()
                inputs.clear()
                references.clear()
                captured.clear()
                operands = None
                conv_nodes.clear()
                if sys.exc_info()[2] is not None:
                    traceback.clear_frames(sys.exc_info()[2])
                gc.collect()
                if phase == 'runtime':
                    sdk.current_stream(device).synchronize()

        with torch.no_grad(), npu_lock() as lease, delegate_npu_lock(lease):
            execute()
        save()
        return 0
    except Exception as error:
        report.update(status=f'{phase}_failed', error_type=type(error).__name__, error=str(error)[-6000:])
        (args.output/'traceback.log').write_text(traceback.format_exc())
        save()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
