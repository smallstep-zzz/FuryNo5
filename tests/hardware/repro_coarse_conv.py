"""Replay one captured convolution without loading YOLO or an ONNX converter."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, sleep
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    parser.add_argument('--spatial-lowering', action='store_true')
    parser.add_argument('--coarse-tcl', action='store_true')
    args = parser.parse_args()
    if args.coarse_tcl and (args.spatial_lowering or args.dtype != 'float32'):
        parser.error('--coarse-tcl requires the original FP32 contract and no spatial lowering')
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from safetensors.torch import load_file
    from fxbex.settings import npu_lock, delegate_npu_lock
    from tplmachine.evidence import coverage
    torch.set_num_threads(2)
    sdk.config.set_cpu_fallback(False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    spec = json.loads(args.contract.read_text())['conv_contract']
    assert sha256(args.fixture.read_bytes()).hexdigest() == spec['fixture_sha256']
    values = load_file(str(args.fixture))
    dtype = getattr(torch, args.dtype)
    weight = values['weight']
    conv = torch.nn.Conv2d(weight.shape[1]*spec['groups'], weight.shape[0], weight.shape[2:],
        stride=spec['stride'], padding=spec['padding'], groups=spec['groups'], bias='bias' in values)
    conv.load_state_dict({k: values[k] for k in ('weight', 'bias') if k in values})
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = conv
        def forward(self, x):
            y = self.conv(x)
            return y * torch.sigmoid(y) if spec['activation'] else y
    model = Model().eval().requires_grad_(False).to(dtype)
    inputs = [values[k].to(dtype) for k in ('bus_input', 'mirrored_bus_input')]
    args.output.mkdir(exist_ok=False)
    report = {'status': 'compiling', 'dtype': args.dtype, 'contract': spec,
              'scope': 'one actual convolution only; BF16 is a separate precision control, not original-model acceptance'}
    def save():
        (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    start = perf_counter()
    with torch.no_grad():
        # Freeze the CPU oracle before the SDK can prepare/move shared weights.
        reference = [model(x).detach().clone() for x in inputs]
        try:
            if args.coarse_tcl:
                from tplmachine.tcl_conv2d import conv2d_geometry, build_conv2d
                specs = [{'shape': list(t.shape), 'stride': list(t.stride()), 'dtype': 'float32'}
                         for t in [inputs[0], conv.weight, *([conv.bias] if conv.bias is not None else [])]]
                dims, _ = conv2d_geometry(specs, {k: spec[k] for k in ('stride', 'padding', 'groups')}
                                         | {'dilation': [1, 1]})
                source = build_conv2d(dims, bias=conv.bias is not None, dtype='float32', coarse=True)
                (args.output/'coarse.tcl').write_text(source)
                class Coarse(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.kernel = sdk.TclModule(source)
                        self.weight, self.bias = conv.weight, conv.bias
                    def forward(self, x):
                        operands = (x, self.weight) if self.bias is None else (x, self.weight, self.bias)
                        y = self.kernel(*operands)[0]
                        return y * torch.sigmoid(y) if spec['activation'] else y
                model = Coarse().eval().requires_grad_(False)
            graph = torch.export.export(model, (inputs[0],), strict=False)
            if args.spatial_lowering:
                from tplmachine.public_decompositions import inference_decompositions
                from tplmachine.spatial_convolution import lower_spatial_convolutions
                decompositions = inference_decompositions()
                graph = graph.run_decompositions(decompositions)
                graph, report['spatial_rewrites'] = lower_spatial_convolutions(graph, (inputs[0],), decompositions)
                for x, expected in zip(inputs, reference, strict=True):
                    torch.testing.assert_close(graph.module()(x), expected, atol=1e-4, rtol=1e-4)
                report['prepared_cpu_reference'] = 'passed'
                (args.output/'prepared.py').write_text(graph.graph_module.code)
            module = sdk.CompileModule.from_exported(graph, compiler_config=sdk.config.CompilerConfig(
                implicit_type_casting=False, implicit_type_casting_all_activation=False))
        except Exception as error:
            report.update(status='compile_failed', seconds=perf_counter()-start,
                          error_type=type(error).__name__, error=str(error)[-6000:])
            (args.output/'traceback.log').write_text(traceback.format_exc())
            save()
            return 1
        report['compile_seconds'] = perf_counter()-start
        tolerance = .02 if dtype == torch.bfloat16 else 1e-4
        checks = []
        with npu_lock() as lease, delegate_npu_lock(lease):
            module.to('furiosa:0')
            for x, expected in zip(inputs, reference, strict=True):
                actual = module(x.to('furiosa:0')).cpu()
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                checks.append(float((actual.float()-expected.float()).abs().max()))
            trace = args.output/'trace.json'
            with Profiler(str(trace)):
                sleep(.08)
                module(inputs[0].to('furiosa:0')).cpu()
                sdk.current_stream(torch.device('furiosa:0')).synchronize()
                sleep(.03)
            events = json.loads(trace.read_text())['traceEvents']
            cov = coverage(events, 1)
            cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
            assert cov['npu_tasks'] and not cov['unknown_graphs'] and cpu == 0
            module = None
            sdk.current_stream(torch.device('furiosa:0')).synchronize()
        report.update(status='passed', max_abs=checks, atol=tolerance, rtol=tolerance,
                      trace=cov, cpu_fallback=cpu)
        save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
