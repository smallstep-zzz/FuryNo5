"""Compile one PP-OCRv6 detector partition from the existing SDK reproducer."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import torch


BACKBONE_OUTPUTS = ('Add/32', 'Add/64', 'Add/120', 'Add/152')
LATERAL_OUTPUTS = ('Add/176', 'Add/170', 'Add/164', 'Add/158')
PARTITIONS = {
    'backbone': (('input_1',), BACKBONE_OUTPUTS),
    'neck': (BACKBONE_OUTPUTS, ('Concat/2',)),
    'head': (('Concat/2',), ('Sigmoid/0',)),
    'backbone-stem': (('input_1',), BACKBONE_OUTPUTS[:1]),
    'backbone-later': (BACKBONE_OUTPUTS[:1], BACKBONE_OUTPUTS[1:]),
    'backbone-first-relu': (('input_1',), ('Relu/0',)),
    'neck-lateral': (BACKBONE_OUTPUTS, LATERAL_OUTPUTS),
    'neck-first-lateral': (BACKBONE_OUTPUTS[-1:], LATERAL_OUTPUTS[-1:]),
    'neck-first-projection': (BACKBONE_OUTPUTS[-1:], ('Conv/54',)),
    'neck-first-pool': (('Conv/54',), ('mul_41',)),
    'neck-first-gate': (('mul_41',), ('clamp_5',)),
    'neck-gate-conv55': (('mul_41',), ('Conv/55',)),
    'neck-gate-conv56': (('Relu/10',), ('Conv/56',)),
    'neck-gate-activation': (('Conv/56',), ('clamp_5',)),
    'neck-first-residual': (('Conv/54', 'clamp_5'), LATERAL_OUTPUTS[-1:]),
    'neck-fusion': (LATERAL_OUTPUTS, ('Concat/2',)),
}


def extract(module, inputs, outputs):
    required = set()
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node not in inputs and node not in required:
            if node.op == 'placeholder':
                raise ValueError(f'undeclared boundary input {node.name}')
            required.add(node)
            pending.extend(node.all_input_nodes)

    graph = torch.fx.Graph()
    copied = {node: graph.placeholder(node.name) for node in inputs}
    for node in module.graph.nodes:
        if node in required:
            copied[node] = graph.node_copy(node, copied.__getitem__)
    graph.output(tuple(copied[node] for node in outputs))
    return torch.fx.GraphModule(module, graph)


def singleton_spatial_linear(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    batch, channels, _, _ = x.shape
    output_channels = weight.shape[0]
    return torch.nn.functional.linear(x.reshape(batch, channels),
                                      weight.reshape(output_channels, channels), bias).reshape(
                                          batch, output_channels, 1, 1)


class Capture(torch.fx.Interpreter):
    def __init__(self, module, nodes):
        super().__init__(module)
        self.nodes = set(nodes)
        self.values = {}

    def run_node(self, node):
        value = super().run_node(node)
        if node in self.nodes:
            self.values[node] = value.detach()
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='existing ocr_sdk_expand.py')
    parser.add_argument('--partition', choices=tuple(PARTITIONS), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--singleton-linear', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    prefix, marker, _ = args.source.read_text().partition('    cfg=ft.config.CompilerConfig')
    if not marker:
        raise ValueError('detector reproducer compile boundary is missing')
    # Execute the existing model load, public rewrites and CPU checks only.
    sys.path.insert(0, str(args.source.resolve().parent))
    sys.argv = [str(args.source), 'ocr-det']
    source = {}
    exec(compile(prefix, str(args.source), 'exec'), source)
    module, sample = source['ep'].module(), source['sample']

    def find(path):
        nodes = [node for node in module.graph.nodes
                 if node.name == path
                 or (node.op == 'call_function' and any(name == path
                     for name, _ in node.meta.get('nn_module_stack', {}).values()))]
        match, = nodes
        return match

    inputs, outputs = (tuple(map(find, paths)) for paths in PARTITIONS[args.partition])
    part = extract(module, inputs, outputs)
    rewrites = 0
    if args.singleton_linear:
        for node in part.graph.nodes:
            if node.target != torch.ops.aten.convolution.default:
                continue
            x, weight, _, stride, padding, dilation, transposed, output_padding, groups = node.args
            original_x = next((value for value in inputs if value.name == x.name), x)
            if (tuple(original_x.meta['val'].shape[-2:]) == tuple(weight.meta['val'].shape[-2:]) == (1, 1)
                    and tuple(stride) == tuple(dilation) == (1, 1)
                    and tuple(padding) == tuple(output_padding) == (0, 0) and not transposed and groups == 1):
                node.target = singleton_spatial_linear
                rewrites += 1
        assert rewrites
        part.graph.lint()
        part.recompile()
    cpu_cases = []
    with torch.no_grad():
        for image in (sample, sample.flip(-1).contiguous()):
            capture = Capture(module, (*inputs, *outputs))
            capture.run(image)
            values = tuple(capture.values[node] for node in inputs)
            expected = tuple(capture.values[node] for node in outputs)
            cpu_cases.append((values, expected))
        table = source['table'] if rewrites else {}
        ep = torch.export.export(part, cpu_cases[0][0], strict=False).run_decompositions(table)
        source['normalize_metadata_assertions'](ep)
        exported = ep.module()
        tolerance = {'atol': 2e-6, 'rtol': 3e-5} if rewrites else {'atol': 0, 'rtol': 0}
        cpu_max_abs = []
        for values, expected in cpu_cases:
            actual = exported(*values)
            torch.testing.assert_close(actual, expected, **tolerance)
            cpu_max_abs.append(max((a - b).abs().max().item() for a, b in zip(actual, expected)))

    (args.out / 'graph.txt').write_text(str(ep.graph) + '\n')
    report = {'partition': args.partition, 'stage': 'cpu_passed',
              'input_shapes': [list(t.shape) for t in cpu_cases[0][0]],
              'output_shapes': [list(t.shape) for t in cpu_cases[0][1]],
              'singleton_linear_rewrites': rewrites, 'cpu_max_abs': cpu_max_abs, 'tolerance': tolerance,
              'operations': sum(n.op == 'call_function' for n in ep.graph.nodes)}

    def write_report():
        (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)

    sdk = source['ft']
    config = sdk.config.CompilerConfig(tactic_hint=sdk.config.TacticHintConfig.ForVisionModel)
    assert sdk.config.get_cpu_fallback() is False
    report['stage'] = 'compiling'
    write_report()
    start = perf_counter()
    try:
        sdk.compiler.compile(ep, config, task_name=f'ocr-det-{args.partition}')
        report['stage'] = 'compiled'
    except Exception as error:
        report.update(stage='compile_failed', error=str(error)[-2400:])
        raise
    finally:
        report['compile_seconds'] = perf_counter() - start
        write_report()


if __name__ == '__main__':
    main()
