"""Old (one gather of 6-byte pixels) versus new (row gather then column gather) BF16 Conv2d patch packing, on the NPU.

usage: fury run -x -q -- flock <npu lock> python tests/hardware/probe_conv_rows_cols.py [--build-only]
Each YOLO26n geometry is built both ways from tplmachine.tcl_conv2d.build_conv2d (the module flag
ROW_COLUMN_PATCHES selects the packing), run on identical inputs, and compared bit for bit; then both are timed.
The two TCL sources are different, so each variant is compiled separately (no shared kernel cache here).
"""
import json, statistics as st, sys, time
from math import prod
import torch
import furiosa.torch as sdk
from tplmachine import tcl_conv2d

# (name, input shape, weight shape, stride, padding, groups)
CASES = [
    ('stem 3->16 s2 (642 padded input)', (1, 3, 642, 642), (16, 3, 3, 3), 2, 0, 1),
    ('16->32 s2 (322 padded input)', (1, 16, 322, 322), (32, 16, 3, 3), 2, 0, 1),
    ('8->16 s1 (162 padded input)', (1, 8, 162, 162), (16, 8, 3, 3), 1, 0, 1),
    ('16->8 s1 (162 padded input)', (1, 16, 162, 162), (8, 16, 3, 3), 1, 0, 1),
    ('32->32 s1 (42 padded input)', (1, 32, 42, 42), (32, 32, 3, 3), 1, 0, 1),
    ('64->64 s1 pad1 (20x20)', (1, 64, 20, 20), (64, 64, 3, 3), 1, 1, 1),
    ('depthwise 128 3x3 pad1 (20x20)', (1, 128, 20, 20), (128, 1, 3, 3), 1, 1, 128),
    ('depthwise 64 7x7 pad3 (20x20)', (1, 64, 20, 20), (64, 1, 7, 7), 1, 3, 64),
    ('32->32 s1 (82 padded input, P=6400)', (1, 32, 82, 82), (32, 32, 3, 3), 1, 0, 1),
    ('64->64 s1 (62 padded input, P=3600)', (1, 64, 62, 62), (64, 64, 3, 3), 1, 0, 1),
    ('16->16 s1 (102 padded input, P=10000)', (1, 16, 102, 102), (16, 16, 3, 3), 1, 0, 1),
    ('64->128 s2 (82 padded input, P=1600)', (1, 64, 82, 82), (128, 64, 3, 3), 2, 0, 1),
    ('depthwise 32 3x3 s1 pad1 (80x80, P=6400)', (1, 32, 80, 80), (32, 1, 3, 3), 1, 1, 32),
    ('depthwise 128 3x3 s1 pad1 (40x40, P=1600)', (1, 128, 40, 40), (128, 1, 3, 3), 1, 1, 128),
]


def spec(shape):
    return dict(shape=list(shape), dtype='bfloat16', stride=[prod(shape[i + 1:]) for i in range(len(shape))])


def source(case, new):
    _, x, w, stride, padding, groups = case
    dims, out = tcl_conv2d.conv2d_geometry([spec(x), spec(w), spec((w[0],))],
                                           dict(stride=[stride] * 2, padding=[padding] * 2, dilation=[1, 1], groups=groups))
    tcl_conv2d.ROW_COLUMN_PATCHES = new
    return tcl_conv2d.build_conv2d(dims, bias=True), out


class Kernel(torch.nn.Module):
    def __init__(self, text):
        super().__init__()
        self.kernel = sdk.TclModule(text)

    def forward(self, *args):
        return self.kernel(*args)[0]


def compile_kernel(text, args):
    graph = torch.export.export(Kernel(text).eval(), args, strict=False)
    return sdk.CompileModule.from_exported(graph, compiler_config=sdk.config.CompilerConfig(
        implicit_type_casting=False, implicit_type_casting_all_activation=False))


def main():
    build_only = '--build-only' in sys.argv
    sdk.config.set_cpu_fallback(False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    device = torch.device('furiosa:0')
    sync = lambda: sdk.current_stream(device).synchronize()
    torch.manual_seed(0)
    report = []
    for case in CASES:
        name, x, w = case[0], case[1], case[2]
        args = (torch.randn(x).bfloat16(), torch.randn(w).bfloat16(), torch.randn(w[0]).bfloat16())
        row = {'case': name}
        built = {}
        for label, new in (('old', False), ('new', True)):
            text, out = source(case, new)
            try:
                built[label] = compile_kernel(text, args)
                row[label + '_compiled'] = True
            except Exception as error:
                row[label + '_compiled'] = str(error).strip().splitlines()[-1][:160]
        if not build_only and len(built) == 2:
            results = {}
            for label, module in built.items():
                module.to(device)
                on = [a.to(device) for a in args]
                for _ in range(10):
                    module(*on)
                sync()
                results[label] = module(*on).cpu()
                times = []
                for _ in range(60):
                    t = time.perf_counter(); module(*on); sync(); times.append(time.perf_counter() - t)
                row[label + '_ms'] = round(st.median(times) * 1e3, 3)
            row['bit_identical'] = bool(torch.equal(results['old'], results['new']))
            row['max_abs_diff'] = float((results['old'].float() - results['new'].float()).abs().max())
            reference = torch.nn.functional.conv2d(args[0].float(), args[1].float(), args[2].float(), stride=case[3],
                                                   padding=case[4], groups=case[5])
            for label in ('old', 'new'):
                error = (results[label].float() - reference).abs()
                row[label + '_err_vs_f32_max_mean'] = [round(float(error.max()), 4), round(float(error.mean()), 5)]
            row['speedup'] = round(row['old_ms'] / row['new_ms'], 2)
        report.append(row)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
