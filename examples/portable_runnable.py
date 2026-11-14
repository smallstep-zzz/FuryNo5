"""Compile a small BF16 graph and package it with FuryNo5 on an SDK host."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from tplmachine.fxb_export.package import build
from tplmachine.torch_backend import setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path, help="New directory for the compiled model and example")
    args = parser.parse_args()
    root = args.workdir
    root.mkdir(parents=True)
    source = root / "compiled_model"
    source.mkdir()
    torch, ft = setup()

    class Double(torch.nn.Module):
        def forward(self, x):
            return x + x

    x = (torch.arange(128, dtype=torch.float32).reshape(8, 16) / 16).to(torch.bfloat16)
    model = Double().eval()
    graph = torch.export.export(model, (x,)).run_decompositions()
    program = ft.compiler.compile(
        graph, ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel)
    )
    (source / "model.runnable").write_bytes(bytes(program.serialize()))
    spec = {"shape": list(x.shape), "dtype": "bfloat16"}
    files = {
        "manifest.json": {
            "model": {"name": "bf16-double", "task": "predict"},
            "runtime": {"adapter": "runnable_dag"},
            "compatibility": {"packages": {p: version(p) for p in ("torch", "furiosa-torch", "furiosa-tcc")}},
            "io_contract": {"method": "predict", "inputs": {"x": spec}, "outputs": {"y": spec}},
        },
        "execution_plan.json": {
            "format": "runnable-dag-v1",
            "steps": [{"id": "double", "artifact": "model.runnable", "inputs": ["x"], "outputs": ["y"]}],
            "device_config": {"fusion": 8, "mesh": "single"},
        },
        "runtime_config.json": {"inputs": {"x": spec}, "outputs": ["y"], "tensor_specs": {"y": spec}},
        "weights_index.json": {"weights": []},
        "memory_plan.json": {},
    }
    for name, data in files.items():
        (source / name).write_text(json.dumps(data))
    (root / "input.json").write_text(json.dumps({"x": x.tolist()}))
    (root / "expected.json").write_text(json.dumps({"y": model(x).tolist()}))
    print(build(source, root / "double.fxbx", standalone=True))


if __name__ == "__main__":
    main()
