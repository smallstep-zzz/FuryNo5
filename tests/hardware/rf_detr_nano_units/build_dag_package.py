"""Assemble RF-DETR-Nano BF16 (3 compiled units, coordinate math in FP32) as one runnable-dag-v1 .fxbx.

The three SDK Runnables are chained on the device by fxbX's RunnableDAG: [AB] -> [decoder layer 0] -> [layer 1 + heads].
Weights/buffers are exported with the Runnables and bundled; the bundled adapter does image preprocessing and detection
postprocessing on the CPU. usage: build_dag_package.py WORKDIR VERSION_TAG
"""
import hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
import torch

sys.path.insert(0, "/root/dongjin/rfbuild")
torch.set_num_threads(4)
os.environ.setdefault("FP32_PARTS", "pos,loc,prop,box")
from common import REPO, REV, sample_pixels
from stages import Stages
import tplmachine.public_decompositions as pd
import custom_decomps

EXTRA = [e for e in open("/root/dongjin/rfbuild/extra_decomps.txt").read().split() if e]
_orig = pd.inference_decompositions


def _patched(preserve_ops=()):
    table = _orig(preserve_ops)
    table.update(torch._decomp.get_decompositions([eval("torch.ops.aten." + e) for e in EXTRA]))
    table.update(custom_decomps.TABLE)
    return table


pd.inference_decompositions = _patched
from tplmachine.direct_runtime import prepare_model

work, version_tag = Path(sys.argv[1]), sys.argv[2]
FP32_PARTS = tuple(p for p in os.environ["FP32_PARTS"].split(",") if p)
source = work / "source"
for sub in ("artifacts", "weights", "processor", "assets", "licenses", "python/fury_runnable_detector"):
    (source / sub).mkdir(parents=True, exist_ok=False)

x = sample_pixels()
st = Stages(fp32=FP32_PARTS)


class Chain(torch.nn.Module):
    def __init__(self, *parts):
        super().__init__()
        self.parts = torch.nn.ModuleList(parts)

    def forward(self, *args):
        for part in self.parts:
            args = part(*args)
            args = args if isinstance(args, tuple) else (args,)
        return args


defs = [("ab", Chain(st.a(), st.b()), ["pixels"], ["ab.target", "ab.ref32", "ab.source"]),
        ("g", st.layer(0), ["ab.target", "ab.ref32", "ab.source"], ["g.hidden", "g.ref32", "g.source"]),
        ("jf", Chain(st.layer(1, final_norm=True), st.f()), ["g.hidden", "g.ref32", "g.source"], ["logits", "boxes_t"])]
specs, steps, weights = {}, [], []
args = (x,)
with torch.no_grad():
    for name, mod, ins, outs in defs:
        example = tuple(t.contiguous() for t in args)
        out = mod(*example)
        out = out if isinstance(out, tuple) else (out,)
        for n, t in zip(outs, out):
            specs[n] = {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}
        prepared = prepare_model(mod, example, artifact_root=tempfile.mkdtemp(prefix=f"dag_{name}_", dir="/root/dongjin/rfbuild/artifacts"))
        parts = prepared.export_parts()
        (source / "artifacts" / f"{name}.runnable").write_bytes(parts["runnable"])
        step_inputs, tensors = [], {}
        for spec, value in zip(parts["bindings"]["inputs"], parts["runtime_args"]):
            if spec["kind"] == "user_input":
                step_inputs.append(ins[spec["user_index"]])
            else:
                tname = f"{name}.{spec['target']}"
                step_inputs.append(tname)
                tensors[tname] = value.detach().contiguous()
        torch.save(tensors, source / "weights" / f"{name}.pt")
        weights.append({"path": f"weights/{name}.pt",
                        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype).removeprefix("torch.")} for k, v in tensors.items()}})
        steps.append({"id": name, "artifact": f"artifacts/{name}.runnable", "inputs": step_inputs, "outputs": outs})
        prepared.close()
        args = out

def save(name, value):
    (source / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


save("execution_plan.json", {"format": "runnable-dag-v1", "device_config": {"fusion": 8, "mesh": "single"}, "steps": steps})
save("weights_index.json", {"weights": weights})
save("runtime_config.json", {"inputs": {"pixels": {"shape": [1, 3, 384, 384], "dtype": "float32"}}, "outputs": ["logits", "boxes_t"],
                              "tensor_specs": specs, "input_shape": [1, 3, 384, 384], "queries": 300, "precision": "BF16",
                              "fp32_parts": list(FP32_PARTS)})
save("memory_plan.json", {})
sys.path.insert(0, "/root/dongjin/furyno5")
print("units", [s["id"] for s in steps], "weights MB", round(sum(p.stat().st_size for p in (source / "weights").iterdir()) / 1e6, 1),
      "runnables MB", round(sum(p.stat().st_size for p in (source / "artifacts").iterdir()) / 1e6, 1))

# ---- manifest, bundled adapter, assets, and the final archive ----
import glob, zipfile
published = zipfile.ZipFile(glob.glob("/root/dongjin/rfdetr/releases/*/*/RF-DETR-Nano-BF16.fxbx")[0])
old = json.loads(published.read("manifest.json"))
snapshot = Path(glob.glob(f"/root/dongjin/hf/hub/models--Roboflow--rf-detr-nano/snapshots/{REV}")[0])
for name in ("config.json", "preprocessor_config.json"):
    shutil.copyfile(snapshot / name, source / "processor" / name)
shutil.copyfile("/root/dongjin/rfdetr/sample.png", source / "assets/sample.png")
(source / "licenses/Apache-2.0.txt").write_bytes(published.read("licenses/Apache-2.0.txt"))
(source / "licenses/NOTICE.txt").write_text(
    "Original checkpoint/configuration: Roboflow/rf-detr-nano@" + REV + " (Apache-2.0).\n"
    "The bundled weights are that checkpoint converted to BF16 (box-head output padded to 32 columns, identity matrices added);\n"
    "no other change. Adapter, conversion and packaging: FuryNo5 (Apache-2.0). SDK libraries are not bundled.\n"
    "sample.png: NASA astronaut image, public domain, distributed by scikit-image.\n")
shutil.copyfile("/root/dongjin/rfbuild/adapter.py", source / "python/fury_runnable_detector/adapter.py")
(source / "python/fury_runnable_detector/__init__.py").write_text("")
manifest = {
    "model": {"name": "RF-DETR-Nano-BF16", "cli_identifier": "RF-DETR-Nano-BF16", "architecture": "HF detection logits and boxes"},
    "release_version": version_tag,
    "weights": {"mode": "bundled", "repo": "Roboflow/rf-detr-nano", "revision": REV},
    "compatibility": old["compatibility"],
    # the bundled adapter is called as adapter(root, report, stack); the name only selects that calling convention
    "runtime": {"adapter": "native_hf_detector",
                "bundled_python": {"root": "python", "entrypoint": "fury_runnable_detector.adapter:Adapter",
                                   "packages": ["fury_runnable_detector"]}},
    "io_contract": old["io_contract"],
}
save("manifest.json", manifest)
from tplmachine.fxb_export.package import build
output = work / "RF-DETR-Nano-BF16.fxbx"
build(source, output, standalone=True, source_url="https://huggingface.co/Roboflow/rf-detr-nano", source_revision=REV)
digest = hashlib.sha256(output.read_bytes()).hexdigest()
print(json.dumps({"package": str(output), "bytes": output.stat().st_size, "sha256": digest}))
