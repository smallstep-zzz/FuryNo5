"""Assemble YOLO26n BF16 as one standalone .fxbx: the compiled native FXB, its weights, the optional merged
Runnable sidecar, the ranking stage and sample of the published FP32 package, and the bundled adapter.

usage: build_package.py NATIVE_DIR PUBLISHED_FP32.fxbx WORKDIR VERSION_TAG
NATIVE_DIR holds yolo26n-bf16.fxbx, weights.safetensors and, optionally, yolo26n-bf16.fxbx.merged/.
"""
import hashlib, importlib.metadata, json, shutil, sys, zipfile
from pathlib import Path

native, published, work, version_tag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
source = work / 'source'
for sub in ('native', 'ranking', 'assets', 'licenses', 'python/yolo26n_bf16'):
    (source / sub).mkdir(parents=True, exist_ok=False)
shutil.copyfile(native / 'yolo26n-bf16.fxbx', source / 'native/yolo26n-bf16.fxbx')
shutil.copyfile(native / 'weights.safetensors', source / 'native/weights.safetensors')
merged = native / 'yolo26n-bf16.fxbx.merged'
if merged.is_dir():
    shutil.copytree(merged, source / 'native/yolo26n-bf16.fxbx.merged')
with zipfile.ZipFile(published) as old:
    old_manifest = json.loads(old.read('manifest.json'))
    for member, target in (('ranking/stage.pt2', 'ranking/stage.pt2'), ('assets/bus.jpg', 'assets/bus.jpg'),
                           ('assets/classes.json', 'assets/classes.json'),
                           ('assets/original-source.json', 'assets/original-source.json'),
                           ('licenses/AGPL-3.0.txt', 'licenses/AGPL-3.0.txt'),
                           ('licenses/FuryNo5-Apache-2.0.txt', 'licenses/FuryNo5-Apache-2.0.txt')):
        (source / target).write_bytes(old.read(member))
    source_revision = old_manifest['provenance']['revision']
contract = json.loads(json.dumps(old_manifest['io_contract']))
contract['inputs']['images']['description'] = '1..64 image objects; the CPU prepares up to three frames ahead'  # this adapter's prefetch depth
shutil.copyfile(Path(__file__).with_name('adapter.py'), source / 'python/yolo26n_bf16/adapter.py')
(source / 'python/yolo26n_bf16/__init__.py').write_text('')
(source / 'licenses/NOTICE.txt').write_text(
    'Ultralytics YOLO26n weights/ONNX and sample: AGPL-3.0.\n'
    'This package is the original YOLO26n ONNX converted to BF16 and compiled for one RNGD; no other change.\n'
    'Package distribution: AGPL-3.0; adapter and FuryNo5 helpers retain Apache-2.0 notices.\n'
    'No Furiosa SDK or driver binaries are redistributed.\n')
packages = {name: importlib.metadata.version(name) for name in
            ('torch', 'furiosa-torch', 'furiosa-tcc', 'fxbx', 'numpy', 'pillow', 'safetensors')}


def write(name, value):
    (source / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


write('runtime_config.json', {'native_package': 'native/yolo26n-bf16.fxbx', 'input_shape': [1, 3, 640, 640], 'precision': 'BF16',
                              'merged_sidecar': merged.is_dir()})
write('execution_plan.json', {'format': 'bundled-static-execution-fxb', 'artifacts': ['native/yolo26n-bf16.fxbx']})
write('weights_index.json', {'weights': [{'path': 'native/weights.safetensors'}]})
write('memory_plan.json', {'kind': 'native-plan-owned', 'note': 'Nested execution plan owns logical allocation and admission'})
write('manifest.json', {
    'model': {'name': 'YOLO26n-BF16', 'cli_identifier': 'YOLO26n-BF16', 'modality': 'object-detection'},
    'release_version': version_tag,
    'weights': {'mode': 'bundled'},
    'compatibility': {'hardware': 'rngd', 'fusion': 8, 'packages': packages},
    'host_work': old_manifest['host_work'],
    # the bundled adapter is called as adapter(root, report, stack); the name only selects that calling convention
    'runtime': {'adapter': 'native_hf_detector',
                'bundled_python': {'root': 'python', 'entrypoint': 'yolo26n_bf16.adapter:Adapter', 'packages': ['yolo26n_bf16']}},
    'io_contract': contract,
})
from tplmachine.fxb_export.package import build
output = work / 'YOLO26n-BF16.fxbx'
build(source, output, standalone=True, source_url='https://github.com/ultralytics/assets', source_revision=source_revision)
print(json.dumps({'package': str(output), 'bytes': output.stat().st_size, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                  'merged_sidecar': merged.is_dir()}))
