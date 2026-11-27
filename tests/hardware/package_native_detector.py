"""Wrap a verified native HF detector without changing its compiled payloads."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native','snapshot','sample','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('sha256','name','version','precision'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args()
    from fxbex.execution_fxb import read_execution_plan
    from tplmachine.fxb_export.package import build
    import tplmachine.fxb_export.native_detector_adapter as adapter
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(a.native)!=a.sha256:raise ValueError('Verified native package changed')
    plan=read_execution_plan(a.native);entry=plan['entries']['forward']
    if len(entry['inputs'])!=1 or len(entry['outputs'])!=2:
        raise ValueError('Expected pixels through logits and normalized boxes')
    shape=plan['tensors'][entry['inputs'][0]]['shape']
    logits,boxes=[plan['tensors'][n]['shape'] for n in entry['outputs']]
    if len(shape)!=4 or shape[:2]!=[1,3] or len(logits)!=3 or boxes!=[1,logits[1],4]:
        raise ValueError('Unsupported compiled detector I/O')
    checkpoint=plan['source_metadata']['checkpoint']
    for name,expected in checkpoint['files'].items():
        if Path(name).name!=name or digest(a.snapshot/name)!=expected:
            raise ValueError('Original checkpoint differs: '+name)
    source=a.output.with_suffix('.source');source.mkdir(parents=True,exist_ok=False)
    for name in ('packages','processor','assets','python/fury_native_detector','licenses'):
        (source/name).mkdir(parents=True)
    shutil.copyfile(a.native,source/'packages/detector.fxbx')
    for name in ('config.json','preprocessor_config.json'):
        shutil.copyfile(a.snapshot/name,source/'processor'/name)
    shutil.copyfile(a.sample,source/'assets/sample.png')
    shutil.copyfile(Path(adapter.__file__),source/'python/fury_native_detector/adapter.py')
    (source/'python/fury_native_detector/__init__.py').write_text('')
    license_path=Path(__file__).resolve().parents[2]/'LICENSE'
    shutil.copyfile(license_path,source/'licenses/Apache-2.0.txt')
    (source/'licenses/NOTICE.txt').write_text(
        'Original checkpoint/configuration: '+checkpoint['repo']+'@'+checkpoint['revision']+' (Apache-2.0).\n'
        'Adapter and packaging: FuryNo5 (Apache-2.0). SDK libraries are not bundled.\n'
        'sample.png: NASA astronaut image, public domain, distributed by scikit-image.\n')
    def write(name,value):(source/name).write_text(json.dumps(value,indent=2)+'\n')
    write('runtime_config.json',dict(native_package='packages/detector.fxbx',input_shape=shape,queries=logits[1],precision=a.precision))
    write('execution_plan.json',dict(format='bundled-static-execution-fxb',artifacts=['packages/detector.fxbx']))
    write('weights_index.json',dict(weights=[]));write('memory_plan.json',dict(kind='native-plan-owned',note='Nested execution plan owns logical allocation and admission'))
    packages={name:importlib.metadata.version(name) for name in ('fxbx','torch','furiosa-torch','furiosa-tcc','transformers','tokenizers','Pillow','safetensors','torchvision','numpy','huggingface_hub')}
    manifest=dict(model=dict(name=a.name,cli_identifier=a.name,architecture='HF detection logits and boxes'),
        release_version=a.version,weights=dict(mode='original_checkpoint',repo=checkpoint['repo'],revision=checkpoint['revision']),
        compatibility=dict(hardware='rngd',fusion=8,packages=packages),
        runtime=dict(adapter='native_hf_detector',bundled_python=dict(root='python',entrypoint='fury_native_detector.adapter:Adapter',packages=['fury_native_detector'])),
        io_contract=dict(schema_version=1,method='predict',
            inputs=dict(image=dict(type='image_path',required=True,description='Existing image path on the RNGD host'),
                        threshold=dict(type='number',default=.3,description='Detection confidence threshold0..1'),
                        top_k=dict(type='integer',default=logits[1],description='Maximum detections,1..compiled query count')),
            outputs=dict(detections=dict(type='array',description='class_id,label,score,box_xyxy in original pixels'),
                         image_size=dict(type='array',description='Original height,width'),precision=dict(type='string')),
            example_input=dict(image={'$asset':'assets/sample.png'},threshold=.3),
            expected_result='Completed detection JSON with original-pixel boxes; CPU image processing, NPU neural graph'))
    write('manifest.json',manifest)
    build(source,a.output,source_url='https://huggingface.co/'+checkpoint['repo'],source_revision=checkpoint['revision'])
    if digest(source/'packages/detector.fxbx')!=a.sha256:raise ValueError('Native payload changed')
    print(json.dumps(dict(package=str(a.output),sha256=digest(a.output),native_sha256=a.sha256,compiler_calls=0)))


if __name__=='__main__':main()
