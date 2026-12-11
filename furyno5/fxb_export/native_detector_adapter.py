"""Portable image I/O over an immutable, compiled HF detection execution plan."""
import json
import math
from pathlib import Path
from types import SimpleNamespace


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        if weights_dir is not None:
            raise ValueError('Original checkpoint weights are resolved by the nested execution plan')
        config=json.loads((root/'runtime_config.json').read_text())
        if not (root/config['native_package']).is_file():
            raise ValueError('Missing compiled detection package')

    def __init__(self, root, report, stack, weights_dir=None):
        import torch
        import furiosa.torch as sdk
        from transformers import AutoImageProcessor
        from fxbx import ExecutionFXB
        self.config=json.loads((root/'runtime_config.json').read_text())
        self.processor=AutoImageProcessor.from_pretrained(root/'processor',local_files_only=True)
        self.labels=json.loads((root/'processor/config.json').read_text())['id2label']
        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        self.torch,self.sdk=torch,sdk
        self.model=stack.enter_context(ExecutionFXB(root/self.config['native_package']))

    def validate_predict_inputs(self, inputs):
        if not isinstance(inputs,dict) or set(inputs)-{'image','threshold','top_k'}:
            raise ValueError('Expected image, optional threshold and top_k')
        image=inputs.get('image')
        if not isinstance(image,str) or not Path(image).is_file():
            raise ValueError('image must name an existing image on this server')
        threshold=inputs.get('threshold',.3)
        if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1:
            raise ValueError('threshold must be a finite number between0 and1')
        top_k=inputs.get('top_k',self.config['queries'])
        if type(top_k) is not int or not 1<=top_k<=self.config['queries']:
            raise ValueError('top_k exceeds the compiled query count')
        return dict(image=image,threshold=threshold,top_k=top_k)

    def predict(self, inputs):
        from PIL import Image
        inputs=self.validate_predict_inputs(inputs)
        with Image.open(inputs['image']) as image:
            image=image.convert('RGB')
            width,height=image.size
            pixels=self.processor(images=image,return_tensors='pt')['pixel_values'].contiguous()
        if list(pixels.shape)!=self.config['input_shape']:
            raise ValueError('Processor output differs from the compiled fixed image profile')
        with self.torch.no_grad():
            logits,boxes=(t.cpu().float() for t in self.model.predict((pixels,)))
            self.sdk.current_stream(self.torch.device('furiosa:0')).synchronize()
            if not self.torch.isfinite(logits).all() or not self.torch.isfinite(boxes).all():
                raise ValueError('Non-finite compiled model output')
            result=self.processor.post_process_object_detection(
                SimpleNamespace(logits=logits,pred_boxes=boxes),threshold=inputs['threshold'],
                top_k=inputs['top_k'],target_sizes=[(height,width)])[0]
        rows=[dict(class_id=int(label),label=self.labels[str(int(label))],score=float(score),box_xyxy=box.tolist())
              for label,score,box in zip(result['labels'],result['scores'],result['boxes'],strict=True)]
        return dict(detections=rows,image_size=[height,width],precision=self.config['precision'])
