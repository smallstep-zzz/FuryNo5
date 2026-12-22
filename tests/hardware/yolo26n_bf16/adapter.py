# SPDX-License-Identifier: Apache-2.0
"""YOLO26n BF16: image in, detections out. The neural network runs on the NPU in BF16, the rest on the CPU.

One compiled native FXB (optionally replayed as merged SDK Runnables) holds the whole network. The CPU decodes
and center-crops the image to 640x640, converts it to BF16, and ranks the [1,84,8400] output with the same
ranking stage the FP32 package ships. The request/response contract is the same as the FP32 YOLO26n package.
"""
from base64 import b64decode
from binascii import Error as Base64Error
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import RLock
from time import perf_counter

HOST_WORK = ['image decode/crop640/normalization and BF16 conversion', 'CPU TopK and integer index ranking',
             'confidence filtering and label formatting']
NATIVE = 'native/yolo26n-bf16.fxbx'
WEIGHTS = 'native/weights.safetensors'
RANKING = 'ranking/stage.pt2'
SAMPLE = 'assets/bus.jpg'
PREFETCH = 3  # frames prepared ahead of the NPU in a sequence request
CLASSES = 'assets/classes.json'


class InvalidInput(ValueError):
    """A request rejected entirely by CPU image preparation."""


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        if weights_dir is not None:
            raise ValueError('Weights are bundled with the compiled package')
        root = Path(root)
        for name in (NATIVE, WEIGHTS, RANKING, SAMPLE, CLASSES):
            if not (root / name).is_file():
                raise ValueError('Package is missing ' + name)

    def __init__(self, root, report, stack, weights_dir=None):
        import json
        import torch
        from safetensors.torch import load_file
        from fxbx import ExecutionFXB
        self.root = Path(root).resolve()
        self.preflight(self.root, weights_dir)
        self.labels = json.loads((self.root / CLASSES).read_text())
        self.sample = self.root / SAMPLE
        self.torch = torch
        self.rank = torch.export.load(str(self.root / RANKING)).module()
        self.model = stack.enter_context(ExecutionFXB(self.root / NATIVE, weights=load_file(str(self.root / WEIGHTS))))
        self._lock = RLock()
        self.last_batch_evidence = None

    def memory_summary(self):
        return dict(physical_allocated_bytes=None, merged=getattr(self.model, 'merged_status', None),
                    scope='resident frozen NPU state only; execution workspace and physical HBM unmeasured')

    def _prepare(self, payload):
        try:
            return self._prepare_image(payload)
        except (ValueError, OSError) as error:
            raise InvalidInput(str(error)) from error

    def _prepare_image(self, payload):
        import numpy as np
        from PIL import Image, ImageOps
        torch = self.torch
        if not isinstance(payload, dict) or set(payload) - {'image', 'image_base64', 'mirror'}:
            raise ValueError('Use image="sample", an image file path, or image_base64, with optional mirror')
        if type(payload.get('mirror', False)) is not bool:
            raise ValueError('mirror must be boolean')
        if 'image_base64' in payload and 'image' not in payload:
            encoded = payload['image_base64']
            if not isinstance(encoded, str) or not 0 < len(encoded) <= 61440:
                raise ValueError('Use a base64 JPEG/PNG/WebP no larger than 45KiB')
            try:
                data = b64decode(encoded, validate=True)
            except (Base64Error, ValueError) as error:
                raise ValueError('Invalid base64 image') from error
            if not 0 < len(data) <= 46080:
                raise ValueError('Decoded image exceeds 45KiB')
            source = BytesIO(data)
        elif 'image_base64' not in payload and isinstance(payload.get('image'), str):
            source = self.sample if payload['image'] == 'sample' else Path(payload['image']).expanduser().resolve(strict=True)
            if not source.is_file() or not 0 < source.stat().st_size <= 8 * 1024 ** 2:
                raise ValueError('Image path must name a regular file of at most 8MiB')
        else:
            raise ValueError('Provide exactly one image source')
        try:
            with Image.open(source) as opened:
                if opened.format not in ('JPEG', 'PNG', 'WEBP') or not 0 < opened.width * opened.height <= 4000000:
                    raise ValueError('Use JPEG/PNG/WebP with at most four million pixels')
                photo = ImageOps.fit(opened.convert('RGB'), (640, 640))
                if payload.get('mirror', False):
                    photo = ImageOps.mirror(photo)
                array = np.ascontiguousarray(np.array(photo, dtype=np.float32).transpose(2, 0, 1)[None]) / 255.
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError('Cannot decode supported image') from error
        value = torch.from_numpy(array).contiguous()
        return value, sha256(memoryview(value.numpy()).cast('B')).hexdigest()

    def _infer(self, value):
        torch = self.torch
        with torch.no_grad():
            out = self.model.predict((value.bfloat16(),))
            out = (out[0] if isinstance(out, (tuple, list)) else out).cpu().float()
            if not torch.isfinite(out).all():
                raise RuntimeError('Non-finite compiled model output')
            return self.rank(out)

    def _format(self, ranked):
        detections = []
        for x1, y1, x2, y2, score, category in ranked[0].tolist():
            if score < .25:
                continue
            index = int(category)
            if category != index or not 0 <= index < len(self.labels):
                raise RuntimeError('Invalid ranked class label')
            detections.append(dict(class_id=index, class_name=self.labels[index], score=score,
                                   box_xyxy=[x1, y1, x2, y2]))
        return dict(valid=True, detections=detections, confidence_threshold=.25, precision='BF16',
                    input_size=[640, 640], coordinate_space='center-cropped resized640x640 image',
                    host_work=list(HOST_WORK), execution_scope='NN body on NPU in BF16; ranking on CPU')

    def predict(self, payload):
        try:
            return self._predict(payload)
        except InvalidInput as error:
            return dict(valid=False, error=str(error))

    def _predict(self, payload):
        with self._lock:
            if not isinstance(payload, dict):
                raise InvalidInput('Prediction input must be a JSON object')
            sequence = 'images' in payload
            if sequence:
                if set(payload) != {'images'} or not isinstance(payload['images'], list) or not 1 <= len(payload['images']) <= 64:
                    raise InvalidInput('Use images:[image_payload,...] with 1..64 frames')
                images = payload['images']
            else:
                images = [payload]
            started = perf_counter()
            results, hashes = [], []
            if sequence:
                # Frames are prepared ahead on the CPU (decode and resize release the GIL, so threads overlap) while the
                # NPU call stays serialized and in request order. One thread cannot keep a 7ms NPU busy: preparing a frame
                # takes about 12ms.
                with ThreadPoolExecutor(max_workers=PREFETCH, thread_name_prefix='yolo26-image') as worker:
                    pending = deque(worker.submit(self._prepare, frame) for frame in images[:PREFETCH])
                    for index in range(len(images)):
                        value, digest = pending.popleft().result()
                        following = index + PREFETCH
                        if following < len(images):
                            pending.append(worker.submit(self._prepare, images[following]))
                        results.append(self._format(self._infer(value)))
                        hashes.append(digest)
            else:
                value, digest = self._prepare(images[0])
                results.append(self._format(self._infer(value)))
                hashes.append(digest)
            wall = perf_counter() - started
            self.last_batch_evidence = dict(frame_input_sha256=hashes, frames=len(images), wall_seconds=wall,
                                            batch_size=1, physical_npus=1, input_shape=[1, 3, 640, 640],
                                            scope='image_to_detections_including_preprocess_transfers_and_postprocess')
            if sequence:
                return dict(valid=True, frames=len(images), seconds=wall, fps=len(images) / wall, results=results,
                            host_work=list(HOST_WORK),
                            timing_scope='whole request throughput; serialized batch-one inference with up to three frames prepared ahead on the CPU')
            result = results[0]
            result['seconds'] = wall
            return result
