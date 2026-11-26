"""Compare bitwise-identical pinned JPEG preprocessing; CPU only."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--captured',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    import numpy as np
    from PIL import Image,ImageOps
    import torch
    from safetensors.torch import load_file
    expected = load_file(str(a.captured/'samples.safetensors'))
    rows = []
    for threads in (2,4,8,16):
        torch.set_num_threads(threads)
        for method in ('original','numpy_planar','numpy_out'):
            times,parts = [], []
            for index in range(23):
                mirrored = bool(index % 2)
                started = perf_counter()
                with Image.open(a.image) as im:
                    rgb = im.convert('RGB')
                decoded = perf_counter()
                resized = ImageOps.fit(rgb,(640,640))
                if mirrored:
                    resized = ImageOps.mirror(resized)
                fitted = perf_counter()
                if method == 'original':
                    array = np.array(resized,dtype=np.float32).transpose(2,0,1)[None]/255.
                    tensor = torch.from_numpy(array).contiguous()
                elif method == 'numpy_planar':
                    array = np.ascontiguousarray(np.array(resized,dtype=np.float32).transpose(2,0,1)[None])/255.
                    tensor = torch.from_numpy(array)
                else:
                    hwc = np.asarray(resized,dtype=np.float32)
                    array = np.empty((1,3,640,640),dtype=np.float32)
                    np.divide(hwc.transpose(2,0,1)[None],np.float32(255.),out=array)
                    tensor = torch.from_numpy(array)
                finished = perf_counter()
                case = 'mirrored_bus' if mirrored else 'bus'
                oracle = expected[case+'_x0']
                assert tensor.shape == oracle.shape and tensor.stride() == oracle.stride()
                assert torch.equal(tensor.view(torch.int32),oracle.view(torch.int32)),method
                if index >= 3:
                    times.append(finished-started)
                    parts.append(dict(decode_s=decoded-started,fit_s=fitted-decoded,layout_scale_s=finished-fitted))
            rows.append(dict(threads=threads,method=method,bitwise_equal=True,median_s=median(times),
                samples_s=times,components={k:median(v[k] for v in parts) for k in parts[0]}))
    result = dict(status='passed',npu_used=False,rows=rows)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
