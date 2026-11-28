"""One synchronous Julia-1 TCL tail request after the Opt device is released."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys


def main():
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbx import ExecutionFXB

    root, report_dir = map(Path, sys.argv[1:])
    torch.set_num_threads(2)
    specs = ((torch.bfloat16, (1, 40, 384), 30720), (torch.int32, (1, 40), 160),
             (torch.int32, (1, 3), 12), (torch.int32, (1, 3), 12), (torch.int32, (1,), 4))
    expected = sum(size for _, _, size in specs)
    data = sys.stdin.buffer.read(expected + 1)
    if len(data) != expected:
        raise ValueError('Wrong Julia TCL tail request size')
    inputs = []
    position = 0
    for dtype, shape, size in specs:
        raw = bytearray(data[position:position+size])
        inputs.append(torch.frombuffer(raw, dtype=dtype).reshape(shape))
        position += size
    if not torch.isfinite(inputs[0]).all().item():
        raise ValueError('Julia TCL tail requires finite BF16 embeddings')
    contract = json.loads((root/'visa/julia-bridge.json').read_bytes())
    profile = Profiler(str(report_dir/'tcl-tasks.json')) if os.environ.get('FURYNO5VISA_JULIA_PROFILE') else nullcontext()
    sdk.config.set_cpu_fallback(False)
    with torch.inference_mode(), ExecutionFXB(root/'julia.fxbx') as tail:
        merged = tail.merged_status.get('forward', {})
        if not merged.get('merged_runnables', '').startswith('used') or merged.get('groups') != contract['merged_groups']:
            raise RuntimeError('Julia TCL tail did not use the verified merged Runnables')
        with profile:
            output, = tail.predict(inputs)
        if sdk.config.get_cpu_fallback() or list(output.shape) != [1, 3]:
            raise RuntimeError('Julia TCL tail returned invalid execution evidence')
        packet = output.float().contiguous().view(torch.uint8).numpy().tobytes()
    sys.stdout.buffer.write(packet)


if __name__ == '__main__':
    main()
