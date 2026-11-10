"""Deliberately wrong reference must prevent publishing an actual runnable FXB."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from safetensors.torch import load_file, save_file
from tplmachine import verified_build

root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=False)
output = root / 'rejected.fxb'
model = torch.nn.Linear(8, 8).bfloat16().eval().requires_grad_(False)
x = torch.ones(4, 8, dtype=torch.bfloat16)
original = verified_build._run_worker

def wrong_reference(spec, timeout):
    data = json.loads(spec.read_text())
    name = data['calls'][0]['expected'][0]
    path = spec.parent / name
    value = load_file(str(path))['value'] + 100
    save_file({'value': value}, str(path))
    data['files'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec.write_text(json.dumps(data))
    return original(spec, timeout)

try:
    with patch.object(verified_build, '_run_worker', side_effect=wrong_reference):
        verified_build.build_verified_model(model, (x,), output, validation_inputs=[(x + 1,)], atol=.02, rtol=.02)
except verified_build.VerifiedBuildError:
    receipt = json.loads((Path(str(output) + '.verified') / 'result.json').read_text())
    replay = json.loads((Path(str(output) + '.verified') / 'replay.json').read_text())
    assert receipt['status'] == 'failed' and not output.exists()
    assert replay['stage'] == 'call:0' and replay['error_type'] == 'AssertionError', replay
    print(json.dumps({'status': 'passed', 'check': 'wrong numerical reference rejected', 'final_fxb_exists': False}))
else:
    raise AssertionError('Incorrect reference produced a verified FXB')
