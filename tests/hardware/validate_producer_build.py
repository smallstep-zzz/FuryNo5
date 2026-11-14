"""Real NPU acceptance of producer-owned FXB generation (run explicitly)."""
import json
from pathlib import Path
import sys
import torch
import tclmachine


class Cell(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, x, state):
        y = torch.relu(self.linear(x)) + state
        return y, y


def main():
    root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42); torch.set_num_threads(2)
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    changed = x + .5
    cases = [('mlp', torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.ReLU(), torch.nn.Linear(12, 8)), (x,), {}),
             ('cell', Cell(), (x, torch.zeros_like(x)), {'state_inputs': {1: 's'}, 'state_updates': {'s': 1}})]
    results = []
    for name, model, args, options in cases:
        model = model.bfloat16().eval().requires_grad_(False)
        try:
            if '--through-fxbx' in sys.argv:
                from tplmachine.fxb_export.model_export import build_model
                envelope = build_model(model, root / (name + '.fxb'), example_inputs=args, concurrency=2,
                    verification={'validation_inputs': [(changed,)], 'atol': .02, 'rtol': .02,
                                  'repeats': 2, 'replay_timeout': 300}, **options)
                assert envelope['status'] == 'verified'
                r = envelope['result']
            else:
                r = tclmachine.build_verified_model(model, args, root / (name + '.fxb'), validation_inputs=[(changed,)],
                    atol=.02, rtol=.02, repeats=2, replay_timeout=300, compile_workers=2, **options)
            results.append({'case': name, 'status': r['status'], 'replay_calls': len(r['replay']['calls']),
                            'producer_imports': r['replay']['producer_imports'], 'compile_attempts': r['replay']['compile_attempts']})
        except Exception as e:
            results.append({'case': name, 'status': 'failed', 'error': str(e)})
        (root / 'summary.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(results[-1]), flush=True)
    assert all(r['status'] == 'verified' for r in results), results


if __name__ == '__main__': main()
