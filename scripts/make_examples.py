"""Regenerate transparent synthetic fixtures, never hardware measurements."""
from pathlib import Path
import json
import math
import random
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tplmachine.io import write_json, digest
from tplmachine.ir import Program, Profile
from tplmachine.simulate import simulate


def main():
    profile = {
      "schema": "tplmachine.profile.v1", "name": "Synthetic four-bank teaching profile",
      "target": "synthetic-4bank", "unit": "ns", "evidence": "synthetic",
      "provenance": "Hand-chosen demo values. NOT RNGD measurements or architectural constants.",
      "environment": {"device": "synthetic", "compiler": "none", "firmware": "none", "sdk": "none", "profile_version": "1", "scope": "synthetic_kernel_elapsed", "clock_policy": "synthetic"},
      "resources": {"tensor": 1, "vector": 1, "dma": 1}, "contexts": ["main", "sub", "dma"],
      "memories": {f"spm.pe{i}": {"capacity_bytes": 512, "alignment": 64, "banks": 4, "bank_width": 64,
                    "bank_ports": 1, "model_bank_contention": True} for i in range(2)},
      "costs": {key: {"startup": 4, "work_per_tick": 1, "bytes_per_tick": 16,
                     "resources": {resource: 1}, "kinds": ["relu"], "accessible_regions": ["spm.pe0"],
                     "relative_error": 0.25} for key, resource in (("tensor_relu", "tensor"), ("vector_relu", "vector"))}}
    buffers = []
    for identifier, offset, initialized, output in (("a", 0, True, False), ("out_a", 64, False, True),
                                                     ("b", 256, True, False), ("out_b", 320, False, True)):
        buffers.append({"id": identifier, "shape": [16], "dtype": "float32", "region": "spm.pe0", "offset": offset,
                        "allocation_bytes": 64, "initialized": initialized, "output": output})
    program = {"schema": "tplmachine.program.v1", "name": "synthetic-placement-demo", "target": "synthetic-4bank",
               "buffers": buffers, "context_order": True,
               "operations": [{"id": f"relu_{x}", "kind": "relu", "context": ctx, "cost_key": cost,
                    "deps": [], "reads": [x], "writes": [f"out_{x}"], "work": 16, "transfer_bytes": 0}
                  for x, ctx, cost in (("a", "main", "tensor_relu"), ("b", "sub", "vector_relu"))]}
    write_json(ROOT / "examples/synthetic_profile.json", profile)
    write_json(ROOT / "examples/placement.json", program)
    write_json(ROOT / "examples/placement_space.json", {"schema": "tplmachine.placement-space.v1",
                                                       "offsets": {"b": [128, 256], "out_b": [64, 192, 320]}})
    write_json(ROOT / "examples/timeline.json", {"events": [{"name": "load", "start": 0, "duration": 5, "context": "dma"},
                                                            {"name": "compute", "start": 3, "duration": 9, "context": "main"}]})
    write_json(ROOT / "examples/timeline_mapping.json", {"schema": "tplmachine.timeline-mapping.v1", "source_revision": "synthetic-example-not-furiosa",
        "unit": "ns", "events_path": ["events"], "id_path": ["name"], "start_path": ["start"],
        "duration_path": ["duration"], "lane_path": ["context"]})
    tensor = {"result": {"shape": [3], "dtype": "float32", "values": [0.0, 1.0, 2.0]}}
    write_json(ROOT / "examples/expected.json", tensor)
    write_json(ROOT / "examples/actual.json", tensor)
    base = simulate(Program.parse(program), Profile.parse(profile))
    rng = random.Random(20261105)
    measurements = []
    for i in range(80):
        predicted = 20.0 + i * 2.0
        work = 16 + 4 * i
        measured = predicted * 1.3 * math.exp(0.03 * math.log1p(work) + rng.gauss(0, 0.008))
        measurements.append({"id": f"synthetic-{i}", "group": f"program-{i}", "program_hash": digest({"synthetic_program": i}),
            "profile_hash": base["profile_hash"], "environment": base["environment"], "unit": "ns",
            "predicted": predicted, "total_work": work, "total_transfer_bytes": 0,
            "operation_count": 2, "measured": measured, "source": "synthetic"})
    write_json(ROOT / "examples/synthetic_measurements.json", measurements)

if __name__ == "__main__":
    main()
