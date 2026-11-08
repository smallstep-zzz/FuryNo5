# Real RNGD comparison: retain existing implementation

Decision: **do not promote the new TCL replacement**. Numerical and official NPU
trace gates passed in isolated shape processes, but the new packed TCL did not
beat the same Torch artifact called through the same direct SDK boundary.

| Rows/hidden/intermediate | Existing wrapper | Same Torch artifact, direct | TCL baseline | TCL packed |
|---|---:|---:|---:|---:|
|1/128/256|85.179µs|74.725µs|74.318µs|74.678µs|
|16/128/256|not compared|not compared|77.027µs|76.666µs|

These are host-call-to-completed-NPU means, not pure device kernel time. Each
measurement uses30 alternating blocks×512 synchronized calls, resident inputs,
preparation/compilation/warmup/profiling excluded. BF16; fusion8; Single mesh;
SDK2026.4. CPU model fallback disabled. All accepted candidates passed numerical
checks and official per-artifact NPU traces with zero observed CPU routes/unknown
graphs. This is a synthetic single gated-MLP region, not full Qwen inference.
The raw Torch control uses the exact same loaded program and weights as the
wrapped control. The TCL candidates use the same logical inputs/weights.

Packed TCL's mean advantage over raw Torch is0.062%, with a log-ratio heuristic
upper bound1.029: no reliable advantage. Its12.33% advantage over the wrapped path
is explained by a changed host call envelope, not evidence of a better NPU kernel.
The wrapper/raw difference is approximately10.45µs in this experiment. A safe
fast binding/ingress-validation optimization remains a separate research item;
no production validation or integrity guard was removed here.

Rows16 packed vs TCL baseline differs by0.47%, with an upper ratio1.015; also not
eligible under the5% screen. A previous Torch control was not tested at rows16.
The heuristic is not a formal sequential statistical confidence guarantee.

## Failures and repair

The first job finished wave55 collection then stopped its producer. Cold tracing
reported `invalid trace reference time`. Warming the resident program before
profiling passed rows1 but the later rows16 packed trace remained unknown after
three attempts. Numerical checks passed, so this was not a demonstrated TCL
numerical failure or CPU fallback. Running each shape in a fresh process passed
both. This is a bounded profiler-state workaround, not an SDK bug fix.

The runner now requires `--rows 1` or `--rows 16` per process, persists gate
failure details and raw small timing samples, and includes a raw-artifact control.
Its promotion gate rejects apparent wrapper-only speedups. A completed background
supervisor bypasses the old active-wave wait; server collection remains paused.

```bash
# Installed SDK Python, preserved source snapshot/PYTHONPATH and shared NPU lock:
python -m optimization_playground.validate_tcl_portfolio --rows 1 \
  --output NEW_OUTPUT \
  --background-job /root/TPLMachine/reports/continuous-improvement-20261108/job-v3 \
  --background-state /root/TPLMachine/reports/continuous-improvement-20261108/state.json
```

Repeat in a separate process with `--rows 16` and another output path. Source
snapshots used for the retained results are v16(rows16) and v17(fair rows1) under
`/root/TPLMachine/playground_versions`. The final CLI/proposal gate adds explicit
single-shape enforcement. Source kernels remain `official_mlp_kernels.py`.
JSON records beside this report retain proof summaries and timing samples; raw
profiler traces stay on the server. Existing model/artifacts/service routes stay
unchanged. These observations are not automatically admitted as training labels
or physical HBM/roofline measurements.
