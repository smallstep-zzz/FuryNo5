# Bounded e-graph experiment — relocated outside TCLMachine

The optimizer implementation and experiment runner now live in the separate
[Optimization Playground](../optimization_playground/README.md):

- `optimization_playground/methods/egraph.py`
- `optimization_playground/compare_npu.py`
- `optimization_playground/tests/test_egraph.py`

They are excluded from the TCLMachine wheel and serving path. The former
`research.mlp_egraph` module and `candidate_search='mlp_egraph'` core hook were
removed. Import/architecture tests enforce that core packages never import the
Playground. The safe SDK backend and evidence gates are reused as dependencies,
not replaced by experimental optimization logic.

The [earlier actual NPU comparison](validation/mlp-egraph-20261108/RESULTS.md)
remains retained:8 candidates passed, but the same packed artifact won and no
extra NPU gain was demonstrated. Original e-graph ideas follow the
[egg tutorial](https://github.com/egraphs-good/egg/blob/main/src/tutorials/_01_background.rs)
and [TENSAT](https://arxiv.org/abs/2101.01332); their published speedups are not
RNGD results. The bounded implementation keeps fixed BF16 rounding boundaries,
64-node /4-iteration /20ms limits and at most8 typed small-MLP candidates.

Current experiment:
```
python -m optimization_playground.compare_npu --output NEW_REPORT --retained MATCHING_MEASUREMENTS
python -m unittest optimization_playground.tests.test_egraph
```

Use the Playground's data conversion → group-held-out training → replay comparison
workflow to test new strategies. A proposal never automatically changes TCLMachine.
