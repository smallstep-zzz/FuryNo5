# L2 failure repair: preserve data, fix the producer before blaming the device

The initial 144-plan run has 56 admitted observations and 88 rejected attempts.
The original report and data remain immutable. Repairs use new frozen sources,
new candidate/evidence hashes and separate roots, never revised old labels.

## Confirmed causes from small reproductions

1. **Our compiler precision policy:** all 65 output/intermediate numerical
   failures occurred with FP32 inputs. A real NPU 8×32 by 32×16 matmul had maximum
   absolute error 0.0370239 with default options and 0.000002861 with public
   `implicit_type_casting=False` and
   `implicit_type_casting_all_activation=False`. The latter passed the original
   1e-4 absolute/relative tolerance. Tensor dtype alone did not establish the
   numerical precision of the lowered computation.
2. **Our tensor-store race:** both integrity failures had changed serialized
   file checksums, but tensor contents still matched their content-addressed
   identity. Parallel compilers could both overwrite one shared `.pt`. Store via
   a private temporary file and atomic, no-overwrite hard-link publication;
   atomically publish fixture manifests too. New references include independent
   tensor content digests, retaining old-file compatibility. Thread/process race
   and corruption tests exercise this path.
3. **Our folding precision choice:** five BF16 Conv/BN fold candidates failed
   the CPU oracle. Re-rounding folded FP32 coefficients to BF16 added another
   quantization. Keeping folded coefficients FP32 passed all five existing CPU
   numerical tests without relaxing tolerances. Output remains the contract dtype.
4. **Incomplete trace collection, not established CPU fallback:** five original
   trace failures had zero `run_by_cpu` events. Fresh official profiler invocations
   on saved programs sometimes produced no NPU tasks and later produced tasks.
   Make at most three stateless trace attempts outside timing, retain every raw
   trace, and stop immediately on any CPU model route. If all attempts lack
   evidence, keep `unknown`; output correctness is insufficient for acceptance.

## Scope-safe implementation

Do not globally turn off implicit casts for every model/dtype. A first repair
pilot confirmed this regresses known BF16 lowering: seven of fourteen selected
plans passed and seven failed preparation. This pilot is retained as evidence.
Keep the validated default BF16 route and use explicit strict options for FP32
contracts and FP32 folded coefficients. The first pilot repaired FP32 MLP and
CAS integrity representatives but was not a complete fix.

The installed native strict-FP32 convolution lowering rejected the tested graph
with a `TensorOperation must not have non-tile operations` compiler diagnostic.
Use public PyTorch padding/slicing/patch-matmul/reassembly for that path instead
of silently downcasting it. This is compiled NPU computation, with no model CPU
fallback. Grouped/strided CPU tests compare against independent convolution.
Prepared metadata records runtime input/output dtypes, compiler options and
runtime logical bytes; explicit patch memory is included in feature estimates.
These logical estimates are not physical HBM allocation evidence.

Actual accumulation dtype and execution engine remain **unknown** where the
public graph API does not expose them. Do not infer contraction/vector execution
from input dtype or passing numerical tests. BF16 inputs with FP32 accumulation
and strict FP32-input arithmetic are distinct contracts and cannot share labels
merely because returned tensors are FP32.

Numerical diagnostics now record mismatch count, first divergent flat index,
expected/actual values, RMS/max error and the fixed tolerance, including available
intermediates. Accepted comparison/trace diagnostics are hash-bound proof files.
Failures distinguish a positive CPU-route event from missing NPU trace evidence.

## Mechanical replay

`python -m tplmachine.research.l2_repair SOURCE_RESULT_ROOT NEW_ROOT --deadline EPOCH`
selects one retained failure per cause/family/dtype/partition group and BF16
positive controls, reuses immutable original fixtures and requests only those
known typed plans from the existing bounded CPU/NPU queue. No HF download,
per-shape LLM call or full-model run is involved. `--all-failed` requests the
original rejected plans after representative verification. Original query/plan
IDs remain linked in `repair_manifest.json`; each new run has its own scope and
proof hashes. Never overwrite a retained failed attempt to retry it.

Remote roots under `/root/.cache/tplmachine-collections/catalog-l2-20261107`:

- `diagnosis-v1`: saved-program precision/trace probe (no training labels).
- `repair-v1`: first fourteen-plan pilot, 7 admitted / 7 rejected.
- `after-pilot-v1`: five folding CPU comparisons and bounded compiler probes.
- `repair-v2`: second representative pilot.
- `repair-v2-handoff.json`: completion-event gate; only all planned candidates
  passing authorizes `repair-all-v2` for the original 88 rejected plans.

The gate retains the existing 10:00 KST cutoff and shared `STOP.json`; all remote
jobs are detached and event-supervised. V2 final receipts, not this implementation
description, establish actual acceptance. No predictor fitting or publication is
performed. Compiler ownership/panic diagnostics are facts about that lowering
attempt; they alone do not locate a hardware defect or prove our graph is optimal.

## Further SDK and graph findings

The V2 pilot admitted 9/14; V3 admitted 10/14. Their completion receipts report
queue completion, not full acceptance. The full-88 gates correctly stayed closed.

A public SDK tactic probe then isolated an incorrect family hint: the original
packed BF16 Gated MLP failed with `ForVisionModel` but its original whole graph
passed with `ForLlmModelIOBound`, zero numerical mismatches in the tested case,
positive NPU tasks and no observed CPU route. The wide packed projection alone
also passed with both the LLM hint and `NoConstraint`. The remaining split-output
ownership reproducer still failed with the LLM hint, so only that split-down
pattern requires real independent NPU programs before concatenation. Keep normal
packed whole graphs whole when the official hint works. Requested hints are
recorded; they are not proof of the hardware engine chosen internally.

Strict native FP32 convolution was also tested with `ForMiscModel` and
`NoConstraint`; both still rejected the minimum native convolution graph.
Packing all image patches into one large graph, and accumulating nine offset
matmuls inside one graph, hit tensor-group-offset failures. V4 isolates each
spatial kernel position's patch/matmul as a real NPU program, then sums/reassembles
on NPU and applies BN/ReLU there. Only static weight planes are packed on CPU.
Bias is a separate add, avoiding the unsupported `addmm` import path observed in
V2. Per-program costs and temporary materialization are reflected in features.
This is a correctness route; no speed advantage over native BF16 convolution is
asserted.

Trace retries now target only the missing stage, not the entire DAG. Each selected
trace still covers exactly one invocation with its actual resident inputs and
outputs; each stateless stage gets at most three attempts outside timing. A CPU
route event aborts immediately; exhausted missing evidence remains unknown.
Accumulator/engine fields are typed null when unknown, independently of input
and output dtypes and requested compiler casting policy.

V4 receipts under `repair-v4` and `repair-v4-handoff.json` determine whether the
full rejected cohort may start as `repair-all-v4`. No lower tolerance, invalid
CPU result, compiler-only return or empty trace can authorize that handoff.

## Functional repair checkpoint (before autonomous expansion)

V4 admitted 11/14; only the three strict-convolution preparation cases remained.
V5 admitted 4/5 convolution representatives after separating patch extraction
from the actual matmul. V6 additionally separates BF16→FP32 input conversion as
an NPU program. **All five convolution representatives passed numerical and NPU
execution gates**: four yielded admitted timing labels; one was correctly retained
as `unstable` (60 blocks, half drift 11.37% >10%). That record had numerical_passed,
40 NPU tasks, zero unknown graphs and zero observed CPU routes, but its timing is
not a training Y. Gated FP32/BF16 representatives also passed in V4.

The functional fixes therefore have actual per-family/per-dtype evidence, while
full original-cohort regression is separate. The original 88 rejected plans are
being mechanically replayed in `repair-all-v6` using frozen source `expanded-v3`.
Do not claim 88/88 or full-model support until its receipt is read. The expansion
handoff waits for its completion event, verifies intact hardware/numerical proof
for both families and both dtypes, and preserves failed/unstable records without
promoting their timing labels. Every new HF fixture still faces all normal gates.
