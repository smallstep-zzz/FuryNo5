# Offline exported graph to EDF provider

`tplmachine.edf_export` supplies one model-independent, bounded compiler boundary
for static exported models that the installed official SDK supports. It does not
select a model family, fake an official manifest, load an NPU device, run numerical
experiments, install dependencies, or publish a package.

```python
import torch
from tplmachine.edf_export import export_edf

exported = torch.export.export(model, example_inputs, strict=False)
result = export_edf(exported, example_inputs, config=compiler_config)
report = result.write("new-model.edf")
```

The caller supplies a trusted `ExportedProgram` and the original flat tuple of
CPU tensor inputs. Binding follows `graph_signature.input_specs` exactly:
parameters/buffers resolve by checkpoint key in `exported.state_dict`, and user
inputs resolve by their positional index. Every argument has a named logical
shape/dtype/stride contract. Source graph, source code and binding metadata hashes
plus captured model class identities are recorded without reading tensor values.
No source repository URL or checkpoint revision is invented.

The provider passes the lifted `exported.graph_module` and that complete runtime
argument tuple to public `furiosa.native_common.compiler.compile`, with
`target_ir="edf"`. The target defaults to the API's `renegade` value; a caller may
provide a different supported target. Compiler configuration must be lossless
JSON and is retained unchanged; `None` records use of SDK defaults. Caching is
disabled by default. Compiler failures propagate; there is no CPU replacement.

Exactly one returned `CompiledGraph` must report `is_edf() == True`. Only its
public `serialize()` bytes are returned. Multi-graph output, a CPU graph, an empty
EDF, mutation, dynamic dimensions, noncontiguous tensors, arbitrary Python inputs,
nested/keyword inputs, unlifted state and tensor constants without an explicit
binder are rejected. Output tensors must also have static contiguous contracts.
This gate does not promise support for every operator or exported model.

The public `furiosa.torch.ir.Runnable.from_serialized_edf` loader is used for
metadata inspection only. Its public input/output ABI counts must match all
ordered runtime bindings. Actual `input_dram_shapes`/`output_dram_shapes` are
retained as opaque strings, without parsing representations. A consumer must
compare the reloaded EDF's opaque ABI exactly before device loading. Logical
torch metadata and physical EDF ABI remain separate: their exact coherence is
`unknown` unless an explicit trusted `abi_reader` returns normalized input/output
shape/dtype/stride contracts that match. Actual public `expected_num_fusion` is
recorded when available; mesh/device configuration is never inferred from a
target string. A runtime consumer must provide its verified device configuration.

The source graph keeps weights as external runtime inputs and package consumers
retain the checkpoint separately. That source policy does not independently prove
the compiler omitted every checkpoint-derived value from the EDF: changing
external weights and validating execution remains `not_tested`. No such experiment
is run by this module. Compilation and metadata inspection are not NPU acceptance.

`EDFExport.edf_bytes` and `.contract` can be consumed directly by a packaging
adapter. `.write(path)` exclusively writes a new EDF and returns the same report
with absolute `edf_path`; it does not create directories, overwrite files, write
weights, or construct official FXB metadata. The report carries actual compiler
graph metadata, installed package versions, target/config, logical bindings,
opaque ABI, source identity, EDF SHA256 and explicit untested gates. Missing SDK
versions remain `None` and must not be interpreted as compatibility approval.

Offline preparation tests use PyTorch CPU capture and mock compiler/loader
boundaries only:

```bash
python3 -m unittest discover -s tests -p test_edf_export.py -v
```

These tests establish binding, error and serialization behavior. They do not
establish installed-SDK compilation, numerical correctness or NPU execution.

## Durable EDF ownership (2026-11-09)

Successful `export_edf` now retains the verified EDF and its contract automatically
under `~/.local/share/tclmachine/artifacts/edf/<contract-hash>/`. Set
`TCLMACHINE_ARTIFACT_ROOT` or the API's `artifact_root` for a deployment-owned
persistent volume. This is TCLMachine's artifact repository, independent of the
SDK compiler cache. Keep that volume in backups; removing SDK cache must not remove
these artifacts. Compilation remains cache-disabled by default.

`result.contract` includes `edf_path`, `contract_path`, `artifact_id` and
`artifact_owner=TCLMachine`. fxbX consumes that path directly. Explicit `.write()`
is still available for an additional caller-owned export. Hash identity includes
source graph, bindings, compiler configuration, versions and EDF bytes. Publication
is staged atomically, existing conflicting content fails, and repeated identical
compiles verify existing bytes before reuse. This is storage reuse, not a compiler
cache-hit assertion or NPU acceptance.

## Installed SDK fallback: public TCL + furiosa-tcc

The current server5 2026.4.0 native_common compiler module also lacks a public
`compile`. `export_edf` now routes a single supported static contiguous BF16 2D
mm/linear to existing TCLMachine kernels and installed `furiosa-tcc`. No compiler
is rewritten. Actual kernel argument order replaces lifted Torch order in the
EDF contract; target, source, SDK/compiler identity and exact ABI are retained.
Trainable, aliased, multi-op or unsupported-config graphs stop before compilation.
Biased/unbiased Linear and mm passed actual native-FXB reload, CPU comparison,
official NPU trace and 10 repeated calls on server5. This is not an exporter for
every graph supported by the direct Runnable API.

EDF preprocessing reads fusion configuration. Set fusion8/Single **before**
`from_serialized_edf`; the same EDF otherwise produced expected_num_fusion=1
in an unconfigured process. This was reproduced and fixed in the exporter/consumer.

An earlier Server25 environment used native_torch.Edf (furiosa-torch 2026.2.0),
which lacks this exporter's native_common compiler/Runnable interfaces. That
combination reports SDK_API_UNAVAILABLE before compile; Edf.serialize has a
different weight/ABI contract. Subsequent 2026.4.0 direct-model experiments retain
SDK Runnable serialization, not EDF, through [DIRECT_RUNTIME.md](DIRECT_RUNTIME.md).
Do not treat these two artifact types or SDK environments as interchangeable.
