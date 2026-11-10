This probe uses public `furiosa-opt-std = 0.10.0` APIs only. It is not a
LayerNorm implementation or a registered lowering.

`cargo furiosa-opt check --offline` accepts the two-dynamic-plus-constant
operand form. Enabling `three-dynamic-trait` intentionally rejects a second
dynamic VRF operand with `IntoTernaryOperand` E0277. Float FMA requires the
public Way4 sequence: narrow split, FMA, widen concat.

Run the adjacent `probe_rust_fma_bridge.py` from a private copy of the source:

```sh
python probe_rust_fma_bridge.py --phase traits --crate rust_fma_bridge --out evidence/traits
python probe_rust_fma_bridge.py --phase prepare --crate rust_fma_bridge --out evidence/prepare
```

The installed custom driver used the existing `nightly-2026-05-01` toolchain.
Set `RUSTUP_TOOLCHAIN` for this job; a stable-toolchain mismatch can fail before
type checking. On a host without `cc`, supply an authorized host compiler using
`CC` and `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER`. No SDK modification or
system installation is part of this project.

Observed SDK2026.4 boundary: Rust-to-DFG generation passed, but the public
`tcl.visa.call` DRAM binding failed TCL DFG import. Matching-axis and concrete
DRAM mappings did not resolve it. The installed `furiosa-tcc --help` documents
TCL input, with no compile-from-DFG dialect option. The generated binary DFG was
passed opaquely to the official compiler and was not inspected. No Rust FMA NPU
claim follows from the successful type check or DFG generation.
