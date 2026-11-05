# Contributing

Run `python -m unittest discover -s tests -v`. Run the Rust unit tests and the Python/Rust differential test whenever changing scheduling. Never turn skipped native/hardware tests into claimed passes.

Every feature must say whether evidence is synthetic, compiler-estimated, measured, or calibrated. Do not add guessed RNGD constants. Add schema fixtures and source revision before claiming support for a vendor format. Unknown operations/fields must not become zero-cost operations.

Changes to memory placement, aliasing, context ordering and resource models need adversarial tests. Learned parameters may affect only performance ranking, not legality, numerical tolerance, compiler validation, or deployment permission.

Current v1 holds whole buffers/resources. Add a new IR version or explicit fields for changed semantics rather than silently interpreting existing files differently. Increment package/cache version when algorithm output changes. Keep generated measurements and raw trace source identifiers separate from predictions.

Before importing third-party code, check licenses and preserve attribution. Source references do not mean those libraries are dependencies.
