# Security and safety boundaries

TPLMachine does not execute or emulate NPU instructions, install SDKs, patch binaries, or change device state. Ordinary validate/simulate/tune/fit/compare commands have no network dependencies.

- `capture` executes a caller-selected trusted Cargo project. Build scripts/proc macros can run arbitrary host code. It requires explicit opt-in, uses no shell interpolation, creates a fresh output directory, and terminates its POSIX process group on timeout.
- `--native` executes a trusted local Rust binary. Do not point it at an untrusted download. Returned events are independently checked, but this is not a sandbox for hostile executables.
- JSON parsing rejects duplicate keys/non-finite literals and limits input size. IR limits graph size. Schemas are not a guarantee against every denial-of-service input; use process limits for untrusted workloads.
- Calibration uses numeric JSON, not pickle, eval, or dynamic module names. Labels marked hardware are caller-declared; evidence authenticity is not cryptographically attested.
- Structural approval only covers declared constraints. Hidden device rules, compiler bugs and actual tensor values require separate validation. Learned models never override the mechanical checker.
- FXBEX output is advisory-only and never modifies a package. Checksums detect changed data, not the identity or trustworthiness of its author.
- The publish script only targets the user's specified TPLMachine repository, refuses a nonempty remote, never force-pushes, and relies on the user's already configured Git authentication. Do not send tokens to chat or store them in repository files.
