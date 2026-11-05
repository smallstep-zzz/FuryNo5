# Native scheduler

A dependency-free Rust event scheduler. This is an optional executable, not an ABI shim into the Furiosa SDK. It implements whole-operation capacity reservations and only consumes sanitized numeric tasks.

`TPLM1` stdin protocol: magic line, resource-count line, comma-separated capacities line, task-count line, then one line per task containing duration, priority, dependency indices (or `-`), and resource-index:demand entries (or `-`), separated by tabs. Output is `index start end` per line. Python verifies all returned events independently.

Build: `cargo build --release --manifest-path native/Cargo.toml` from repository root.
Test: `cargo test --manifest-path native/Cargo.toml`.

Rust source and five unit tests are supplied. The authoring environment lacked cargo/rustc, so this initial native implementation was NOT compiled or run locally. CI is configured to compile it and compare 100 random DAGs under two scheduling policies against Python; actual CI results must be checked after upload.
