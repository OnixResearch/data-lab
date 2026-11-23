# Implementation tasks

- [x] Write OpenSpec proposal, design, specification, and task list for `retained-replay-under-corrections` grounded in `memory-lab @ 0b1a557a` and `rsi-lab @ a667d4e8`.
- [x] Implement pure-Rust retained/replayed experience policy comparison engine (`src/replay.rs`) with explicit provenance (`self_supervised`, `mined`, `replay`), delayed correction/retraction/supersession lineage closure, cross-split transitive quarantine, 3 named replay policies under strictly matched `(storage, labeling, training)` budgets, full cost preservation without unknown-to-zero coercion, separated memory-retrieval vs learner-task cohort reporting, and bounded JSON parsing/serialization.
- [x] Add built-in `replay_under_corrections_v1()` fixture in `src/fixture.rs` covering paired original/changed-policy records, delayed erratum retraction, derived descendants, duplicate-receipt resurrection, interrupted conversion, expired/ambiguous/unknown-cost/zero-cost rows, cross-split lockbox contamination, and gains/regressions/inconclusive held-out cohorts without modifying existing fixtures.
- [x] Extend CLI in `src/main.rs` with `compare-replay-policies [--input FILE] --out NEW_DIRECTORY`, preserving `benchmark`, `audit-rsi-splits`, `compare-target-cohorts`, and `evidence/bootstrap/` byte-identical.
- [x] Add unit, integration, adversarial (resurrected retracted experience, single-category budget overflow, unknown-cost coercion, cross-split lineage contamination, delayed correction, interrupted conversion, provenance violations), and CLI repeatability/round-trip tests.
- [x] Update documentation (`README.md`, `docs/source-review.md`, `openspec/README.md`) accurately without overstating scope.
- [x] Validate with `cargo fmt --all -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked --all-targets`, `cargo test --locked --doc`, and `nix flake check --no-update-lock-file --option builders ''`.
- [x] Verify 2-run byte-identical artifacts for all CLI commands and publish SHA-256-verified retained evidence under `evidence/retained-replay-under-corrections/` with empty `COMPLETE` marker and zero host-path leaks.

All tasks above are backed by observed execution recorded in [evidence/retained-replay-under-corrections/README.md](../../../evidence/retained-replay-under-corrections/README.md).
