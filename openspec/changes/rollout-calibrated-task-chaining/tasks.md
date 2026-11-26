# Implementation tasks

- [x] Write OpenSpec proposal, design, requirement spec, and task list under `openspec/changes/rollout-calibrated-task-chaining/`.
- [x] Implement pure-Rust default-off rollout-calibrated task filtering and mechanical task chaining engine (`src/rollout_calibrated_chaining.rs`) with FIPS 180-4 SHA-256 verification, transitive split quarantine, `#3` six-dimension cost accounting (`unknown != 0`, definite overflow precedence), strict probe+train rollout and label budget charging, executable negative controls, and paired held-out cohort evaluation (`compare-rollout-chaining`).
- [x] Add deterministic built-in contract fixture `rollout_calibrated_chaining_v1` in `src/fixture_batch4.rs` (re-exported via `src/fixture.rs`) without altering any existing fixture or default curation behavior.
- [x] Wire `compare-rollout-chaining [--input FILE] --out NEW_DIRECTORY` into `src/lib.rs` and `src/main.rs`, preserving all 17 existing CLI commands, 77 prior tests, and prior retained `evidence/` byte-for-byte.
- [x] Add unit, integration, negative-control, and CLI repeatability/round-trip tests (`tests/rollout_calibrated_chaining.rs`, `tests/cli.rs`, `src/main.rs`).
- [x] Update `README.md`, `docs/source-review.md`, and `openspec/README.md`.
- [x] Validate on `spark-e442` with `cargo fmt --all -- --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --locked --all-targets`, `cargo test --locked --doc`, and `nix flake check path:. --no-update-lock-file --option builders ''`.
- [x] Verify 2-run byte-identical checks across all 18 CLI commands, confirm all 6 prior retained `evidence/` directories remain 100% byte-identical, and publish SHA-256-verified retained evidence under `evidence/rollout-calibrated-task-chaining/` with empty `COMPLETE` markers and zero host-path leaks.

All tasks above are backed by observed execution recorded in [evidence/rollout-calibrated-task-chaining/README.md](../../../evidence/rollout-calibrated-task-chaining/README.md).
