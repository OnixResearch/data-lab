# Implementation tasks

- [x] Write OpenSpec proposal, design, specifications, and task list grounded in `rsi-lab @ 8948b339cef809ab329aa8d6fe97968ffa9f9678`.
- [x] Implement bounded dependency-free JSON parser and deterministic escaping helpers in `src/json.rs`.
- [x] Implement pure-Rust transitive split quarantine engine (`src/rsi_splits.rs`) covering `train`/`val`/`lockbox`/`excluded`, transitive closure on `scenario_id`/`seed`/`content_key`/`lineage_group`, exact primary-reason precedence, administrative vs cryptographic key receipts, and bounded JSON parsing.
- [x] Implement pure-Rust target-provenance cohort comparison engine (`src/cohorts.rs`) comparing `oracle_distilled` vs `outcome_only_binary` under matched 6-category aggregate budgets with full failure/rejection/quarantine/unknown-cost retention and separated curation vs held-out cohort outcomes.
- [x] Add `rsi-lab @ 8948b339`-grounded fixtures (`R1 TRAIN`, `R1 VAL`, `A/A`, `beyond_rules_lockbox_reservation`, `exclusions_v54`, plus adversarial leak/duplicate/unknown-cost/zero-cost cases) in `src/fixture.rs` without changing existing `curation()`.
- [x] Extend CLI in `src/main.rs` with `audit-rsi-splits` and `compare-target-cohorts` while keeping `benchmark` byte-identical to bootstrap.
- [x] Add meaningful invariant, adversarial leak, unknown-cost, provenance violation, JSON parser boundary, and CLI repeatability/fresh-directory tests.
- [x] Update documentation (`README.md`, `docs/source-review.md`, `openspec/README.md`) to reflect the pinned `rsi-lab @ 8948b339` source review and new commands without overstating scope.
- [x] Run `cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, and `nix flake check --no-update-lock-file`.
- [x] Verify byte-identical outputs across 2 local runs of `benchmark`, `audit-rsi-splits`, and `compare-target-cohorts` and retain compact deterministic evidence under `evidence/rsi-split-quarantine-and-target-cohorts/` with zero absolute host path leaks or secrets.

All tasks above are backed by observed execution recorded in [evidence/rsi-split-quarantine-and-target-cohorts/README.md](../../../evidence/rsi-split-quarantine-and-target-cohorts/README.md).
