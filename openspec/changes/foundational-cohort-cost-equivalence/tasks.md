# Implementation tasks

- [x] Write OpenSpec proposal, design, four requirement specs (`#1`–`#4`), and task list under `openspec/changes/foundational-cohort-cost-equivalence/`.
- [x] Implement pure-Rust FIPS 180-4 SHA-256 helper (`src/sha256.rs`) with NIST test vectors (`unsafe_code = "forbid"`, zero dependencies).
- [x] Implement `#1` bounded RSI experience cohort importer (`src/rsi_import.rs`) with manifest/payload SHA-256 verification, row conservation, strict lineage/leakage rejection, owner-admitted equivalence, and local curation comparison (`import-rsi-cohort`).
- [x] Implement `#2` multi-cohort learner/domain curation comparison (`src/learner_cohorts.rs`) with frozen contract, matched 5-category budgets + evaluation, repeated paired/counterbalanced runs, input-order & no-change controls, retention/forgetting checks, and separate per-cohort verdicts (`compare-learner-cohorts`).
- [x] Implement `#3` bounded 6-dimension experience cost accounting (`src/cost_accounting.rs`) with full-funnel conservation, `measured`/`derived`/`estimated`/`unknown` provenance, amortized rule-authoring labeling ledger, shared-lease deduplication, anti-gaming retry/duplicate-ack checks, and exact cost-per-accepted denominators (`account-experience-costs`).
- [x] Implement `#4` content and lineage equivalence key qualification (`src/equivalence.rs`) separating cryptographic SHA-256 hashes, canonical normalized keys, and administrative metadata keys, with bounded closure, cycle/conflict auditing, adversarial collision/false-merge/false-split/bypass controls, approximate-detector confusion matrix, and held-out selector-view isolation proof (`qualify-equivalence-keys`).
- [x] Add four deterministic built-in fixtures to `src/fixture.rs` without modifying any existing fixture.
- [x] Wire `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, and `qualify-equivalence-keys` into `src/main.rs` and `src/lib.rs`, preserving 100% of existing commands and evidence.
- [x] Add thorough unit, integration, adversarial, and CLI repeatability/round-trip tests (`tests/rsi_import.rs`, `tests/learner_cohorts.rs`, `tests/cost_accounting.rs`, `tests/equivalence.rs`, `tests/cli.rs`).
- [x] Update `README.md`, `docs/source-review.md`, and `openspec/README.md` accurately.
- [x] Validate with `cargo fmt --all -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked --all-targets`, `cargo test --locked --doc`, and `nix flake check --no-update-lock-file --option builders ''`.
- [x] Run 2-run byte-identical checks across all 8 CLI commands, verify existing retained evidence remains byte-identical, and publish SHA-256-verified retained evidence under `evidence/foundational-cohort-cost-equivalence/` with empty `COMPLETE` markers and zero host-path leaks.

All tasks above are backed by observed execution recorded in [evidence/foundational-cohort-cost-equivalence/README.md](../../../evidence/foundational-cohort-cost-equivalence/README.md).
