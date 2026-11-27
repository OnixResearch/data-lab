# Implementation tasks

- [x] Write OpenSpec proposal, design, requirement spec, and task list under `openspec/changes/ontoaxiom-cohort-and-functorial-migration/`.
- [x] Implement pure-Rust functorial Kan-extension migration round-trip & lineage check (`check_functorial_migration_invariants` + unit tests) in `src/equivalence.rs` (`#17`) without altering `qualify-equivalence-keys` output.
- [x] Implement pure-Rust default-off OntoAxiom (`arXiv:2512.05594`) cohort import & comparison harness in `src/ontoaxiom.rs` (`#16`) covering all 5 axiom types (`subclass`, `disjoint`, `subproperty`, `domain`, `range`), FIPS 180-4 SHA-256 lineage, transitive split quarantine, `#3` 6-dimension cost accounting, `unavailable_external_runtime` separation, and integrated `#17` functorial migration + negative controls.
- [x] Add built-in default-off fixture `ontoaxiom_comparison_v1` in `src/fixture_batch4.rs` (re-exported via `src/fixture.rs`) and wire `compare-ontoaxiom [--input FILE] --out NEW_DIRECTORY` into `src/lib.rs` and `src/main.rs`.
- [x] Add integration tests (`tests/ontoaxiom_functorial.rs`, `tests/cli.rs`) and update `docs/source-review.md`, `README.md`, and `openspec/README.md`.
- [x] Verify on `spark-6d1b` (`MemoryMax=48G`): `cargo fmt --all -- --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --offline --locked --all-targets` + `--doc`, 2-run byte-identical checks across all 19 CLI commands, and `nix flake check path:. --no-update-lock-file --offline --option builders ''`.
- [x] Publish SHA-256-verified retained evidence under `evidence/ontoaxiom-cohort-and-functorial-migration/` and confirm all 7 prior `evidence/` directories remain untouched.

All tasks above are backed by observed execution recorded in [evidence/ontoaxiom-cohort-and-functorial-migration/README.md](../../../evidence/ontoaxiom-cohort-and-functorial-migration/README.md).
