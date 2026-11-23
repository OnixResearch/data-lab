# RSI split quarantine and target-cohort validation evidence

Executed with pinned Rust 1.85.1 via `flake.nix` (`nix (Nix) 2.36.0`) against `OnixResearch/rsi-lab @ 8948b339cef809ab329aa8d6fe97968ffa9f9678` (`beyond-rules-20261122`). [manifest.json](manifest.json) binds exact source, test, build-input, and emitted artifact SHA-256 digests.

## Observed validation

| Check | Observed result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --all-targets --locked -- -D warnings` | Passed |
| `cargo test --locked --all-targets` | 24 passed (3 unit + 4 CLI + 7 curation + 4 RSI splits + 6 target cohorts) |
| `cargo test --locked --doc` | Passed |
| `nix flake check --no-update-lock-file --option builders ''` | Passed (`package-and-tests` and `rust-quality`) |
| Two fresh runs of `benchmark` | All 4 artifacts byte-identical across runs and byte-identical to `evidence/bootstrap/` |
| Two fresh runs of `audit-rsi-splits` | All 4 artifacts byte-identical across runs; JSON parsed with `jq empty` |
| Two fresh runs of `compare-target-cohorts` | All 4 artifacts byte-identical across runs; JSON parsed with `jq empty` |

## Retained results

- **Transitive split quarantine** ([audit-rsi-splits/summary.md](audit-rsi-splits/summary.md), [inputs.json](audit-rsi-splits/inputs.json), [results.json](audit-rsi-splits/results.json)): 25 rows spanning `R1 TRAIN`, `R1 VAL`, `A/A`, `beyond_rules_lockbox_reservation`, `exclusions_v54`, and adversarial fixtures. All 5 adversarial leaks (`exact_id_collision`=1, `content_key_leak`=2, `lineage_component_leak`=2 including 2-hop transitive lockbox bridge and val seed overlap) are quarantined; `unknown_cost`=1 does not block the later known-cost copy; explicit zero-cost row stays `eligible` (6 eligible total); `duplicate`=1 links to canonical `r1-train-row-01`. Administrative metadata keys are explicitly separated from the 8 SHA-256 cryptographic content-hash rows.
- **Target-provenance cohort comparison** ([compare-target-cohorts/summary.md](compare-target-cohorts/summary.md), [inputs.json](compare-target-cohorts/inputs.json), [results.json](compare-target-cohorts/results.json)): Compares `oracle_distilled` vs `outcome_only_binary` (`pure_binary`, `0/0/0` oracle calls) under a matched 250-unit aggregate ceiling with 6 separate cost categories (`acquisition`, `generation`, `labeling`, `filtering`, `training`, `evaluation`). Selected work is matched at `120/250` each while retaining 1 unknown-cost attempt per arm (`all_work_exact_total = null`, `budget_compliance = unverifiable_unknown_cost`) plus rejected, unsuccessful, quarantined, duplicate, and budget-excluded attempts. Intermediate curation metrics (`5/11` vs `4/11` selected) are reported separately from independently checked held-out outcomes across 3 distinct cohorts (240 episodes, `source_status = authored_fixture_illustrative`).

## Limits

This evidence validates deterministic pure-Rust quarantine, cohort-comparison accounting, provenance enforcement, and artifact repeatability. No live learner training, GPU execution, or production promotion ran in Data Lab; those responsibilities remain with RSI Lab. The empty `COMPLETE` markers confirm artifact publication only.
