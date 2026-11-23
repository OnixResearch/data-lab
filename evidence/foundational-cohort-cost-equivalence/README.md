# Retained evidence: foundational cohort import, multi-cohort curation, cost accounting, and equivalence key qualification (`#1`–`#4`)

Bounded deterministic artifact sets verifying GitHub issues `#1`, `#2`, `#3`, and `#4` in Data Lab without external dependencies (`Cargo.toml` and `Cargo.lock` untouched, `unsafe_code = "forbid"`).

## Published artifact sets

- **`#1` (`import-rsi-cohort/`)**: Bounded `rsi-lab @ a667d4e8` cohort import receipt with FIPS 180-4 SHA-256 verification of immutable record bytes and manifest bindings, exact owner-vs-adapter admission count equivalence (`6/6`), explicit unsupported-field and unknown-cost preservation, and local curation comparison (`input-order` 1/3 domains vs `domain-balanced` 3/3 domains) without claiming learner improvement.
- **`#2` (`compare-learner-cohorts/`)**: Multi-cohort comparison across 3 distinct `(learner_id, domain_id)` cohorts under matched `(acquisition, generation, labeling, filtering, training)` budgets, repeated paired/counterbalanced runs, input-order & no-change controls, separate per-cohort verdicts (`gain` within-domain, `regression` cross-learner, `inconclusive_incomplete_cost` preventing winning by omission, `zero_success`, and `inconclusive` cross-domain).
- **`#3` (`account-experience-costs/`)**: Full-funnel 6-dimension cost accounting (`attempted -> produced -> independently_checked -> unique -> eligible -> selected_accepted`) keeping every dimension separate, preserving retries/failed/interrupted/rejected/duplicate work, deduplicating overlapping shared leases (`2400ms -> 1800ms`), tracking amortized rule-authoring labeling cost separately from selection debits, and qualifying the deliberately incomplete-cost arm as `qualified_inconclusive_incomplete_cost` (`unknown != 0`).
- **`#4` (`qualify-equivalence-keys/`)**: Content and lineage equivalence qualification separating exact SHA-256 cryptographic content hashes, canonical normalized keys (`normalized_parent`), and administrative metadata keys; auditing canonical metadata conflicts without silent cheaper-duplicate substitution (`2 < 5` rejected); verifying exact-copy, alpha-rename, multi-hop unknown-cost bridge, late held-out arrival, cycle, dedup-order, false-merge, and false-split controls; and proving held-out label non-interference in `SelectorCandidateView` (`trusted_in_process_field_discipline_not_os_sandbox`).

## Verification

- `cargo fmt --all -- --check`: exit 0
- `cargo clippy --all-targets --locked -- -D warnings`: exit 0
- `cargo test --locked --all-targets`: 49 passed, 0 failed
- `cargo test --locked --doc`: 0 failed
- `nix flake check --no-update-lock-file --option builders ''`: exit 0
- 2-run byte-identical repeatability verified across all 8 CLI commands (`benchmark`, `audit-rsi-splits`, `compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`).
- Existing retained evidence (`evidence/bootstrap/`, `evidence/rsi-split-quarantine-and-target-cohorts/`, `evidence/retained-replay-under-corrections/`) verified 100% byte-identical.
- Exact source, test, build, and artifact SHA-256 digests are recorded in [manifest.json](manifest.json). Empty `COMPLETE` markers confirm artifact publication only.
