# Specification: Bounded Jev 720k decision dataset importer (`#9`)

## Schema and CLI
- Command: `data-lab import-jev-decisions [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.jev-decisions-import-input.v1`
- Output schema: `data-lab.jev-decisions-import.v1`

## Requirements

### R9.1 Source, license, and non-gating provenance pinning
- Pins bookmark `https://x.com/MaziyarPanahi/status/2118418069920088298` and records `dataset_url_located: bool`, `dataset_source_url: Option<String>`, `dataset_revision: Option<String>`, `license_spdx: Option<String>`, and `license_status` (`unverified_missing_source_link`, `pinned_admitted`, `blocked_unknown_license`).
- Enforces `unpinned_network_download_forbidden == true` and `author_claims_non_gating == true` (the announced "720,000 decisions" figure is preserved as an unverified author claim, never an acceptance target).
- Rejects `execution_enabled == true` unless `execution_mode == "external_verified_import"`, `dataset_url_located == true`, and `license_status == "pinned_admitted"`. Never executes a network download inside Data Lab.

### R9.2 Cryptographic payload and manifest verification
- Bounds sample size to `1..=256` rows and rejects rows exceeding `max_sample_rows`.
- Computes pure-Rust FIPS 180-4 SHA-256 over every row's immutable payload (`"{prompt_payload}\n{source_label}\n{answer_payload}"`) and rejects any mismatch against `declared_content_sha256`.
- Verifies `declared_manifest_sha256` against the canonical ordered `(row_id, computed_content_sha256)` stream for the sample.

### R9.3 Transitive decision/session lineage split isolation and exact row conservation
- Computes undirected transitive closure over all rows joining equal `decision_id`, equal `session_id`, equal `computed_content_sha256`, and `parent_decision_id -> decision_id` links (rejecting self-loops and cyclic parent chains).
- Quarantines every `train` row in any component containing a `validation` or `test` row as `cross_split_lineage`, independent of input row order.
- Assigns every row one mutually exclusive primary disposition in strict precedence order: `held_out`, `cross_split_lineage`, `unknown_cost`, `duplicate_content`, `label_disagreed`, `label_ambiguous_abstain`, `label_unaudited`, `admitted_verified`, conserving `total == sum(dispositions)`.

### R9.4 Independent label quality audit and `#3` cost accounting
- Validates consistency between `independent_label_status` (`agreed`, `disagreed`, `ambiguous_abstain`, `unaudited`) and `independent_label` vs `source_label`.
- Unaudited, disagreed, and ambiguous rows cannot enter `admitted_verified`.
- Treats `None` cost fields as unknown (`unknown != 0`; explicit `Some(0)` is free). Checks definite budget overflow (`known_label_cost_floor > label_quality_budget_units || known_acquisition_cost_floor > acquisition_budget_units`) BEFORE `inconclusive_incomplete_cost`.
