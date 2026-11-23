# Specification: Default-off Marin Mochi intermediate-checkpoint importer (`#12`)

## Schema and CLI
- Command: `data-lab import-marin-mochi [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.marin-mochi-import-input.v1`
- Output schema: `data-lab.marin-mochi-import.v1`

## Requirements

### R12.1 Default-off execution, weights-out-of-git, and bounded cohort guards
- Declares `execution_mode` (`default_off_external_import` | `external_manifest_receipt`), `execution_enabled: bool`, `local_fetch_enabled: bool`, `weights_in_git_forbidden: bool`, `overwrite_previous_checkout_forbidden: bool`, `author_claims_non_gating: bool`, and `author_withdrawn_scores_imported: bool`.
- Rejects `weights_in_git_forbidden == false`, `overwrite_previous_checkout_forbidden == false`, `author_claims_non_gating == false`, or `author_withdrawn_scores_imported == true`.
- In `default_off_external_import`, requires `execution_enabled == false` and `local_fetch_enabled == false`.
- Enforces bounded cohort size (`max_cohort_snapshots` in `1..=8`, strictly less than the 57 total released checkpoints) so the full training run is never pulled by default.

### R12.2 Exact snapshot manifest, tokenizer, license, and state-absence pinning
- Pins repository `open-athena/Marin-Mochi-535B-A23B`, blog `https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/`, bookmark `https://x.com/dlwh/status/2122799840057004296`, tokenizer `marin-community/marin-tokenizer` at revision `a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`, and license `OpenMDW-1.1`.
- For each candidate snapshot, records `branch_name`, `step`, `training_phase`, `context_length_tokens`, `hf_upload_manifest` (`manifest_present`, `manifest_filename`, `manifest_sha256`, `branch_commit_sha`, `absent_reason`), `shard_count`, `approx_payload_bytes: Option<u64>`, `optimizer_state_absent`, `dataloader_state_absent`, `post_training_absent`, `inference_parity_validated`, `serving_requirement`, and optional `parent_branch` lineage.
- Validates acyclic monotonic parent-step lineage (`parent.step < child.step`) and requires at least one final release export (`step-393491` / `main`) in the retained cohort.

### R12.3 Filter conservation, explicit unknown-cost accounting, and split/contamination isolation
- Conserves 100% of candidate snapshots across mutually exclusive dispositions: `retained_in_cohort`, `excluded_outside_phase_subset`, `excluded_missing_manifest_pin`, `excluded_unknown_cost`, `quarantined_contamination_split_leak`, and `duplicate_snapshot`.
- Accounts for `transfer_cost_units`, `storage_cost_units`, `eval_cost_units`, and `approx_payload_bytes` with `unknown != 0`; checks definite cost/payload ceiling overflow BEFORE `inconclusive_incomplete_cost`.
- Checks declared probe families against `known_leaked_benchmark_hashes`, quarantining leaked probes as first-class `contamination_risk_blocked` outcomes.

### R12.4 Optional default-off probe evaluation arm
- When `eval_arm` is present, requires `loader_qualified == true` before any probe may record `evaluated`; unqualified loaders may only report `failed_load`, `contamination_risk_blocked`, or `abstained_unsupported`.
- Never treats authors' missing or withdrawn benchmark scores as Data Lab results.
