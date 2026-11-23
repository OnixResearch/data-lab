# Specification: Bounded RSI experience cohort importer (`#1`)

## Schema and CLI
- Command: `data-lab import-rsi-cohort [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.rsi-cohort-import-input.v1`
- Output schema: `data-lab.rsi-cohort-import.v1`
- Execution mode explicitly distinguishes `source_inspection` from `fixture_import` and `external_manifest_import`.

## Requirements

### R1.1 Pinned source/schema revision and immutable byte verification
- Every input pins `source_repo`, `source_revision`, `source_schema`, `cohort_id`, `manifest_binding` (`manifest_present`, `manifest_id`, `data_file`, `declared_data_sha256`, `manifest_sha256`, `owner_admitted_count`, `owner_rejected_count`, `owner_validation_passed`), and `local_curation_budget_units`.
- Every record carries immutable `content_payload` UTF-8 bytes and `declared_content_sha256`, plus `episode_id`, `task_id`, `domain`, `parent_sha256`, `normalized_parent_sha256`, `split`, `source_split`, `exposure_history`, `source_generator`, `label_provenance`, `owner_admitted`, `owner_rejection_reason`, `lineage_parent_record_id`, `costs` (`generation`, `labeling`, `filtering` as `Option<u64>`), and `unsupported_fields`.
- The importer computes exact SHA-256 over each record's `content_payload` and over the canonical corpus payload stream, rejecting missing manifests, modified manifests (`declared_data_sha256` mismatch), and tampered record bytes.

### R1.2 Bounded validation and malformed lineage rejection
- Bounds: `1..=256` records, `<= 2048` payload bytes per record, `<= 16` lineage graph depth, `<= 16` unsupported field entries per record, `<= 128` bytes per metadata field, costs `<= 1_000_000`.
- Rejects dangling `lineage_parent_record_id`, lineage cycles, graph depth exceeding bound, and malformed SHA-256 digests.

### R1.3 Complete row conservation and strict disposition precedence
- Original split, lineage, cost, and unsupported fields are never rewritten.
- Primary mutually exclusive dispositions (in precedence order):
  1. `held_out_split` (`split != train`)
  2. `inherited_or_exposed_holdout` (`source_split != fresh` or held-out exposure entry present)
  3. `crossed_episode_identity` (`episode_id` appears in multiple splits or duplicates an episode across conflicting contexts)
  4. `renamed_parent_leak` (`normalized_parent_sha256` or `parent_sha256` matches any held-out record)
  5. `owner_rejected` (`!owner_admitted`)
  6. `unsupported_field` (`!unsupported_fields.is_empty()` — never silently defaulted)
  7. `duplicate_content` (earlier admitted/eligible training record already claimed `computed_content_sha256`)
  8. `unknown_cost` (`costs.labeling_units.is_none()`)
  9. `admitted`
- In `strict_admission = true` mode, any crossed episode identity, renamed-parent leak, inherited/exposed holdout, or `!owner_validation_passed` fails closed with an error.

### R1.4 Owner-admitted count equivalence and local curation comparison
- Reports `owner_equivalence` comparing `owner_admitted_count` against `adapter_admitted_count` and `owner_admitted_flag_count`, with `exact_match: bool`.
- Runs a deterministic local curation comparison (`input-order` vs `domain-balanced` via `crate::compare`) over the exact imported cohort under `local_curation_budget_units`, explicitly stating import success and coverage differences do not establish learner improvement.
