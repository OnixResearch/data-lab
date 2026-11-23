# Specification: STAR RT-J related work and default-off RelBench in-context comparison (`#11`)

## Schema and CLI
- Command: `data-lab compare-relational-incontext [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.star-rtj-comparison-input.v1`
- Output schema: `data-lab.star-rtj-comparison.v1`

## Requirements

### R11.1 Default-off execution guard and non-gating upstream claim framing
- Declares `execution_enabled: bool` which MUST be `false` in the built-in default fixture (`default_off_contract_fixture`); no model download, dataset import, or external adapter executes in Data Lab.
- Rejects any input that sets `upstream_claims_used_as_targets == true` — upstream claims (86M-parameter RT-J, THE JOIN 639 databases / 6,023 LLM-generated tasks, "~10x fewer examples", RelBench leaderboard figures) are logged strictly as unverified related work.

### R11.2 Pre-score pinning and THE JOIN / RelBench lineage manifest
- Requires `pinned_before_scoring == true` and non-empty pre-score pins for `model_id`, `model_revision`, `code_repo`, `code_revision`, `tokenizer_or_text_encoder_id`, `tokenizer_revision`, `dataset_name`, `dataset_snapshot_revision`, `dataset_manifest_sha256` (valid 64-hex SHA-256), `context_limit_tokens`, and `retrieval_context_policy_id`.
- Records THE JOIN / RelBench lineage manifest with `source_revision`, `database_count`, `table_count`, `total_row_count`, task list, and explicit `label_provenance` (`independently_verified` vs `llm_generated_unverified`), clearly calling out LLM-curated labels as generated rather than independently checked.
- Verifies zero overlap between in-context demonstration entity/content hashes and held-out split targets.

### R11.3 Matched example-budget grid and identical labeled example sets
- Freezes a strictly increasing `example_budget_grid` (e.g. `[8, 32, 128]`).
- Compares at least one pinned relational in-context arm (`rt-j-incontext` or `rt-plurel-incontext`) against at least one flattened-table baseline (`flattened-table-baseline`) at every budget point.
- Verifies that at each budget point both arms consume the exact same `example_budget` and identical `example_set_sha256` (same labeled examples).

### R11.4 Complete-population task reporting
- Reports every frozen task at every budget point into mutually exclusive dispositions: `evaluated`, `failure`, `abstention`, and `unsupported_schema`, verifying `total_tasks == evaluated + failure + abstention + unsupported_schema`.
- Reports task coverage alongside integer metric scores/errors (in bps) with complete denominators; skipping failed or unsupported-schema tasks cannot produce an unqualified improvement claim.
