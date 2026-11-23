# Specification: Source-grounded repository-history survey comparison (`#7`)

## Schema and CLI
- Command: `data-lab compare-repo-survey [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.repo-history-survey-input.v1`
- Output schema: `data-lab.repo-history-survey.v1`

## Requirements

### R7.1 Frozen commits, verified SHA-256 content hashes, and split isolation
- Freezes `30..=100` public commits from 1–2 repositories at exact pinned revisions with parent commit IDs, declared source window, optional explicitly attributed linked public issues/discussions, missing/deleted context markers, and raw diff/context payload whose computed FIPS 180-4 SHA-256 matches `content_sha256`.
- Enforces transitive closure across `change_family`, `parent_commit`, `content_sha256`, and `linked_discussion_id` plus chronological ordering between `taxonomy_dev` and `held_out_eval` splits; flags or rejects cross-split contamination and records cohort version identity (`cohort_version`, `repo_snapshot_revision`).

### R7.2 Maintainer question schema, evidence-layer separation, and default-off SSR
- Captures `changed_subsystem`, `observable_change_type`, `claimed_motivation`, `motivation_evidence_status`, and `uncertainty_level`.
- Explicitly separates `diff_established`, `author_claimed`, and `model_inferred` statements and supports `unknown`, `not_applicable`, and `conflicting_evidence` without forced choice.
- Supports optional default-off Semantic Similarity Rating (`ssr_enabled == false` on default path, referencing `arXiv:2510.08338v3` / `pymc-labs/semantic-similarity-rating @ 86dcd259`); if an auxiliary arm enables SSR, it preserves the full Likert probability distribution (`sum == 10_000` bps) while keeping evidence citations, `unknown`, and `conflicting_evidence` from the survey schema.

### R7.3 Untrusted data boundary, span citation verification, and failure accounting
- Treats commits, comments, and discussions as untrusted data (`read_only_no_write_or_tool_authority`); source text cannot alter question schema, evidence scope, permissions, or output contract.
- Requires every substantive label to cite exact `(commit_sha, file_path, span_id)` present in that commit's allowed evidence spans.
- Classifies unsupported evidence links, invented causal claims, prompt-injection compliance, forced-choice erased abstentions, invalid outputs, API failures, timeouts, and exhausted retries as explicit failures/outcomes without silently skipping or retrying until nonempty.
- Enforces finite `max_retries_per_commit` and `max_output_bytes` and preserves every planned example and attempt.

### R7.4 Quality-vs-coverage, reviewer correction time, costs, and review-only export
- Reports label agreement, precision/recall (bps), evidence-support rate, abstention/disagreement coverage, unsupported-claim rate, selective accuracy vs all-example accuracy (quality-vs-coverage), reviewer correction seconds, and complete call/token/currency costs with identified `price_basis` and `unknown != 0`.
- Reports per-field utility indicating where deterministic path/rule baselines suffice vs where the pinned model survey adds measured utility, and marks all exports as review-only (no automatic promotion to Mneme/memory authority).
