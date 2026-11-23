# Retained and replayed experience policy comparison requirements

## Requirement: explicit owner provenance and correction-lineage modeling

The core SHALL model retained and replayed experience rows with explicit provenance (`self_supervised`, `mined`, `replay`), pinned corpus/memory-policy/learner/checker revisions, and correction/retraction events referencing `memory-lab @ 0b1a557a` and `rsi-lab @ a667d4e8` without copying their runtimes. Rows declaring `self_supervised` provenance SHALL require `label_source == "self-supervised"`. Paired original/changed-policy records SHALL declare disjoint non-empty `changed_fields` and `unchanged_fields`, distinct effective dates, and `held_out_decision_key_external == true`.

### Scenario: invalid self-supervised label source rejected

Given a row with `provenance: "self_supervised"` and `label_source: "teacher_override"`, validation SHALL fail with an explicit error and publish no artifacts.

### Scenario: held-out decision key leaked into learner view rejected

Given a `changed_policy_pairs` entry with `held_out_decision_key_external: false`, validation SHALL fail before policy execution.

## Requirement: delayed correction, transitive retraction, and resurrection blocking

The core SHALL evaluate delayed `retract_with_erratum` and `supersede` events arriving after initial row admission, propagating retraction transitively through `parent_ids` and blocking duplicate-receipt resurrection sharing `content_key` with a directly retracted row. Under `retraction-aware-balanced-replay`, zero retracted, transitively retracted, superseded, or unverified rows SHALL be selected or replayed (`retracted_experience_leakage_rate == 0`, `stale_label_leakage_rate == 0`). Under uncorrected baselines (`naive-fifo-replay`, `uncorrected-priority-replay`), any leaked retracted or superseded row SHALL remain explicitly flagged with its `lineage_status`, `retracted_source_ids`, `erratum_status`, and `superseded_by` metadata and SHALL NEVER be silently presented as a clean current label.

### Scenario: adversarial resurrected retracted experience blocked

Given a directly retracted row and a later duplicate receipt carrying the same `content_key` (or a derived child referencing it in `parent_ids`), `retraction-aware-balanced-replay` SHALL assign `transitively_retracted` and admit zero copies of the retracted content.

### Scenario: cross-split paraphrase lineage quarantined before selection

Given a high-priority training row sharing `lineage_group`, `content_key`, `parent_ids`, or `supersedes_ids` (directly or transitively) with a `validation`, `test`, or `lockbox` row, ALL policies SHALL assign `cross_split_lineage` before selection.

## Requirement: strictly matched separate storage, labeling, and training budgets

The core SHALL enforce `storage_budget_units`, `labeling_budget_units`, and `training_budget_units` as three separate non-fungible ceilings. A candidate row exceeding the remaining budget in ANY single category SHALL NOT be selected (`over_budget`). Unknown (`null`) cost SHALL NEVER be coerced to `0`: rows missing any of `storage_units`, `labeling_units`, or `training_units` SHALL receive `unknown_cost`, while explicit `0` SHALL remain eligible. Full-stream cost accounting SHALL preserve acquisition, storage, labeling, training, and evaluation costs for retracted, superseded, expired, duplicate, interrupted, and unknown-cost rows, setting `exact_total_units: null` whenever any category is unknown.

### Scenario: single-category budget overflow prevented

Given remaining budgets `(storage=10, labeling=10, training=4)` and a candidate with cost `(storage=5, labeling=5, training=8)`, no policy SHALL select that candidate even though total scalar sum `18 <= 24`.

### Scenario: interrupted conversion never invents admitted rows

Given a row with `conversion_complete: false`, every policy SHALL assign `interrupted_conversion` and SHALL NOT admit or count it as retained or replayed.

## Requirement: complete row preservation and separated outcome reporting

Every input row SHALL appear in each policy's result with one mutually exclusive primary disposition (`held_out`, `cross_split_lineage`, `interrupted_conversion`, `expired`, `unknown_cost`, `retracted`, `transitively_retracted`, `superseded`, `unverified_label`, `duplicate`, `over_budget`, `retained`, `replayed`) summing exactly to `total_rows`. Intermediate selection/leakage metrics, memory-owner retrieval metrics, and independently checked learner task outcomes across distinct cohorts (`forward_new_task`, `past_retained_capability`, `changed_policy_current`, `changed_policy_stale_control`, `changed_policy_shuffled_control`, `changed_policy_unchanged_control`, `rare_boundary_multi_issue`) SHALL be emitted in separate sections with explicit `gain`, `regression`, and `inconclusive` classifications.

## Requirement: deterministic fresh-directory CLI publication

The CLI `data-lab compare-replay-policies [--input FILE] --out NEW_DIRECTORY` SHALL parse bounded JSON inputs, reject malformed/oversized inputs without creating the output directory, refuse to overwrite existing directories, and publish `inputs.json`, `results.json`, `summary.md`, and an empty `COMPLETE` marker last, with byte-identical output across repeated runs.
