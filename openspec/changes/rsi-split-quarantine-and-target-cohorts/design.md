# Design

## Pure core vs imperative shell

Keep all parsing, schema validation, transitive closure, disposition precedence, cost aggregation, cohort comparison, and invariant checking in pure deterministic Rust modules under `src/` with zero external dependencies (`Cargo.toml` remains `[dependencies]` empty, `unsafe_code = "forbid"`):

- `src/json.rs`: Bounded pure-Rust JSON parser (max 524,288 input bytes, max nesting depth 32, max 32,768 nodes, duplicate object keys rejected, unescaped control characters rejected, non-negative exact `u64` integers, `O(N)` string scanning) and deterministic JSON string/value escaping helpers.
- `src/rsi_splits.rs`: `RsiSplitManifest`, `RsiSplitRow`, `RsiSplit` (`train`, `val`, `lockbox`, `excluded`), `ContentKeyKind` (`administrative_metadata`, `cryptographic_hash`), `SplitRowCost`, `SplitDisposition`, `parse_rsi_split_manifest_json`, `validate_rsi_split_manifest`, and `audit_rsi_splits`.
- `src/cohorts.rs`: `TargetCohortSpec`, `TargetProvenance` (`oracle_distilled`, `outcome_only_binary`), `OracleUsage`, `CostBreakdown` (6 separate `Option<u64>` categories), `ExperienceAttempt`, `AttemptOutcome`, `HeldOutCohortOutcome`, `OutcomeSourceStatus`, `parse_target_cohort_spec_json`, `validate_target_cohort_spec`, and `compare_target_cohorts`.
- `src/fixture.rs`: Preserve `curation()` unchanged; add `rsi_splits_beyond_rules_r1()` (grounded in `rsi-lab @ 8948b339cef809ab329aa8d6fe97968ffa9f9678`) and `target_cohort_comparison_beyond_rules_r1()`.
- `src/main.rs`: Imperative shell supporting:
  - `data-lab benchmark --out NEW_DIRECTORY` (byte-identical to bootstrap)
  - `data-lab audit-rsi-splits [--manifest FILE] --out NEW_DIRECTORY`
  - `data-lab compare-target-cohorts [--input FILE] --out NEW_DIRECTORY`
  - All commands publish `inputs.json`, `results.json`, `summary.md`, and empty `COMPLETE` last to a newly created directory whose parent already exists. External input files are size-checked before reading.

## Transitive split quarantine (`audit-rsi-splits`)

1. **Bounds**: 1..=1024 rows; unique `row_id`; bounded non-empty strings (`1..=128` UTF-8 bytes); optional `lineage_group` bounded `1..=128` bytes; cost fields `Option<u64>` each `<= 1_000_000`; rows declaring `content_key_kind: cryptographic_hash` must carry a 64-character lowercase ASCII hex digest.
2. **Transitive closure**: Build undirected connected components over all rows where two rows are adjacent if they share:
   - equal `scenario_id`, OR
   - equal `seed`, OR
   - equal `content_key`, OR
   - equal `Some(lineage_group)`.
   Note that `family` (e.g. `nontrivial_local_vs_remote`, `harbor_shape`) is stratification metadata and NOT a closure edge, because distinct fresh scenarios in the same task family legitimately span `train`, `val`, and `lockbox`.
3. **Taint propagation**: Any component containing at least one non-`train` row (`val`, `lockbox`, or `excluded`) is tainted. Record the sorted set of protected splits present in each component (`tainted_by_splits`).
4. **Mutually exclusive primary-reason precedence**:
   - Non-train rows: `held_out_val` (`val`), `held_out_lockbox` (`lockbox`), `excluded_prior` (`excluded`).
   - Train rows, in strict order:
     1. `exact_id_collision`: `scenario_id` directly matches any protected (`val`, `lockbox`, `excluded`) row.
     2. `content_key_leak`: `content_key` directly matches any protected row.
     3. `lineage_component_leak`: row belongs to a tainted connected component (e.g., direct `seed` or `lineage_group` overlap, or transitive >=2-hop bridge to a protected row).
     4. `unknown_cost`: row is untainted, and at least one of `generation_units`, `labeling_units`, `filtering_units` is `None`. Explicit `Some(0)` is known and allowed.
     5. `duplicate`: row is untainted and known-cost, and an earlier eligible training row already claimed the same `scenario_id` or `content_key`. Records `duplicate_of` pointing to the canonical `row_id`.
     6. `eligible`: untainted, all costs known, and first canonical training representative for its `scenario_id` and `content_key`.
5. **Receipt honesty**: Emit `key_classification` explicitly listing administrative metadata fields (`scenario_id`, `family`, `seed`, `lineage_group`, `pool_label`) vs cryptographic content-hash fields (`content_key` when `content_key_kind == cryptographic_hash`), with row counts for each kind and an explicit note that Data Lab verifies digest format/matching rather than re-hashing raw episode bytes.

## Target-provenance cohort comparison (`compare-target-cohorts`)

1. **Bounds & structural invariants**:
   - Exactly two arms with distinct target provenances: one `oracle_distilled` and one `outcome_only_binary`.
   - `outcome_only_binary` provenance invariant: `rules_choice_calls == 0`, `plan_exec_weights_used == 0`, and `teacher_calls == 0`; any non-zero oracle call fails validation.
   - `oracle_distilled` provenance invariant: at least one of `rules_choice_calls`, `plan_exec_weights_used`, or `teacher_calls` must be `> 0`.
   - 1..=256 attempts per arm, unique `attempt_id` within arm, bounded strings (`1..=128` bytes), cost fields `<= 1_000_000`, `aggregate_budget_units <= 10_000_000`.
   - At least 2 distinct held-out cohorts (`2..=32`) per arm; both arms must have the exact same cohort IDs, families, splits (`val` or `lockbox` only, never `train`), and bounded `evaluated_episodes` denominators (`1..=1_000_000`).
   - For each cohort: `passed_episodes + failed_episodes + errored_episodes == evaluated_episodes`, `baseline_passed_episodes <= evaluated_episodes`, `solo_regression_episodes <= evaluated_episodes`.
   - If `source_status == imported_owner_receipt`, `receipt_sha256` must be a valid 64-char lowercase hex SHA-256; if `authored_fixture_illustrative`, `receipt_sha256` must be `None`.
   - Selected attempts must have all 6 cost categories known (`Some(_)`); any attempt with an unknown cost category cannot be marked `selected` (validation rejects inconsistent inputs!).
2. **Matched 6-category cost accounting**:
   - Aggregate `acquisition_units`, `generation_units`, `labeling_units`, `filtering_units`, `training_units`, `evaluation_units` separately for:
     - `selected_work_costs` (selected attempts)
     - `excluded_and_unsuccessful_work_costs` (rejected, unsuccessful, quarantined, duplicate, unknown-cost, budget-excluded attempts)
     - `all_work_costs` (full attempt population)
   - Track `known_sum_units`, `exact_total_units: Option<u64>` (`None` if ANY category or attempt has `None`), and `unknown_cost_attempts`.
   - Compare each arm's realized cost against the shared `aggregate_budget_units` without ever treating unknown cost as zero: report `budget_compliance` (`within_budget`, `exceeds_budget`, `unverifiable_unknown_cost`) for both selected work and all work; `selected_budget_matched` is `true` only when both arms are `within_budget` AND `selected_unmatched_remainder_units == 0`.
3. **Separated metrics**:
   - `curation_metrics` (explicitly marked `non_outcome_intermediate`): exact numerator/denominator pairs (`selected / total`, `selected / eligible`, `eligible / total`, `duplicate / (eligible + duplicate)`, `selected_families / eligible_families`) and full disposition counts summing to `total_attempts`.
   - `held_out_outcomes` (explicitly marked `independently_checked_task_outcomes`): per-cohort and aggregate `passed / evaluated`, `failed`, `errored`, `solo_regressions`, integer basis-point rates (`0..=10000` bps for deterministic cross-platform rendering), delta vs baseline, and arm-to-arm comparison (`outcome_only_binary - oracle_distilled`) per cohort and overall.
