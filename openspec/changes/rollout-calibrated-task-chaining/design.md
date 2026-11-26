# Design

## Pure core vs imperative shell

All JSON parsing, schema/bounds validation, FIPS 180-4 SHA-256 task/composite digest verification, undirected transitive split quarantine, solve-rate band classification, deterministic schema-compatible DFS chaining, matched rollout/labeling/`#3` 6-dimension budget accounting, executable negative-control checks, paired held-out cohort aggregation, and report formatting live in `src/rollout_calibrated_chaining.rs` (`unsafe_code = "forbid"`, zero floats, zero external dependencies). The built-in fixture lives in `src/fixture_batch4.rs` and is re-exported through `src/fixture.rs`. `src/main.rs` adds only CLI dispatch for `compare-rollout-chaining [--input FILE] --out NEW_DIRECTORY`, reusing `read_bounded_utf8` and `publish_artifacts`.

## Pinned source references (non-gating proposal only)

- X post (`@ibragim_bad`, 2026-11-18): `https://x.com/ibragim_bad/status/2123170114749026737`
- Diagram ref: `https://x.com/ibragim_bad/status/2123170114749026737/photo/1`
- Related post (`@radixark`): `https://twitter.com/radixark/status/2123115052127633536`
- Triage status: Proposal only (`2026-11-23` X bookmarks triage); no author speedup or benchmark claim is imported as a Data Lab acceptance target.

## Key invariants

1. **Default-off enforcement (`#15`)**: Spec validation rejects `default_off_enforced == false` or `live_rl_execution_enabled == true`. Existing `benchmark` and all 17 prior CLI commands are untouched. Every evaluation additionally executes a runtime default-off check verifying `RolloutCalibratedChaining` with `chaining_opt_in = false` executes `0` calibration probes and forms `0` chains (`default_off_inactive`).
2. **Strict matched rollout + labeling + `#3` 6-dimension budget accounting**: Every atomic calibration probe rollout (`10`/task) and composite verification probe rollout (`8`/composite) plus probe labeling units are charged directly against `matched_total_rollout_budget` (`240`) and `matched_total_label_budget_units` (`80`). Definite overflow on rollouts, labels, or `#3` known 6-dimension cost floor triggers `inconclusive_budget_exceeded` BEFORE `inconclusive_incomplete_cost` (`unknown != 0`).
3. **Executable negative controls**:
   - *Hidden calibration-budget cheating*: Any arm setting `count_calibration_in_budget = false` or reporting fewer calibration probe rollouts than actually executed is flagged (`hidden_calibration_detected = true`) and receives `disqualified_hidden_calibration_budget`.
   - *Uncalibrated over-chaining collapse*: `uncalibrated_random_chaining` mechanically chains eligible tasks without solve-rate calibration, collapsing composite solve rates below `target_min_solve_rate_bps` (`0/3` chains in target band) and receiving `collapsed_over_chained`.
   - *Split quarantine & SHA-256 verification*: Transitive closure over `(task_id, family, content_key, parent_task_id)` and `held_out_families` quarantines held-out-linked tasks before probing or chaining; tampered SHA-256 digests fail validation.
4. **Exact evaluated-set gating & retention check**: Paired deltas vs `static_unfiltered_pool` and `static_difficulty_filtered_no_chain` are gated to `None` unless `evaluated_set_sha256` matches the cohort pin on both arms (`>= 2` paired runs per cohort). A `Gain` verdict requires meeting `min_heldout_gain_bps` across transfer/generalization cohorts AND preserving `heldout-atomic-retention` within `max_retention_drop_bps`.
