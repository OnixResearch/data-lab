# Specification: Rollout-calibrated mechanical task chaining vs static task pools (`#15`)

## Schema and CLI
- Command: `data-lab compare-rollout-chaining [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.rollout-calibrated-chaining-input.v1`
- Output schema: `data-lab.rollout-calibrated-chaining.v1`

## Requirements

### R15.1 Default-off enforcement, non-gating pins, and split quarantine
- Rejects `default_off_enforced == false`, `live_rl_execution_enabled == true`, `author_claims_non_gating == false`, `no_unverified_speedup_targets == false`, or any task `declared_content_sha256` mismatch.
- Computes undirected transitive closure over `(task_id, family, content_key, parent_task_id)` and `held_out_families` before probing or chaining, conserving `total_tasks == held_out + cross_split_quarantined + unknown_cost_excluded + duplicate_excluded + eligible_train`.
- Enforces opt-in default-off behavior at runtime (`chaining_opt_in == false` produces `0` probes, `0` chains, and verdict `default_off_inactive`).

### R15.2 Rollout calibration and schema-compatible mechanical chaining
- Probes eligible training tasks using `probe_rollouts_per_atomic_task` rollouts and classifies them into `too_easy` (`> target_max_solve_rate_bps`), `in_target_band`, or `too_hard` (`< target_min_solve_rate_bps`).
- Mechanically chains unused schema-compatible (`prev.output_schema == next.input_schema`) `too_easy` tasks from distinct families into composite tasks (`min_chain_depth..=max_chain_depth`) whose composed solve rate (`prod(rates) - handoff_penalty`) lands inside `[target_min_solve_rate_bps, target_max_solve_rate_bps]`, and probes each formed composite with `probe_rollouts_per_composite_task` verification rollouts.

### R15.3 Strict matched rollout, labeling, and `#3` six-dimension budget accounting
- Charges every atomic and composite calibration probe rollout and probe labeling unit against `matched_total_rollout_budget` and `matched_total_label_budget_units`, computing `effective_band_rollout_yield_bps = in_band_train_rollouts * 10000 / actual_total_rollouts`.
- Preserves `#3` six-dimension costs (`unknown != 0`) and checks `definite_budget_exceeded` strictly before `inconclusive_incomplete_cost`.

### R15.4 Executable negative controls and held-out cohort evaluation
- Detects hidden calibration-budget cheating (`count_calibration_in_budget == false` or `reported_calibration_probe_rollouts < actual`) and disqualifies the arm (`disqualified_hidden_calibration_budget`).
- Captures uncalibrated over-chaining collapse (`collapsed_over_chained`) when `uncalibrated_random_chaining` forms composites falling below `target_min_solve_rate_bps`.
- Evaluates `>= 2` paired runs per held-out cohort (`composite_transfer`, `harder_generalization`, `retention_check`), gating paired deltas on exact `evaluated_set_sha256` equality and requiring retention preservation for `gain`.
