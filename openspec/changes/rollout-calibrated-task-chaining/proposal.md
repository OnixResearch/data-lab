# Rollout-calibrated mechanical task chaining vs static task pools (`#15`)

## Why

In post-RL training on already capable models, many tasks in a static pool become saturated (`too_easy`, solve rate above the informative gradient band) while others remain unsolved (`too_hard`), causing static unfiltered selection to spend most training rollouts on low-signal examples. Simply filtering out `too_easy` and `too_hard` tasks without synthesis/composition preserves signal per retained task, but leaves too few distinct in-band tasks. A bookmark triage proposal (`@ibragim_bad`, `2026-11-18`) suggests probing tasks with rollouts to calibrate them into a target solve-rate band and mechanically chaining `too_easy` tasks into composite multi-step tasks whose difficulty lands in the target band—but any comparison against static task pools is misleading unless calibration probe rollouts and composite verification probes are explicitly charged against the same matched total rollout and labeling budgets.

## Hypothesis

Comparing default-off `rollout_calibrated_chaining` against `static_unfiltered_pool`, `static_difficulty_filtered_no_chain`, `uncalibrated_random_chaining` (over-chaining collapse control), and `hidden_calibration_budget_control` (budget-cheating control) over one frozen SHA-256-verified task pool under strictly matched total rollout, labeling, and `#3` six-dimension budgets demonstrates that:

1. Charging every atomic and composite calibration probe rollout and labeling unit directly against the shared matched budgets (`actual_calibration_probe_rollouts + actual_train_rollouts <= matched_total_rollout_budget`) exposes the true cost-adjusted effective rollout yield (`in_band_train_rollouts / actual_total_rollouts`) without hidden free rollouts.
2. Mechanical schema-compatible chaining of calibrated `too_easy` tasks produces composite tasks whose solve rate lands inside `[target_min_solve_rate_bps, target_max_solve_rate_bps]` (`2500..=7500` bps), increasing in-band training diversity and held-out composite/harder cohort pass rates while preserving atomic-skill retention—whereas uncalibrated random chaining collapses into `too_hard` over-chained composites (`collapsed_over_chained`) and hidden-probe accounting fails closed (`disqualified_hidden_calibration_budget`).

## Common eligibility gate, changed factor, and held-constant budgets

- **Common pre-policy gate (shared across all arms)**:
  1. Strict default-off & non-gating validation (`default_off_enforced = true`, `live_rl_execution_enabled = false`, `author_claims_non_gating = true`, `no_unverified_speedup_targets = true`) plus FIPS 180-4 SHA-256 digest verification on every task payload.
  2. Undirected transitive split-lineage closure over `(task_id, family, content_key, parent_task_id)` and `held_out_families`, quarantining any training task connected to `validation`, `test`, or `lockbox` (`held_out`, `cross_split_lineage`) before probing or chaining.
  3. Unknown-cost exclusion (`label_cost_units == null`, never coerced to `0`) and exact `content_key` deduplication (`duplicate_excluded`).
- **Changed factor**: Task calibration and mechanical chaining policy (`static_unfiltered_pool` vs `static_difficulty_filtered_no_chain` vs `uncalibrated_random_chaining` vs `rollout_calibrated_chaining` vs `hidden_calibration_budget_control`), keeping `rollout_calibrated_chaining` strictly opt-in (`chaining_opt_in = true`) and default-off (`chaining_opt_in = false` yields `default_off_inactive` with `0` probes and `0` chains).
- **Held-constant budgets**: All arms share one identical frozen task pool, identical calibration band and probe counts (`10` atomic / `8` composite probe rollouts), identical paired held-out cohorts (`>= 2` paired runs per cohort, pinned `evaluated_set_sha256`), and matched `matched_total_rollout_budget`, `matched_total_label_budget_units`, and `matched_total_six_dim_cost_budget_units` (`#3` 6-dimension costs with `unknown != 0` and definite budget overflow checked before incomplete cost).

## Metric populations

1. **Task pool conservation (pure Data Lab core)**: `total_tasks == held_out + cross_split_quarantined + unknown_cost_excluded + duplicate_excluded + eligible_train`, partitioning eligible train tasks into `too_easy`, `in_target_band`, and `too_hard`.
2. **Rollout, chaining, and budget accounting (intermediate metrics)**: `atomic_tasks_probed`, `composite_tasks_probed`, `chains_formed`, `chains_in_target_band`, `over_chained_too_hard_count`, `in_target_band_rate_bps`, `actual_calibration_probe_rollouts + actual_train_rollouts = actual_total_rollouts`, `effective_band_rollout_yield_bps`, `actual_calibration_label_units + actual_train_label_units = actual_total_label_units`, `#3` six-dimension cost floor/exact total, `hidden_calibration_detected`, and `definite_budget_exceeded`.
3. **Independently checked held-out cohort outcomes (separate from intermediate yield)**: Paired forward/counterbalanced runs over `heldout-composite-reasoning`, `heldout-harder-planning`, and `heldout-atomic-retention`, gated on `exact_same_eval_set == true` and complete outcomes (`passed + failed + timeouts + unverified_unknown + missing == planned`), plus `rollouts_per_transfer_pass_milli` and `label_units_per_transfer_pass_milli`.

## Change

1. Add pure deterministic core module `src/rollout_calibrated_chaining.rs` implementing schema `data-lab.rollout-calibrated-chaining-input.v1` -> `data-lab.rollout-calibrated-chaining.v1`.
2. Add built-in default-off fixture `rollout_calibrated_chaining_v1()` in `src/fixture_batch4.rs` (re-exported via `src/fixture.rs`) without touching any existing fixture or default curation policy.
3. Wire `data-lab compare-rollout-chaining [--input FILE] --out NEW_DIRECTORY` into `src/lib.rs` and `src/main.rs`.
4. Add unit, integration, negative-control, and CLI repeatability/round-trip tests (`tests/rollout_calibrated_chaining.rs`, `tests/cli.rs`), update `README.md`, `docs/source-review.md`, and `openspec/README.md`, and publish verified evidence under `evidence/rollout-calibrated-task-chaining/`.

## Scope and limits

- Pure deterministic Rust (`unsafe_code = "forbid"`, zero new crates; `Cargo.toml`, `Cargo.lock`, `flake.nix`, and `flake.lock` untouched).
- Built-in fixture is tagged `default_off_contract_fixture` (`live_rl_execution_enabled = false`); no live RL learner, LLM inference, or network fetch executes in Data Lab.
- Pinned X posts (`@ibragim_bad`, `@radixark`) are unverified proposal references and strictly non-gating; empty `COMPLETE` markers confirm artifact publication only.
