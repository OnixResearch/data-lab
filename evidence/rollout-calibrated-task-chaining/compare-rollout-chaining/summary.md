# Rollout-calibrated mechanical task chaining vs static task pools (`#15`)

Experiment `rollout-calibrated-chaining-v1` (`mode = default_off_contract_fixture`, `default_off_enforced = true`, `live_rl_execution_enabled = false`, `author_claims_non_gating = true`, `split_isolation_verified = true`, `default_off_runtime_check_passed = true`).

Pool conservation: `17` total = `2` held-out + `1` cross-split quarantined + `1` unknown cost + `1` duplicate + `12` eligible train (`6` too-easy, `2` in-target-band, `4` too-hard).

| Arm | Kind | Chains (in-band/formed) | Trained in-band/total (bps) | Probe + Train = Total rollouts | Effective band rollout yield (bps) | Total label units | 6-dim cost (exact/floor) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static-unfiltered-pool | static_unfiltered_pool | 0/0 | 2/12 (1666) | 0 + 192 = 192 | 1666 | 68 | 328 | baseline |
| static-difficulty-filtered-no-chain | static_difficulty_filtered_no_chain | 0/0 | 2/2 (10000) | 120 + 32 = 152 | 2105 | 36 | 248 | inconclusive |
| uncalibrated-random-chaining-control | uncalibrated_random_chaining | 0/3 | 0/3 (0) | 0 + 48 = 48 | 0 | 68 | 192 | collapsed_over_chained |
| rollout-calibrated-chaining | rollout_calibrated_chaining | 3/3 | 5/5 (10000) | 144 + 80 = 224 | 3571 | 66 | 354 | gain |
| hidden-calibration-budget-control | hidden_calibration_budget_control | 3/3 | 5/5 (10000) | 144 + 80 = 224 | 3571 | 66 | 354 | disqualified_hidden_calibration_budget |

## Held-out cohort outcomes (paired runs & retention)

| Arm | Cohort | Role | Runs | Passed/Planned (bps) | Delta vs unfiltered (bps) | Delta vs filtered-no-chain (bps) | Exact eval set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| static-unfiltered-pool | heldout-composite-reasoning | composite_transfer | 2 | 10/24 (4166) | 0 | -834 | true |
| static-unfiltered-pool | heldout-harder-planning | harder_generalization | 2 | 9/24 (3750) | 0 | -833 | true |
| static-unfiltered-pool | heldout-atomic-retention | retention_check | 2 | 20/24 (8333) | 0 | 0 | true |
| static-difficulty-filtered-no-chain | heldout-composite-reasoning | composite_transfer | 2 | 12/24 (5000) | 834 | 0 | true |
| static-difficulty-filtered-no-chain | heldout-harder-planning | harder_generalization | 2 | 11/24 (4583) | 833 | 0 | true |
| static-difficulty-filtered-no-chain | heldout-atomic-retention | retention_check | 2 | 20/24 (8333) | 0 | 0 | true |
| uncalibrated-random-chaining-control | heldout-composite-reasoning | composite_transfer | 2 | 5/24 (2083) | -2083 | -2917 | true |
| uncalibrated-random-chaining-control | heldout-harder-planning | harder_generalization | 2 | 4/24 (1666) | -2084 | -2917 | true |
| uncalibrated-random-chaining-control | heldout-atomic-retention | retention_check | 2 | 11/24 (4583) | -3750 | -3750 | true |
| rollout-calibrated-chaining | heldout-composite-reasoning | composite_transfer | 2 | 18/24 (7500) | 3334 | 2500 | true |
| rollout-calibrated-chaining | heldout-harder-planning | harder_generalization | 2 | 16/24 (6666) | 2916 | 2083 | true |
| rollout-calibrated-chaining | heldout-atomic-retention | retention_check | 2 | 20/24 (8333) | 0 | 0 | true |
| hidden-calibration-budget-control | heldout-composite-reasoning | composite_transfer | 2 | 18/24 (7500) | 3334 | 2500 | true |
| hidden-calibration-budget-control | heldout-harder-planning | harder_generalization | 2 | 16/24 (6666) | 2916 | 2083 | true |
| hidden-calibration-budget-control | heldout-atomic-retention | retention_check | 2 | 20/24 (8333) | 0 | 0 | true |

Every calibration probe rollout and labeling unit is charged directly against the shared matched budgets. Unverified author claims from `@ibragim_bad` / `@radixark` remain strictly non-gating.
