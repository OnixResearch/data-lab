# Data Lab self-play pretraining from zero data evaluation (`#10`)

Experiment `selfplay-zero-data-vs-fixed-corpus-v1` (`execution_mode`: `authored_contract_fixture`). Source status: `not_located_post_only_speculative_unverified` (non-gating). Split isolation verified against 2 disjoint external held-out cohorts. Human-curated baseline: `human-curated-fixed-corpus`.

## Generation funnel, `#3` costs, and collapse diagnostics

| Arm | Kind | Pre-Eval Cost | Exact All-6 | Usable Yield (bps) | Wasted Rollouts | Cost/Usable | Collapse | Peak Internal Win (bps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| human-curated-fixed-corpus | human_curated_fixed_corpus | 1180 | 1300 | 9000 | 20 | 6 | `healthy` | 0 |
| selfplay-zero-data-utm | selfplay_zero_data_utm | 1180 | 1300 | 1800 | 820 | 6 | `healthy` | 6100 |
| selfplay-synthetic-seed-curriculum | selfplay_synthetic_seed_curriculum | 1170 | 1290 | 5000 | 300 | 3 | `healthy` | 5600 |
| selfplay-collapsed-diagnostic | selfplay_collapsed_diagnostic | 1000 | 1120 | 500 | 760 | 25 | `collapsed` | 9800 |

## Disjoint external held-out cohort outcomes

| Arm | Cohort | Passed/Planned | Rate (bps) | Delta vs Human (bps) | Verdict |
| --- | --- | --- | --- | --- | --- |
| human-curated-fixed-corpus | algorithmic-heldout-fixed | 34/50 | 6800 | 0 | `inconclusive` |
| human-curated-fixed-corpus | structured-reasoning-heldout | 32/50 | 6400 | 0 | `inconclusive` |
| selfplay-zero-data-utm | algorithmic-heldout-fixed | 33/50 | 6600 | -200 | `inconclusive` |
| selfplay-zero-data-utm | structured-reasoning-heldout | 25/50 | 5000 | -1400 | `regression` |
| selfplay-synthetic-seed-curriculum | algorithmic-heldout-fixed | 37/50 | 7400 | 600 | `gain` |
| selfplay-synthetic-seed-curriculum | structured-reasoning-heldout | 31/50 | 6200 | -200 | `inconclusive` |
| selfplay-collapsed-diagnostic | algorithmic-heldout-fixed | 16/50 | 3200 | -3600 | `regression` |
| selfplay-collapsed-diagnostic | structured-reasoning-heldout | 14/50 | 2800 | -3600 | `regression` |

Scope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#10` generation-cost and collapse-detection harness offline in pure Rust. Zero-data UTM self-play claims are speculative post-only related work; no UTM pretraining or learner execution ran in Data Lab.
