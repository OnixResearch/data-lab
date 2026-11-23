# Data Lab drifting dataset distillation evaluation (`#8`)

Experiment `drifting-distillation-vs-selection-v1` (`execution_mode`: `authored_contract_fixture`). Source records: 14 (10 eligible train, 2 quarantined train, 2 held-out; 10240 eligible bytes). Split isolation verified (zero held-out leakage into selection or drifting target statistics). Selection baseline: `selection-domain-balanced`.

## Intermediate coverage, budgets, and failures (non-acceptance)

| Arm | Kind | Compute | Storage (B) | Coverage (bps) | Drift Gap (bps) | Synth Fails (Div/Coll/NaN) | Budget OK |
| --- | --- | --- | --- | --- | --- | --- | --- |
| selection-input-order | selection_input_order | 900 | 4096 | 5000 | 2850 | 0/0/0 | true |
| selection-domain-balanced | selection_domain_balanced | 960 | 4096 | 10000 | 1450 | 0/0/0 | true |
| distillation-drifting-synthetic | distillation_drifting_synthetic | 980 | 2048 | 10000 | 420 | 0/0/0 | true |
| distillation-incomplete-cost-diagnostic | distillation_diagnostic_incomplete_cost | >=430 (unknown) | 2048 | 10000 | 380 | 1/1/0 | false |

## Independently checked held-out cohort outcomes

| Arm | Cohort | Regime | Passed/Planned | Rate (bps) | Delta vs Baseline (bps) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| selection-input-order | matched-arch-indist-heldout | in_distribution_matched_backbone | 30/50 | 6000 | -800 | `regression` |
| selection-input-order | cross-arch-shift-heldout | cross_architecture_domain_shift | 26/50 | 5200 | -1200 | `regression` |
| selection-domain-balanced | matched-arch-indist-heldout | in_distribution_matched_backbone | 34/50 | 6800 | 0 | `inconclusive` |
| selection-domain-balanced | cross-arch-shift-heldout | cross_architecture_domain_shift | 32/50 | 6400 | 0 | `inconclusive` |
| distillation-drifting-synthetic | matched-arch-indist-heldout | in_distribution_matched_backbone | 38/50 | 7600 | 800 | `gain` |
| distillation-drifting-synthetic | cross-arch-shift-heldout | cross_architecture_domain_shift | 27/50 | 5400 | -1000 | `regression` |
| distillation-incomplete-cost-diagnostic | matched-arch-indist-heldout | in_distribution_matched_backbone | 40/50 | 8000 | 1200 | `inconclusive_incomplete_cost` |
| distillation-incomplete-cost-diagnostic | cross-arch-shift-heldout | cross_architecture_domain_shift | 30/50 | 6000 | -400 | `inconclusive_incomplete_cost` |

Scope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#8` synthesized-vs-selected contract offline in pure Rust. Upstream ImageNet/10-images-per-class claims are logged as unverified non-gating related work; no GPU distillation or image-classification training ran in Data Lab.
