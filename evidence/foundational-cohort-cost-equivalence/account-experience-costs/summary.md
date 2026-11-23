# Data Lab bounded experience cost accounting report

Experiment `experience-cost-accounting-v1` (source demand `rsi-lab-a667d4e8-demand-v1`, cost contract `data-lab-6dim-cost-contract-v1`).
Pinned adapter: source `OnixResearch/rsi-lab` @ `a667d4e89f82a0af880b218bee5380abbc8aaf9e` | backend `local-stub-no-paid-provider` | label contract `rsi-lab-binary-verifier-and-rulebook-v1` | instrument `data-lab-deterministic-ledger-v1` | unit `authored_micro_units_not_currency`.
Shared-resource lease deduplication: `2` raw leases across `1` resource kind(s), `2400` ms raw -> `1800` ms deduplicated (`600` ms overlapping timer prevented from double-counting; deduplicated known cost `3600`; unknown lease cost `false`).

## Arm comparison (selection-budget debit vs full-funnel experiment cost)

| Arm | Attempted -> Accepted | Discarded/Failed | Selection debit/ceiling | Known total cost | Exact total cost | Cost/accepted | Coverage (bps) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input-order-costed | 7 -> 5 -> 5 -> 3 -> 3 -> 2 | 5 | 8/8 | 460 | 460 | 230 | 10000 | `complete_comparable` |
| domain-balanced-costed | 4 -> 4 -> 4 -> 3 -> 3 -> 3 | 1 | 8/8 | 421 | 421 | 140 | 10000 | `complete_comparable` |
| incomplete-cost-arm | 2 -> 2 -> 2 -> 1 -> 1 -> 1 | 1 | 4/8 | 100 | unknown | incomplete_unknown_cost | 7500 | `qualified_inconclusive_incomplete_cost` |

## Per-dimension cost breakdown (unknown != 0)

### Arm `input-order-costed` (`input-order`)

| Dimension | Known sum | Exact total | Discarded-work sum | Measured/Derived/Est/Unknown | Cost/accepted |
| --- | --- | --- | --- | --- | --- |
| acquisition | 30 | 30 | 25 | 7/0/0/0 | 15 |
| generation | 175 | 175 | 115 | 7/0/0/0 | 87 |
| labeling | 100 | 100 | 60 | 7/0/0/0 | 50 |
| filtering | 45 | 45 | 25 | 2/5/0/0 | 22 |
| training | 80 | 80 | 0 | 5/0/2/0 | 40 |
| evaluation | 30 | 30 | 0 | 7/0/0/0 | 15 |

### Arm `domain-balanced-costed` (`two-stage-rulebook-balanced`)

- Amortized rule-authoring labeling cost (kept separate from selection-budget debit): total `60` | per-checked-item `15` | status `derived`

| Dimension | Known sum | Exact total | Discarded-work sum | Measured/Derived/Est/Unknown | Cost/accepted |
| --- | --- | --- | --- | --- | --- |
| acquisition | 20 | 20 | 5 | 4/0/0/0 | 6 |
| generation | 108 | 108 | 24 | 4/0/0/0 | 36 |
| labeling | 48 | 48 | 12 | 4/0/0/0 | 16 |
| filtering | 35 | 35 | 5 | 0/4/0/0 | 11 |
| training | 105 | 105 | 0 | 1/0/3/0 | 35 |
| evaluation | 45 | 45 | 0 | 4/0/0/0 | 15 |

### Arm `incomplete-cost-arm` (`uninstrumented-comparison-arm`)

| Dimension | Known sum | Exact total | Discarded-work sum | Measured/Derived/Est/Unknown | Cost/accepted |
| --- | --- | --- | --- | --- | --- |
| acquisition | 10 | 10 | 5 | 2/0/0/0 | 10 |
| generation | 0 | unknown | 0 | 0/0/0/2 | incomplete_unknown_cost |
| labeling | 20 | unknown | 20 | 1/0/0/1 | incomplete_unknown_cost |
| filtering | 15 | 15 | 5 | 0/2/0/0 | 15 |
| training | 40 | 40 | 0 | 1/0/1/0 | 40 |
| evaluation | 15 | 15 | 0 | 2/0/0/0 | 15 |

Scope note: Selection-budget debits are kept strictly separate from total experiment costs. Failed generation, interrupted attempts, rejected labels, duplicate outputs, retries, and unknown-cost rows are preserved in full. Unknown cost (`null`) is never coerced to `0`, and incomplete-cost arms remain `qualified_inconclusive_incomplete_cost`. No paid external provider run occurred. Empty `COMPLETE` confirms artifact publication only.
