# Data Lab multi-cohort learner/domain curation comparison

Experiment `multi-cohort-curation-v1` across `3` distinct `(learner, domain)` cohorts (frozen demand `54e2c44e4d9db14574eda2491905cfbb416672087b6d5365e099a1872a00c9d8`, lineage `35055c40fe845fbb6c9b118b1e867790aeb5735105d53b01a2a5d8aadd569da4`).
Preregistered thresholds: min practical gain `500 bps`, max regression `500 bps`, min positive runs `2`, min known cost coverage `10000 bps`.

## Cohort `cohort-rsi-comm-within-domain` — learner `rwkv-clm-stage-d-4b` / domain `multi_agent_comm_routing` (`within_domain`)

Owner `OnixResearch/rsi-lab` @ `a667d4e89f82a0af880b218bee5380abbc8aaf9e` | model `rwkv-stage-d-actor-r1` | toolchain `rust-1.85.1-python-3.12` | checker `rsi-lab-binary-verifier` @ `binary-verifier-v1` | untouched family `true` | budgets matched `true`.

| Arm | Selection (explanatory) | Cost coverage | Passed/Planned | Failed | Timeouts | Unverified | Gains/Losses/Ties | Retention losses | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input-order-baseline | 3/5 (1/3 sub) | 5/5 (10000 bps) | 45/80 | 35 | 0 | 0 | +0/-0/=80 | 0/40 | `no_change` |
| no-change-control | 3/5 (1/3 sub) | 5/5 (10000 bps) | 45/80 | 35 | 0 | 0 | +0/-0/=80 | 0/40 | `no_change` |
| domain-balanced-curated | 3/5 (3/3 sub) | 5/5 (10000 bps) | 57/80 | 23 | 0 | 0 | +14/-2/=64 | 0/40 | `gain` |

## Cohort `cohort-envlab-code-repair-cross-learner` — learner `code-repair-sft-7b` / domain `deterministic_code_repair` (`cross_learner`)

Owner `OnixResearch/environment-lab` @ `envlab-checker-contract-v1` | model `code-repair-7b-sft-r0` | toolchain `rust-1.85.1-nix-pinned` | checker `envlab-deterministic-unit-checker` @ `checker-v1` | untouched family `true` | budgets matched `true`.

| Arm | Selection (explanatory) | Cost coverage | Passed/Planned | Failed | Timeouts | Unverified | Gains/Losses/Ties | Retention losses | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input-order-baseline | 3/4 (2/3 sub) | 5/5 (10000 bps) | 51/80 | 27 | 2 | 0 | +0/-0/=78 | 0/40 | `no_change` |
| no-change-control | 3/4 (2/3 sub) | 5/5 (10000 bps) | 51/80 | 27 | 2 | 0 | +0/-0/=78 | 0/40 | `no_change` |
| domain-balanced-curated | 3/4 (3/3 sub) | 5/5 (10000 bps) | 41/80 | 37 | 2 | 0 | +2/-12/=64 | 6/40 | `regression` |
| incomplete-cost-curated | 3/4 (3/3 sub) | 4/5 (8000 bps) | 68/80 | 12 | 0 | 0 | +17/-0/=63 | 0/40 | `inconclusive_incomplete_cost` |

## Cohort `cohort-planning-zero-success-cross-domain` — learner `structured-planning-4b` / domain `hard_constraint_planning` (`cross_domain`)

Owner `OnixResearch/environment-lab` @ `envlab-planner-v1` | model `planner-4b-r0` | toolchain `rust-1.85.1-nix-pinned` | checker `envlab-constraint-verifier` @ `constraint-checker-v1` | untouched family `true` | budgets matched `true`.

| Arm | Selection (explanatory) | Cost coverage | Passed/Planned | Failed | Timeouts | Unverified | Gains/Losses/Ties | Retention losses | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input-order-baseline | 2/2 (2/2 sub) | 5/5 (10000 bps) | 0/40 | 33 | 3 | 4 | +0/-0/=33 | 0/20 | `zero_success` |
| domain-balanced-curated | 2/2 (2/2 sub) | 5/5 (10000 bps) | 3/40 | 27 | 4 | 4 | +3/-0/=27 | 0/20 | `inconclusive` |

Scope note: Coverage and selected sample counts are explanatory mechanics metrics, never acceptance criteria. Per-cohort gains, losses, ties, timeouts, unverified outcomes, and regressions are reported separately across `within_domain`, `cross_domain`, and `cross_learner` scopes. Arms with incomplete cost accounting cannot win by omission. No learner or GPU execution ran inside Data Lab; built-in outcomes are explicitly tagged `authored_fixture_illustrative` while external owner receipts require 64-hex `receipt_sha256` bindings. Empty `COMPLETE` confirms artifact publication only.
