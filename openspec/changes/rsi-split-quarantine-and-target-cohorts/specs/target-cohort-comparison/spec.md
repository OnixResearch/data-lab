# Target-provenance cohort comparison requirements

## Requirement: explicit target-provenance contract enforcement

The core SHALL compare exactly two target-provenance arms (`oracle_distilled` vs `outcome_only_binary`) on bounded validated inputs. An `outcome_only_binary` arm SHALL have zero `rules_choice_calls`, zero `plan_exec_weights_used`, and zero `teacher_calls`; an `oracle_distilled` arm SHALL declare non-zero oracle/rule/teacher supervision. Violating inputs SHALL fail validation before aggregation.

### Scenario: contaminated pure-binary arm rejected

Given an arm labeled `outcome_only_binary` with `rules_choice_calls: 1`, when validation runs, it returns an explicit error and publishes no artifacts.

## Requirement: matched 6-category aggregate budget and unknown-cost truthfulness

The core SHALL track `acquisition`, `generation`, `labeling`, `filtering`, `training`, and `evaluation` costs separately across `selected_work_costs`, `excluded_and_unsuccessful_work_costs`, and `all_work_costs`. Unknown (`null`) cost SHALL NEVER be treated as zero: if any attempt has an unknown cost field, `all_work_costs.exact_total_units` SHALL be `null` and `all_work_costs.budget_compliance` SHALL be `unverifiable_unknown_cost` (or `exceeds_budget` if the known floor already exceeds the budget). Selected attempts MUST have all 6 cost categories known, and `selected_budget_matched` SHALL be `true` only when both arms are `within_budget` with zero `selected_unmatched_remainder_units`.

### Scenario: unknown-cost attempt preserved without zeroing total cost

Given an arm containing an `unknown_cost` attempt alongside known-cost selected attempts whose sum is within the shared budget, when comparison runs, the `unknown_cost` attempt is retained in counts and rows, `selected_work_costs.exact_total_units` is known, and `all_work_costs.exact_total_units` is `null`.

## Requirement: full retention of unsuccessful, rejected, quarantined, and unknown-cost work

Every experience attempt (`selected`, `budget_excluded`, `rejected_target`, `unsuccessful_rollout`, `quarantined`, `duplicate`, `unknown_cost`) SHALL be retained with exact integer counts summing to `total_attempts` and exact numerator/denominator pairs for eligible share, selected share, deduplication rate, and family coverage.

## Requirement: separation of intermediate curation metrics from independently checked held-out outcomes

The comparison result and report SHALL emit intermediate curation metrics in a dedicated non-outcome section separate from independently checked held-out task outcomes across at least two distinct cohorts. Both arms SHALL match on held-out `cohort_id`, `family`, `split` (`val` or `lockbox` only), and `evaluated_episodes` denominators, with `passed + failed + errored == evaluated_episodes`.

### Scenario: curation vs held-out divergence preserved truthfully

Given an `oracle_distilled` arm with higher selected count / eligible share than `outcome_only_binary` under one matched budget, where `outcome_only_binary` achieves higher held-out pass counts on `remote_needed` while preserving `0` solo regressions across distinct cohorts, both intermediate curation metrics and per-cohort held-out outcomes SHALL be reported separately with explicit `source_status` provenance and no claim of live learner training or production promotion.

## Requirement: deterministic fresh-directory publication

The CLI `data-lab compare-target-cohorts` SHALL write `inputs.json`, `results.json`, `summary.md`, and empty `COMPLETE` last to a new directory whose parent exists, refusing to overwrite existing directories and producing byte-identical outputs across repeated runs.
