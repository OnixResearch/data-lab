# Specification: Multi-cohort learner/domain curation comparison (`#2`)

## Schema and CLI
- Command: `data-lab compare-learner-cohorts [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.learner-cohort-comparison-input.v1`
- Output schema: `data-lab.learner-cohort-comparison.v1`

## Requirements

### R2.1 Frozen pre-execution contract and distinct cohorts
- Freezes `experiment_id`, `source_demand_sha256`, `train_val_test_lineage_sha256`, `preregistered_thresholds` (`min_practical_gain_bps`, `max_regression_bps`, `min_positive_runs`, `min_known_cost_coverage_bps`), and at least two distinct `(learner_id, domain_id)` cohorts.
- Each cohort pins `learner_owner_repo`, `learner_revision`, `model_revision`, `toolchain_revision`, `checker_id`, `checker_revision`, `task_family`, and `transfer_scope` (`within_domain`, `cross_domain`, `cross_learner`).

### R2.2 Administrative exclusion vs held-out label separation
- Candidate records contain only administrative metadata (`record_id`, `domain`, `family`, `content_key`, `split`, `exposure_history`) and per-category costs; no held-out labels or outcomes appear in the selector view.
- Common transitive split quarantine isolates `train` from `validation`/`test`/`lockbox` before any arm ranks candidates.

### R2.3 Matched multi-category budgets and no winning by omission
- Each cohort declares matched ceiling budgets across all arms for `acquisition`, `generation`, `labeling`, `filtering`, and `training`, plus separate `evaluation` accounting.
- Every arm reports realized spend, unused remainder, unknown-cost count, and known-cost coverage (bps).
- An arm with incomplete cost accounting (`known_cost_coverage_bps < min_known_cost_coverage_bps` or any unknown cost in budgeted categories) is disqualified from winning (`inconclusive_incomplete_cost`).

### R2.4 Repeated paired/counterbalanced runs, controls, and separate per-cohort reporting
- Each cohort includes at least 2 repeated runs (supporting `forward` and `counterbalanced_reverse` ordering), binding planned and observed tasks to exact `learner_sha256`, `selected_corpus_sha256`, and `checker_sha256`.
- Every run conserves `planned_tasks == observed_tasks + missing_tasks`, `observed_tasks == passed + failed + timeouts + unverified_unknown`, and paired counts `planned_tasks == paired_gains + paired_losses + paired_ties_both_pass + paired_ties_both_fail + paired_unknown_or_timeout`.
- Includes explicit `input-order-baseline` and `no-change-control` arms, zero-success cohort handling without division by zero, retention/forgetting checks (`retention_evaluated`, `retention_passed`, `retention_losses`), and explicit `gain`, `regression`, `no_change`, `inconclusive_incomplete_cost`, and `inconclusive` verdicts reported separately per cohort and per transfer scope.
