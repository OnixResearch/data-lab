# Specification: Bounded experience cost accounting (`#3`)

## Schema and CLI
- Command: `data-lab account-experience-costs [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.experience-cost-accounting-input.v1`
- Output schema: `data-lab.experience-cost-accounting.v1`

## Requirements

### R3.1 Finite limits and pinned adapter identities
- Declares `adapter_limits` (`max_requests`, `max_records`, `max_retries_per_request`, `max_wall_ms`, `max_output_bytes`, `max_resource_units`) and pins `source_id`, `source_revision`, `model_backend_id`, `prompt_config_sha256`, `label_contract_id`, `instrument_id`, and `cost_unit_label`.
- Rejects inputs violating any finite limit.

### R3.2 Full-funnel stage conservation and anti-gaming checks
- Every attempt preserves `attempt_id`, `request_id`, `logical_experience_id`, `retry_index`, `ack_token`, `wall_ms`, `output_bytes`, `stage_outcome` (`failed_generation`, `interrupted_attempt`, `rejected_label`, `duplicate_output`, `ineligible_quarantined`, `budget_excluded`, `selected_accepted`), and 6-dimension cost entries.
- Computes monotonic funnel counts: `attempted >= produced >= independently_checked >= unique >= eligible >= selected_accepted`.
- Rejects duplicate `attempt_id`, rejects duplicate `(request_id, ack_token)` acknowledgements, ensures retries (`retry_index > 0`) require the prior attempt in the same request to remain accounted (cannot erase prior spend), and ensures duplicate `logical_experience_id` entries cannot inflate accepted counts or mint selection budget.

### R3.3 Six separate cost dimensions, provenance status, and shared-lease deduplication
- Keeps `acquisition`, `generation`, `labeling`, `filtering`, `training`, and `evaluation` strictly separate, plus an optional `amortized_rule_authoring` labeling ledger kept separate from selection-budget debits.
- Every `CostMeasurement` enforces `status == unknown <=> amount == null`; `status in {measured, derived, estimated} <=> amount != null`. Explicit `0` is known and distinct from `unknown`.
- Deduplicates `shared_resource_leases` by unique `lease_id` and merges overlapping `[start_ms, end_ms]` timer intervals per resource so shared model deployments or overlapping timers are never double-counted.

### R3.4 Selection-budget separation and exact cost-per-accepted-outcome denominators
- Reports `selection_budget_debited` separately from full-funnel `total_experiment_cost`.
- Defines `cost_per_accepted_outcome` ONLY when `accepted_count > 0` AND `known_cost_coverage_bps == 10_000`; otherwise returns `null` with explicit status (`zero_accepted` or `incomplete_unknown_cost`) alongside exact numerator/denominator and known-cost coverage.
- Built-in fixture publishes both matched controlled arms and one deliberately incomplete-cost arm whose comparison status remains `qualified_inconclusive_incomplete_cost`.
