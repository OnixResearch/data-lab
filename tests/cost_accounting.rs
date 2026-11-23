use data_lab::cost_accounting::{
    account_experience_costs, cost_accounting_input_json, cost_accounting_results_json,
    cost_accounting_summary_markdown, parse_cost_accounting_json, AttemptStageOutcome,
    CostComparisonStatus, CostStatus,
};
use data_lab::fixture;

#[test]
fn cost_accounting_fixture_separates_dimensions_preserves_failures_and_flags_incomplete() {
    let spec = fixture::experience_cost_accounting_v1();
    let result = account_experience_costs(&spec).expect("valid cost accounting spec");

    assert!(result.selection_budgets_matched);
    // Shared lease interval deduplication prevents double-counting 600ms overlap
    assert_eq!(result.shared_leases_report.raw_total_wall_ms, 2_400);
    assert_eq!(result.shared_leases_report.deduplicated_wall_ms, 1_800);
    assert_eq!(result.shared_leases_report.overlap_eliminated_ms, 600);
    assert_eq!(
        result.shared_leases_report.deduplicated_known_cost_units,
        3_600
    );

    // Arm 0: input-order-costed (complete, retries + failed/interrupted/rejected/duplicate preserved)
    let io = &result.arm_reports[0];
    assert_eq!(
        io.comparison_status,
        CostComparisonStatus::CompleteComparable
    );
    assert_eq!(io.funnel.attempted, 7);
    assert_eq!(io.funnel.produced, 5);
    assert_eq!(io.funnel.independently_checked, 5);
    assert_eq!(io.funnel.unique, 3);
    assert_eq!(io.funnel.eligible, 3);
    assert_eq!(io.funnel.selected_accepted, 2);
    assert_eq!(io.funnel.failed_generation, 1);
    assert_eq!(io.funnel.interrupted_attempt, 1);
    assert_eq!(io.funnel.rejected_label, 1);
    assert_eq!(io.funnel.duplicate_output, 1);
    assert_eq!(io.funnel.retry_attempts, 1);
    assert_eq!(io.selection_budget_debited, 8);
    assert!(io.total_exact_experiment_cost.unwrap() > io.selection_budget_debited);
    assert_eq!(io.total_cost_per_accepted_status, "exact");
    assert!(io.total_cost_per_accepted_exact.is_some());
    assert_eq!(io.dimensions.len(), 6);

    // Arm 1: domain-balanced-costed includes amortized rule-authoring cost kept separate from selection debit
    let db = &result.arm_reports[1];
    assert_eq!(
        db.comparison_status,
        CostComparisonStatus::CompleteComparable
    );
    assert_eq!(db.amortized_rule_authoring_total, Some(60));
    assert_eq!(db.amortized_rule_authoring_per_checked_item, Some(15));
    assert_eq!(
        db.amortized_rule_authoring_status,
        Some(CostStatus::Derived)
    );
    assert_eq!(db.selection_budget_debited, 8);
    assert_eq!(
        db.total_known_experiment_cost,
        db.total_exact_experiment_cost.unwrap()
    );
    assert_eq!(db.total_known_cost_coverage_bps, 10_000);

    // Arm 2: incomplete-cost-arm MUST remain qualified_inconclusive_incomplete_cost (unknown != 0)
    let inc = &result.arm_reports[2];
    assert_eq!(
        inc.comparison_status,
        CostComparisonStatus::QualifiedInconclusiveIncompleteCost
    );
    assert_eq!(inc.total_exact_experiment_cost, None);
    assert_eq!(inc.total_cost_per_accepted_exact, None);
    assert_eq!(
        inc.total_cost_per_accepted_status,
        "incomplete_unknown_cost"
    );
    assert_eq!(inc.total_unknown_dimension_entries, 3);

    // JSON round-trip
    let serialized = cost_accounting_input_json(&spec);
    let reparsed = parse_cost_accounting_json(&serialized).unwrap();
    assert_eq!(spec, reparsed);
    assert_eq!(
        cost_accounting_results_json(&result),
        cost_accounting_results_json(&account_experience_costs(&reparsed).unwrap())
    );
    let md = cost_accounting_summary_markdown(&result);
    assert!(md.contains("qualified_inconclusive_incomplete_cost"));
}

#[test]
fn rejects_unknown_to_zero_coercion_duplicate_acks_hidden_retries_and_duplicate_logical_ids() {
    // Unknown status with Some(0) coerced amount -> rejected
    let mut coerced = fixture::experience_cost_accounting_v1();
    coerced.arms[2].attempts[0].costs.generation.amount = Some(0);
    assert!(account_experience_costs(&coerced)
        .unwrap_err()
        .contains("unknown cost must be null"));

    // Duplicated acknowledgement (request_id, ack_token) -> rejected
    let mut dup_ack = fixture::experience_cost_accounting_v1();
    dup_ack.arms[0].attempts[1].ack_token = dup_ack.arms[0].attempts[0].ack_token.clone();
    assert!(account_experience_costs(&dup_ack)
        .unwrap_err()
        .contains("duplicated acknowledgement"));

    // Retry hiding prior failed attempt (missing retry_index=0) -> rejected
    let mut hidden_retry = fixture::experience_cost_accounting_v1();
    hidden_retry.arms[0].attempts.remove(0);
    assert!(account_experience_costs(&hidden_retry)
        .unwrap_err()
        .contains("missing retry_index 0"));

    // Extra record ID trying to accept duplicate logical_experience_id -> rejected
    let mut dup_logical = fixture::experience_cost_accounting_v1();
    dup_logical.arms[0].attempts[4].stage_outcome = AttemptStageOutcome::SelectedAccepted;
    dup_logical.arms[0].attempts[4].selection_budget_debit = Some(0);
    assert!(account_experience_costs(&dup_logical)
        .unwrap_err()
        .contains("duplicate logical_experience_id"));

    // Exceeding finite wall_ms limit -> rejected
    let mut over_wall = fixture::experience_cost_accounting_v1();
    over_wall.limits.max_wall_ms = 50;
    assert!(account_experience_costs(&over_wall)
        .unwrap_err()
        .contains("exceeds max_wall_ms"));
}

#[test]
fn zero_accepted_arm_reports_explicit_zero_accepted_without_div_by_zero() {
    let mut spec = fixture::experience_cost_accounting_v1();
    for att in &mut spec.arms[1].attempts {
        if att.stage_outcome == AttemptStageOutcome::SelectedAccepted {
            att.stage_outcome = AttemptStageOutcome::BudgetExcluded;
            att.selection_budget_debit = None;
        }
    }
    let result = account_experience_costs(&spec).unwrap();
    let db = &result.arm_reports[1];
    assert_eq!(db.funnel.selected_accepted, 0);
    assert_eq!(db.total_cost_per_accepted_exact, None);
    assert_eq!(db.total_cost_per_accepted_status, "zero_accepted");
    assert_eq!(
        db.comparison_status,
        CostComparisonStatus::QualifiedZeroAccepted
    );
}

#[test]
fn unknown_rule_authoring_reduces_coverage_and_unknown_shared_lease_is_not_smeared() {
    let mut spec = fixture::experience_cost_accounting_v1();
    spec.arms[1]
        .amortized_rule_authoring_cost
        .as_mut()
        .unwrap()
        .amount = None;
    spec.arms[1]
        .amortized_rule_authoring_cost
        .as_mut()
        .unwrap()
        .status = CostStatus::Unknown;
    spec.shared_leases[0].cost_per_ms_units = None;
    spec.shared_leases[0].cost_status = CostStatus::Unknown;

    let result = account_experience_costs(&spec).unwrap();
    let db = &result.arm_reports[1];
    assert!(db.total_known_cost_coverage_bps < 10_000);
    assert_eq!(db.total_exact_experiment_cost, None);
    assert_eq!(
        db.comparison_status,
        CostComparisonStatus::QualifiedInconclusiveIncompleteCost
    );
    assert!(result.shared_leases_report.has_unknown_lease_cost);
    assert_eq!(result.shared_leases_report.deduplicated_wall_ms, 1_800);
    assert_eq!(
        result.shared_leases_report.deduplicated_known_cost_units,
        1_200
    );

    let mut bad_lease = fixture::experience_cost_accounting_v1();
    bad_lease.shared_leases[0].attributed_arms = vec!["nonexistent-arm".into()];
    assert!(account_experience_costs(&bad_lease)
        .unwrap_err()
        .contains("unknown arm_id"));
}
