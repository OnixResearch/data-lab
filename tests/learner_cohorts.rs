use data_lab::cohorts::OutcomeSourceStatus;
use data_lab::fixture;
use data_lab::learner_cohorts::{
    compare_learner_cohorts, learner_cohort_comparison_input_json,
    learner_cohort_comparison_results_json, learner_cohort_comparison_summary_markdown,
    parse_learner_cohort_comparison_json, CohortVerdict, CurationArmKind, TransferScope,
};

#[test]
fn multi_cohort_fixture_reports_gains_regressions_incomplete_cost_and_zero_success_separately() {
    let spec = fixture::learner_cohort_comparison_v1();
    let result = compare_learner_cohorts(&spec).expect("valid multi-cohort spec");

    assert_eq!(result.distinct_learner_domain_pairs, 3);
    assert_eq!(result.cohort_reports.len(), 3);

    // Cohort 1: within-domain gain with matching budgets and controls
    let c1 = &result.cohort_reports[0];
    assert_eq!(c1.transfer_scope, TransferScope::WithinDomain);
    assert!(c1.budgets_matched_across_arms);
    assert_eq!(c1.arms[0].verdict, CohortVerdict::NoChange);
    assert_eq!(c1.arms[1].verdict, CohortVerdict::NoChange);
    assert_eq!(c1.arms[2].verdict, CohortVerdict::Gain);
    assert_eq!(c1.arms[2].paired_gains_total, 14);
    assert_eq!(c1.arms[2].paired_losses_total, 2);
    assert_eq!(c1.arms[2].counterbalanced_runs, 1);

    // Cohort 2: cross-learner regression AND incomplete-cost disqualification
    let c2 = &result.cohort_reports[1];
    assert_eq!(c2.transfer_scope, TransferScope::CrossLearner);
    assert_eq!(c2.arms[2].verdict, CohortVerdict::Regression);
    assert_eq!(c2.arms[2].retention_losses_total, 6);
    // Incomplete cost arm has huge raw gains (+17/-0) yet MUST NOT win by omission!
    assert_eq!(
        c2.arms[3].verdict,
        CohortVerdict::InconclusiveIncompleteCost
    );
    assert!(!c2.arms[3].budget_ledger.cost_complete);
    assert_eq!(c2.arms[3].budget_ledger.known_cost_coverage_bps, 8_000);

    // Cohort 3: zero-success baseline and inconclusive cross-domain arm (high timeouts/unverified)
    let c3 = &result.cohort_reports[2];
    assert_eq!(c3.transfer_scope, TransferScope::CrossDomain);
    assert_eq!(c3.arms[0].verdict, CohortVerdict::ZeroSuccess);
    assert_eq!(c3.arms[0].passed_total, 0);
    assert_eq!(c3.arms[1].verdict, CohortVerdict::Inconclusive);
    assert_eq!(c3.arms[1].missing_tasks_total, 2);

    // JSON round-trip preserves exact spec & report bytes
    let json_in = learner_cohort_comparison_input_json(&spec);
    let reparsed = parse_learner_cohort_comparison_json(&json_in).unwrap();
    assert_eq!(spec, reparsed);
    assert_eq!(
        learner_cohort_comparison_results_json(&result),
        learner_cohort_comparison_results_json(&compare_learner_cohorts(&reparsed).unwrap())
    );
    let md = learner_cohort_comparison_summary_markdown(&result);
    assert!(md.contains("cannot win by omission"));
}

#[test]
fn rejects_unmatched_budgets_single_cohort_missing_control_and_bad_partitions() {
    // Unmatched declared budgets across arms
    let mut unmatched = fixture::learner_cohort_comparison_v1();
    unmatched.cohorts[0].arms[2].declared_budgets.training_units += 10;
    assert!(compare_learner_cohorts(&unmatched)
        .unwrap_err()
        .contains("declared budgets do not match"));

    // Fewer than 2 distinct (learner_id, domain_id) cohorts
    let mut single = fixture::learner_cohort_comparison_v1();
    single.cohorts.truncate(1);
    assert!(compare_learner_cohorts(&single)
        .unwrap_err()
        .contains("2..="));

    // Same (learner_id, domain_id) duplicated across two cohorts
    let mut dup_pair = fixture::learner_cohort_comparison_v1();
    dup_pair.cohorts.truncate(2);
    dup_pair.cohorts[1].learner_id = dup_pair.cohorts[0].learner_id.clone();
    dup_pair.cohorts[1].domain_id = dup_pair.cohorts[0].domain_id.clone();
    assert!(compare_learner_cohorts(&dup_pair)
        .unwrap_err()
        .contains("at least 2 distinct"));

    // Missing input-order baseline control
    let mut no_ctrl = fixture::learner_cohort_comparison_v1();
    no_ctrl.cohorts[0].arms[0].arm_kind = CurationArmKind::DomainBalancedCurated;
    assert!(compare_learner_cohorts(&no_ctrl)
        .unwrap_err()
        .contains("input-order-baseline"));

    // Outcome partition mismatch
    let mut bad_obs = fixture::learner_cohort_comparison_v1();
    bad_obs.cohorts[0].arms[0].runs[0].passed += 1;
    assert!(compare_learner_cohorts(&bad_obs)
        .unwrap_err()
        .contains("outcome partition"));

    // ImportedOwnerReceipt without receipt_sha256
    let mut missing_receipt = fixture::learner_cohort_comparison_v1();
    missing_receipt.cohorts[0].arms[0].runs[0].outcome_source =
        OutcomeSourceStatus::ImportedOwnerReceipt;
    missing_receipt.cohorts[0].arms[0].runs[0].receipt_sha256 = None;
    assert!(compare_learner_cohorts(&missing_receipt)
        .unwrap_err()
        .contains("receipt_sha256"));

    // Out-of-bounds realized spend (e.g., u64::MAX wrap attempt) -> rejected
    let mut huge_realized = fixture::learner_cohort_comparison_v1();
    huge_realized.cohorts[0].arms[0].realized_training_units = Some(u64::MAX);
    assert!(compare_learner_cohorts(&huge_realized)
        .unwrap_err()
        .contains("realized spend"));

    // Out-of-bounds threshold -> rejected
    let mut bad_thresh = fixture::learner_cohort_comparison_v1();
    bad_thresh.thresholds.max_regression_bps = 10_001;
    assert!(compare_learner_cohorts(&bad_thresh)
        .unwrap_err()
        .contains("invalid preregistered_thresholds"));
}

#[test]
fn catastrophic_retention_forgetting_is_reported_as_regression_even_with_zero_paired_delta() {
    let mut spec = fixture::learner_cohort_comparison_v1();
    // Set cohort 1 curated arm to 0 net paired delta + catastrophic retention losses (10/20 = 5000 bps > 500 bps)
    for run in &mut spec.cohorts[0].arms[2].runs {
        run.paired_gains = 0;
        run.paired_losses = 0;
        run.paired_ties_both_pass = run.passed;
        run.paired_ties_both_fail = run.failed;
        run.paired_unknown_or_timeout = 0;
        run.retention_evaluated = 20;
        run.retention_passed = 10;
        run.retention_losses = 10;
    }
    let result = compare_learner_cohorts(&spec).unwrap();
    assert_eq!(
        result.cohort_reports[0].arms[2].verdict,
        CohortVerdict::Regression
    );
}
