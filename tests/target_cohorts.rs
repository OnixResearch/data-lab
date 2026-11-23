use data_lab::cohorts::{
    compare_target_cohorts, parse_target_cohort_spec_json, target_cohort_spec_json,
    validate_target_cohort_spec, AttemptOutcome, BudgetCompliance, CostBreakdown,
    OutcomeSourceStatus, TargetProvenance, MAX_EPISODES_PER_COHORT,
};
use data_lab::fixture;

#[test]
fn beyond_rules_r1_target_cohort_comparison_separates_curation_from_outcomes() {
    let spec = fixture::target_cohort_comparison_beyond_rules_r1();
    let result = compare_target_cohorts(&spec).unwrap();

    assert_eq!(result.arms.len(), 2);
    assert_eq!(
        result.arms[0].target_provenance,
        TargetProvenance::OracleDistilled
    );
    assert_eq!(
        result.arms[1].target_provenance,
        TargetProvenance::OutcomeOnlyBinary
    );

    // Matched selected budget across both arms under shared 250-unit aggregate ceiling.
    let b = &result.budget_summary;
    assert_eq!(b.aggregate_budget_units, 250);
    assert_eq!(b.oracle_distilled_selected_exact_units, Some(120));
    assert_eq!(b.outcome_only_binary_selected_exact_units, Some(120));
    assert_eq!(b.selected_unmatched_remainder_units, Some(0));
    assert!(b.selected_budget_matched);

    // Unknown-cost attempts are preserved and prevent coercing all-work total to zero.
    assert!(!b.all_work_fully_accounted);
    assert_eq!(b.oracle_distilled_all_work_exact_units, None);
    assert_eq!(b.outcome_only_binary_all_work_exact_units, None);
    for arm in &result.arms {
        assert_eq!(arm.all_work_costs.unknown_cost_attempts, 1);
        assert_eq!(arm.all_work_costs.exact_total_units, None);
        assert_eq!(
            arm.all_work_costs.budget_compliance,
            BudgetCompliance::UnverifiableUnknownCost
        );
        assert_eq!(
            arm.selected_work_costs.budget_compliance,
            BudgetCompliance::WithinBudget
        );
        assert!(arm.held_out_outcomes.all_cohorts_independently_checked);
        let p = &arm.curation_metrics.population;
        assert_eq!(
            p.total,
            p.selected
                + p.budget_excluded
                + p.rejected_target
                + p.unsuccessful_rollout
                + p.quarantined
                + p.duplicate
                + p.unknown_cost
        );
        assert_eq!(arm.attempts.len(), p.total);
    }

    // Intermediate curation metrics favor oracle_distilled (5/11 selected vs 4/11 selected),
    // while independently checked held-out outcomes favor outcome_only_binary (+39 net).
    assert_eq!(result.arms[0].curation_metrics.population.selected, 5);
    assert_eq!(result.arms[1].curation_metrics.population.selected, 4);
    assert_eq!(result.arms[0].held_out_outcomes.distinct_cohorts, 3);
    assert_eq!(result.arms[1].held_out_outcomes.distinct_cohorts, 3);
    assert_eq!(result.arms[0].held_out_outcomes.evaluated_episodes, 240);
    assert_eq!(result.arms[1].held_out_outcomes.evaluated_episodes, 240);
    assert_eq!(result.arms[0].held_out_outcomes.passed_episodes, 146);
    assert_eq!(result.arms[1].held_out_outcomes.passed_episodes, 185);
    assert_eq!(result.aggregate_pass_delta_binary_minus_oracle, 39);
    assert_eq!(result.cohort_deltas[0].pass_delta_binary_minus_oracle, 46);
    assert_eq!(result.cohort_deltas[1].pass_delta_binary_minus_oracle, -6);
    assert_eq!(result.cohort_deltas[2].pass_delta_binary_minus_oracle, -1);
}

#[test]
fn provenance_unknown_cost_and_cohort_pairing_invariants_reject_invalid_specs() {
    let base = fixture::target_cohort_comparison_beyond_rules_r1();

    // outcome_only_binary cannot have any rules_choice, plan_exec, or teacher calls.
    let mut bad = base.clone();
    bad.arms[1].oracle_usage.rules_choice_calls = 1;
    assert!(validate_target_cohort_spec(&bad).is_err());

    let mut bad = base.clone();
    bad.arms[1].oracle_usage.plan_exec_weights_used = 1;
    assert!(validate_target_cohort_spec(&bad).is_err());

    let mut bad = base.clone();
    bad.arms[1].oracle_usage.teacher_calls = 1;
    assert!(validate_target_cohort_spec(&bad).is_err());

    // oracle_distilled must declare non-zero oracle supervision.
    let mut bad = base.clone();
    bad.arms[0].oracle_usage.rules_choice_calls = 0;
    bad.arms[0].oracle_usage.plan_exec_weights_used = 0;
    bad.arms[0].oracle_usage.teacher_calls = 0;
    assert!(validate_target_cohort_spec(&bad).is_err());

    // Selected attempt cannot have unknown cost.
    let mut bad = base.clone();
    bad.arms[0].attempts[0].costs.training_units = None;
    assert!(validate_target_cohort_spec(&bad).is_err());

    // UnknownCost attempt cannot have all 6 costs known.
    let mut bad = base.clone();
    let unk = bad.arms[0]
        .attempts
        .iter_mut()
        .find(|a| a.outcome == AttemptOutcome::UnknownCost)
        .unwrap();
    unk.costs = CostBreakdown {
        acquisition_units: Some(1),
        generation_units: Some(1),
        labeling_units: Some(1),
        filtering_units: Some(1),
        training_units: Some(1),
        evaluation_units: Some(1),
    };
    assert!(validate_target_cohort_spec(&bad).is_err());

    // Fewer than 2 distinct held-out cohorts rejected.
    let mut bad = base.clone();
    bad.arms[0].held_out_cohorts.truncate(1);
    bad.arms[1].held_out_cohorts.truncate(1);
    assert!(validate_target_cohort_spec(&bad).is_err());

    // Mismatched evaluated_episodes across arms rejected.
    let mut bad = base.clone();
    bad.arms[1].held_out_cohorts[0].evaluated_episodes += 1;
    bad.arms[1].held_out_cohorts[0].failed_episodes += 1;
    assert!(validate_target_cohort_spec(&bad).is_err());

    // passed + failed + errored != evaluated rejected.
    let mut bad = base.clone();
    bad.arms[0].held_out_cohorts[0].failed_episodes += 1;
    assert!(validate_target_cohort_spec(&bad).is_err());

    // ImportedOwnerReceipt requires a 64-hex receipt_sha256; AuthoredFixtureIllustrative forbids it.
    let mut bad = base.clone();
    bad.arms[0].held_out_cohorts[0].source_status = OutcomeSourceStatus::ImportedOwnerReceipt;
    assert!(validate_target_cohort_spec(&bad).is_err());
    bad.arms[0].held_out_cohorts[0].receipt_sha256 = Some("not-hex".into());
    assert!(validate_target_cohort_spec(&bad).is_err());
    bad.arms[0].held_out_cohorts[0].receipt_sha256 =
        Some("2e3ca8ce1b02e16b0a3b6270ba34ae38347d47d8af8c6f7ee2acee6d0f7fbdca".into());
    assert!(validate_target_cohort_spec(&bad).is_ok());

    let mut bad = base.clone();
    bad.arms[0].held_out_cohorts[0].receipt_sha256 =
        Some("2e3ca8ce1b02e16b0a3b6270ba34ae38347d47d8af8c6f7ee2acee6d0f7fbdca".into());
    assert!(validate_target_cohort_spec(&bad).is_err());
}

#[test]
fn budget_exceeded_detected_even_with_unknown_cost_when_known_floor_exceeds_ceiling() {
    let mut spec = fixture::target_cohort_comparison_beyond_rules_r1();
    spec.aggregate_budget_units = 150;
    let result = compare_target_cohorts(&spec).unwrap();
    for arm in &result.arms {
        assert!(arm.all_work_costs.known_sum_units > 150);
        assert_eq!(arm.all_work_costs.exact_total_units, None);
        assert_eq!(
            arm.all_work_costs.budget_compliance,
            BudgetCompliance::ExceedsBudget
        );
    }
}

#[test]
fn json_round_trip_preserves_exact_spec_and_comparison_result() {
    let spec = fixture::target_cohort_comparison_beyond_rules_r1();
    let serialized = target_cohort_spec_json(&spec);
    let reparsed = parse_target_cohort_spec_json(&serialized).unwrap();
    assert_eq!(spec, reparsed);
    assert_eq!(
        compare_target_cohorts(&spec).unwrap(),
        compare_target_cohorts(&reparsed).unwrap()
    );
}

#[test]
fn unbounded_evaluated_episodes_rejected_without_overflow_or_panic() {
    for huge in [MAX_EPISODES_PER_COHORT + 1, 10_000_000_000_000_000_000u64] {
        let mut spec = fixture::target_cohort_comparison_beyond_rules_r1();
        for arm in &mut spec.arms {
            arm.held_out_cohorts[0].evaluated_episodes = huge;
            arm.held_out_cohorts[0].passed_episodes = huge;
            arm.held_out_cohorts[0].failed_episodes = 0;
            arm.held_out_cohorts[0].errored_episodes = 0;
            arm.held_out_cohorts[0].baseline_passed_episodes = 0;
        }
        assert!(validate_target_cohort_spec(&spec).is_err());
        assert!(compare_target_cohorts(&spec).is_err());
    }
}

#[test]
fn unmatched_selected_spend_sets_selected_budget_matched_false() {
    let mut spec = fixture::target_cohort_comparison_beyond_rules_r1();
    // Increase oracle_distilled selected training cost by 20 units (140 vs 120, both <= 250).
    spec.arms[0].attempts[0].costs.training_units = Some(28);
    let result = compare_target_cohorts(&spec).unwrap();
    let b = &result.budget_summary;
    assert_eq!(b.oracle_distilled_selected_exact_units, Some(140));
    assert_eq!(b.outcome_only_binary_selected_exact_units, Some(120));
    assert_eq!(b.selected_unmatched_remainder_units, Some(20));
    assert!(!b.selected_budget_matched);
}
